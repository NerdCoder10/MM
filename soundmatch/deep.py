"""Deep listening: compares songs by their actual sound with a neural network.

Uses CLAP (Contrastive Language-Audio Pretraining, LAION), a model trained on
hundreds of thousands of audio clips paired with text descriptions. It turns
a clip into a 512-number "embedding" that captures timbre, instruments,
vocal style, production and mood, things hand-made descriptors only
approximate. Songs that sound alike have embeddings pointing the same way.
Because audio and text share one space, a description such as "dreamy
lo-fi with soft female vocals" can be compared with songs too.

Embeddings of catalog songs are computed from their 30 s previews the first
time they are needed and cached on disk (data/deep_cache/), so every song is
only ever downloaded and processed once.

Optional: needs `torch` and `transformers` (see requirements-deep.txt).
"""
from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import DATA_DIR, deezer

MODEL_NAME = os.environ.get("SOUNDMATCH_CLAP_MODEL", "laion/clap-htsat-unfused")
CACHE_DIR = DATA_DIR / "deep_cache"
SR = 48_000
CHUNK = 10 * SR  # the model listens to 10 s windows

_lock = threading.Lock()
_model = None
_processor = None


def available() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False
    return True


def _load():
    global _model, _processor
    with _lock:
        if _model is None:
            import torch
            from transformers import ClapModel, ClapProcessor

            torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
            _processor = ClapProcessor.from_pretrained(MODEL_NAME)
            _model = ClapModel.from_pretrained(MODEL_NAME).eval()
    return _model, _processor


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def _features(out):
    # transformers 5 returns an output object, 4.x a tensor.
    return getattr(out, "pooler_output", out)


def embed_audio(y: np.ndarray) -> np.ndarray:
    """Embedding of a mono 48 kHz signal: mean of its 10 s windows."""
    import torch

    model, proc = _load()
    starts = list(range(0, max(1, len(y) - CHUNK // 2), CHUNK))[:6]
    chunks = [y[s:s + CHUNK] for s in starts]
    with _lock, torch.no_grad():
        inp = proc(audio=chunks, sampling_rate=SR, return_tensors="pt")
        emb = _features(model.get_audio_features(**inp)).numpy()
    return _unit(_unit(emb).mean(axis=0)).astype(np.float32)


def embed_file(path: str, max_seconds: float = 60.0) -> np.ndarray:
    import librosa

    total = librosa.get_duration(path=path)
    offset = max(0.0, (total - max_seconds) / 2) if total > max_seconds else 0.0
    y, _ = librosa.load(path, sr=SR, mono=True, offset=offset, duration=max_seconds)
    return embed_audio(y)


def embed_text(texts: list[str]) -> np.ndarray:
    import torch

    model, proc = _load()
    with _lock, torch.no_grad():
        inp = proc(text=texts, return_tensors="pt", padding=True)
        emb = _features(model.get_text_features(**inp)).numpy()
    return _unit(emb).astype(np.float32)


# ---------------------------------------------------------------- catalog songs
def _cache_path(track_id: str):
    return CACHE_DIR / f"{track_id}.npy"


def cached(track_id: str) -> np.ndarray | None:
    p = _cache_path(track_id)
    if p.exists():
        v = np.load(p)
        return v if v.size else None  # empty file = no preview exists
    return None


def _fetch_and_embed(track_id: str, title: str, artist: str) -> np.ndarray | None:
    p = _cache_path(track_id)
    if p.exists():
        return cached(track_id)
    hit = deezer.lookup(title, artist)
    if not hit:
        # Remember misses so they are not retried on every request.
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(p, np.zeros(0, dtype=np.float32))
        return None
    path = None
    try:
        path = deezer.download_preview(hit["preview"])
        v = embed_file(path)
    except Exception:
        return None  # network hiccup: try again next time
    finally:
        if path:
            os.unlink(path)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(p, v)
    return v


def embed_tracks(tracks: list[tuple[str, str, str]], workers: int = 8) -> dict[str, np.ndarray]:
    """Embeddings for (track_id, title, artist) triples. Downloads run in
    parallel; songs without a preview are left out."""
    out = {}
    todo = []
    for t in tracks:
        v = cached(t[0])
        if v is not None:
            out[t[0]] = v
        elif not _cache_path(t[0]).exists():
            todo.append(t)
    if todo:
        with ThreadPoolExecutor(workers) as pool:
            for t, v in zip(todo, pool.map(lambda x: _fetch_and_embed(*x), todo)):
                if v is not None:
                    out[t[0]] = v
    return out


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity rescaled to 0..1. Measured on catalog previews:
    unrelated styles (pop vs. grunge) score 0.6-0.7 raw, songs of one style
    0.85-0.95, near-twins 0.97+. 0.70 maps to 0, 0.98 to 1."""
    return float(np.clip((float(a @ b) - 0.70) / 0.28, 0, 1))


def all_cached() -> tuple[list[str], np.ndarray]:
    """Every cached embedding: (track_ids, matrix). Used by vibe search."""
    ids, vecs = [], []
    if CACHE_DIR.exists():
        for p in CACHE_DIR.glob("*.npy"):
            v = np.load(p)
            if v.size:
                ids.append(p.stem)
                vecs.append(v)
    return ids, (np.vstack(vecs) if vecs else np.zeros((0, 512), np.float32))
