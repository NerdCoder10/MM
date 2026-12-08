"""Deep listening: compares songs by their actual sound with a neural network.

Uses CLAP (Contrastive Language-Audio Pretraining, LAION), a model trained on
hundreds of thousands of audio clips paired with text descriptions. It turns
a clip into a 512-number "embedding" that captures timbre, instruments,
vocal style, production and mood, things hand-made descriptors only
approximate. Songs that sound alike have embeddings pointing the same way.
Because audio and text share one space, a description such as "dreamy
lo-fi with soft female vocals" can be compared with songs too.

Speed:
  * the model's linear layers run in 8-bit (dynamic quantization): ~6x
    faster on CPU, embeddings agree with the full model at cosine 0.99;
  * catalog songs are embedded from the middle 10 s of their preview
    (agrees with the full 30 s at cosine 0.98);
  * the whole catalog is pre-computed into a deep index
    (scripts/build_deep_index.py, see index.py), so searches only do a
    matrix product. Songs missing from the index are embedded on demand
    and cached in data/deep_cache/.

Optional: needs `torch` and `transformers` (see requirements-deep.txt).
"""
from __future__ import annotations

import os
import subprocess
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import DATA_DIR, deezer

MODEL_NAME = os.environ.get("SOUNDMATCH_CLAP_MODEL", "laion/clap-htsat-unfused")
CACHE_DIR = DATA_DIR / "deep_cache"
SR = 48_000
CHUNK = 10 * SR  # the model listens to 10 s windows
DIM = 512

_load_lock = threading.Lock()
_run_lock = threading.Lock()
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
    with _load_lock:
        if _model is None:
            import warnings

            import torch
            from transformers import ClapModel, ClapProcessor

            torch.set_num_threads(int(os.environ.get("SOUNDMATCH_TORCH_THREADS", os.cpu_count() or 2)))
            _processor = ClapProcessor.from_pretrained(MODEL_NAME)
            model = ClapModel.from_pretrained(MODEL_NAME).eval()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
            _model = model
    return _model, _processor


def warm() -> None:
    """Load the model now (it takes a few seconds) instead of on first use."""
    embed_text(["warm up"])


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def _features(out):
    # transformers 5 returns an output object, 4.x a tensor.
    return getattr(out, "pooler_output", out)


# ------------------------------------------------------------------- decoding
def decode(source: bytes | str, start: float | None = None, seconds: float = 10.0) -> np.ndarray:
    """Decode audio (bytes or a file path) to mono 48 kHz float32 with ffmpeg.
    `start=None` takes the middle `seconds` of the audio."""
    is_bytes = isinstance(source, (bytes, bytearray))
    if start is None:
        total = _duration(source) if not is_bytes else 30.0
        start = max(0.0, (total - seconds) / 2)
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if not is_bytes:
        cmd += ["-ss", f"{start:.2f}"]  # fast seek on files
    cmd += ["-i", "pipe:0" if is_bytes else str(source)]
    if is_bytes:
        cmd += ["-ss", f"{start:.2f}"]
    cmd += ["-t", f"{seconds:.2f}", "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"]
    out = subprocess.run(cmd, input=source if is_bytes else None, capture_output=True, timeout=60, check=False)
    y = np.frombuffer(out.stdout, dtype=np.float32)
    if y.size < SR:  # less than a second: try from the start
        if start and start > 0:
            return decode(source, 0.0, seconds)
        raise ValueError("Could not decode audio")
    return y.copy()


def _duration(path: str) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=nw=1:nk=1", str(path)], capture_output=True, text=True, timeout=30)
    try:
        return float(out.stdout.strip())
    except ValueError:
        return 30.0


# ------------------------------------------------------------------ embedding
def embed_waves(waves: list[np.ndarray]) -> np.ndarray:
    """One embedding per 10 s clip, computed as a batch. Shape (n, 512)."""
    import torch

    model, proc = _load()
    with _run_lock, torch.no_grad():
        inp = proc(audio=[w[:CHUNK] for w in waves], sampling_rate=SR, return_tensors="pt")
        emb = _features(model.get_audio_features(**inp)).numpy()
    return _unit(emb).astype(np.float32)


def embed_audio(y: np.ndarray) -> np.ndarray:
    """Embedding of a longer signal: mean of up to 3 windows from its middle."""
    n = max(1, min(3, len(y) // CHUNK))
    mid = len(y) // 2
    start = max(0, mid - n * CHUNK // 2)
    chunks = [y[start + i * CHUNK: start + (i + 1) * CHUNK] for i in range(n)]
    return _unit(embed_waves(chunks).mean(axis=0)).astype(np.float32)


def embed_file(path: str) -> np.ndarray:
    """Embedding of an audio file (upload or preview): its middle 30 s."""
    return embed_audio(decode(path, None, 30.0))


def embed_text(texts: list[str]) -> np.ndarray:
    import torch

    model, proc = _load()
    with _run_lock, torch.no_grad():
        inp = proc(text=texts, return_tensors="pt", padding=True)
        emb = _features(model.get_text_features(**inp)).numpy()
    return _unit(emb).astype(np.float32)


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity rescaled to 0..1 (see similarity_array)."""
    return float(similarity_array(np.asarray(b)[None, :] @ a)[0])


def similarity_array(cos: np.ndarray) -> np.ndarray:
    """Rescale cosine similarities to 0..1. Measured on catalog previews:
    unrelated styles (pop vs. grunge) score 0.6-0.7 raw, songs of one style
    0.85-0.95, near-twins 0.97+. 0.70 maps to 0, 0.98 to 1."""
    return np.clip((cos - 0.70) / 0.28, 0, 1)


# ------------------------------------------------- one song, fetched on demand
def fetch_clip(title: str, artist: str) -> tuple[dict | None, np.ndarray | None]:
    """Find a song's preview on Deezer and decode its middle 10 s.
    Returns (deezer match, clip); clip is None if there is no preview."""
    hit = deezer.lookup(title, artist)
    if not hit or not hit.get("preview"):
        return hit, None
    req = urllib.request.Request(hit["preview"], headers=deezer.UA)
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = resp.read()
    return hit, decode(data)


def _cache_path(track_id: str):
    return CACHE_DIR / f"{track_id}.npy"


def cached(track_id: str) -> np.ndarray | None:
    p = _cache_path(track_id)
    if p.exists():
        v = np.load(p)
        return v if v.size else None  # empty file = no preview exists
    return None


def embed_tracks(tracks: list[tuple[str, str, str]], workers: int = 8) -> dict[str, np.ndarray]:
    """Embeddings for (track_id, title, artist) triples not in the index.
    Downloads run in parallel, the model runs once on the whole batch."""
    out, todo = {}, []
    for t in tracks:
        v = cached(t[0])
        if v is not None:
            out[t[0]] = v
        elif not _cache_path(t[0]).exists():
            todo.append(t)
    if not todo:
        return out

    def fetch(t):
        try:
            return fetch_clip(t[1], t[2])
        except Exception:
            return None, "error"

    with ThreadPoolExecutor(workers) as pool:
        fetched = list(pool.map(fetch, todo))
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    clips = [(t, c) for t, (_, c) in zip(todo, fetched) if isinstance(c, np.ndarray)]
    for t, (_, c) in zip(todo, fetched):
        if c is None:  # no preview exists: remember, so it isn't retried
            np.save(_cache_path(t[0]), np.zeros(0, dtype=np.float32))
    if clips:
        emb = embed_waves([c for _, c in clips])
        for (t, _), v in zip(clips, emb):
            np.save(_cache_path(t[0]), v)
            out[t[0]] = v
    return out


def all_cached() -> tuple[list[str], np.ndarray]:
    """Every on-demand cached embedding: (track_ids, matrix)."""
    ids, vecs = [], []
    if CACHE_DIR.exists():
        for p in CACHE_DIR.glob("*.npy"):
            v = np.load(p)
            if v.size == DIM:
                ids.append(p.stem)
                vecs.append(v)
    return ids, (np.vstack(vecs) if vecs else np.zeros((0, DIM), np.float32))
