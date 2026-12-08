"""The deep index: pre-computed deep-listening data for catalog songs.

For each song: its CLAP embedding (deep.py), its Deezer track id (for fresh
preview links) and its cover-art id. With this, deep listening and vibe
search are a matrix product over the catalog, and cover art needs no API
call.

Storage
  data/deep_index.npz        consolidated, compact (8-bit embeddings);
                             committed to the repository
  data/deep_index/*.npz      shards written by scripts/build_deep_index.py
                             while it runs (float16), merged by
                             `build_deep_index.py --consolidate`
  data/deep_cache/*.npy      songs embedded on demand by the server
"""
from __future__ import annotations

import threading
import time

import numpy as np

from . import DATA_DIR, deep

CONSOLIDATED = DATA_DIR / "deep_index.npz"
SHARD_DIR = DATA_DIR / "deep_index"


def write_shard(name: str, track_ids, emb, ok, deezer_ids, md5s) -> None:
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    tmp = SHARD_DIR / f".{name}.tmp.npz"
    np.savez(tmp, track_id=np.array(track_ids, dtype="U32"), emb=np.asarray(emb, dtype=np.float16),
             ok=np.asarray(ok, dtype=bool), deezer_id=np.asarray(deezer_ids, dtype=np.int64),
             md5=np.array(md5s, dtype="U32"))
    tmp.rename(SHARD_DIR / f"{name}.npz")  # atomic: readers never see half a shard


def _read(path) -> dict:
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    if d["emb"].dtype == np.int8:
        d["emb"] = d["emb"].astype(np.float32) / 127.0
    d["emb"] = d["emb"].astype(np.float32)
    return d


def sources() -> list:
    out = [CONSOLIDATED] if CONSOLIDATED.exists() else []
    if SHARD_DIR.exists():
        out += sorted(SHARD_DIR.glob("*.npz"))
    return out


def done_track_ids() -> set[str]:
    """Songs already processed (embedded or known to have no preview)."""
    done: set[str] = set()
    for p in sources():
        with np.load(p) as z:
            done.update(z["track_id"].tolist())
    return done


def consolidate() -> dict:
    """Merge everything into one compact file and delete the shards."""
    parts = [_read(p) for p in sources()]
    if not parts:
        return {"songs": 0}
    merged = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    # Later sources win (a re-crawled song replaces an older entry).
    _, last = np.unique(merged["track_id"][::-1], return_index=True)
    keep = np.sort(len(merged["track_id"]) - 1 - last)
    merged = {k: v[keep] for k, v in merged.items()}
    # 8-bit storage: each vector is scaled to use the full -127..127 range.
    # Its length doesn't matter (vectors are re-normalised when loaded).
    peak = np.abs(merged["emb"]).max(axis=1, keepdims=True)
    emb8 = np.round(merged["emb"] / np.maximum(peak, 1e-9) * 127).astype(np.int8)
    tmp = DATA_DIR / ".deep_index.tmp.npz"
    np.savez_compressed(tmp, track_id=merged["track_id"], emb=emb8, ok=merged["ok"],
                        deezer_id=merged["deezer_id"], md5=merged["md5"])
    tmp.rename(CONSOLIDATED)
    for p in SHARD_DIR.glob("*.npz") if SHARD_DIR.exists() else []:
        p.unlink()
    return {"songs": int(len(keep)), "with_audio": int(merged["ok"].sum())}


class DeepIndex:
    """Deep-listening data aligned to catalog rows."""

    RELOAD_EVERY = 60.0  # seconds; picks up shards from a running crawler

    def __init__(self, track_ids: np.ndarray):
        self.track_ids = np.asarray(track_ids)
        self.row_of = {t: i for i, t in enumerate(self.track_ids)}
        n = len(self.track_ids)
        self.vec = np.zeros((n, deep.DIM), dtype=np.float32)
        self.has = np.zeros(n, dtype=bool)
        self.known = np.zeros(n, dtype=bool)  # processed, with or without audio
        self.deezer_id = np.full(n, -1, dtype=np.int64)
        self.md5 = np.full(n, "", dtype="U32")
        self._seen: set[str] = set()
        self._checked = 0.0
        self._lock = threading.Lock()
        self.reload(force=True)

    def reload(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._checked < self.RELOAD_EVERY:
            return
        with self._lock:
            self._checked = now
            for p in sources():
                key = f"{p}:{p.stat().st_mtime_ns}"
                if key in self._seen:
                    continue
                self._seen.add(key)
                self._merge(_read(p))
            ids, vecs = deep.all_cached()
            for t, v in zip(ids, vecs):
                r = self.row_of.get(t)
                if r is not None and not self.has[r]:
                    self.vec[r], self.has[r], self.known[r] = v, True, True

    def _merge(self, d: dict) -> None:
        rows = np.array([self.row_of.get(t, -1) for t in d["track_id"]])
        m = rows >= 0
        rows = rows[m]
        ok = d["ok"][m]
        emb = d["emb"][m]
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        emb = emb / np.maximum(norms, 1e-9)
        self.vec[rows[ok]] = emb[ok]
        self.has[rows[ok]] = True
        self.known[rows] = True
        self.deezer_id[rows] = d["deezer_id"][m]
        self.md5[rows] = d["md5"][m]

    def add(self, row: int, vec: np.ndarray) -> None:
        self.vec[row], self.has[row], self.known[row] = vec, True, True

    @property
    def coverage(self) -> float:
        return float(self.known.mean()) if len(self.known) else 0.0
