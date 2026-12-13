"""Identify a song from a short recording, Shazam-style, even in a noisy room.

1. Noise: measure how loud the background is, name what it is (talking,
   traffic, wind, hum, ...) with the neural audio model's text matching, and
   filter it out: mains hum is notched, steady noise (fans, traffic rumble,
   hiss) is removed by spectral gating against the recording's own noise
   floor, and only the band where music is easiest to tell apart is kept.

2. Fingerprints: the loudest points of the spectrogram ("peaks") are paired
   up, and each pair (two frequencies and the time between them) becomes a
   hash. Background noise removes some peaks but rarely invents pairs that
   line up in time with a song, so a song matches when many hashes agree on
   one time offset. Both the raw and the filtered recording are matched.

3. Candidates: fingerprints are checked against the index of song previews
   (scripts/build_fingerprints.py). Songs outside it are reached through the
   neural model: it shortlists the catalog songs that sound most alike, and
   their previews are fingerprinted on the spot (and kept for next time).
   Words you remember (title, artist or a line you heard) add candidates
   from the catalog and Deezer, checked the same way.

A preview is 30 s of the song, so a recording of another part can only be
matched by sound; those candidates are shown as "sounds like" with a lower
confidence, with previews so you can check.
"""
from __future__ import annotations

import os
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy.ndimage
import scipy.signal

from . import DATA_DIR, external, lyrics_heard

FP_SR = 11025
N_FFT = 1024
HOP = 256  # 23 ms
FMIN_BIN, FMAX_BIN = 9, 372  # ~100 Hz .. 4 kHz: survives phone mics and noise best
PEAKS_PER_SEC = 32
FANOUT = 8
MAX_DT = 63  # frames (~1.5 s); fits in 6 bits
DB_PATH = DATA_DIR / "fingerprints"  # main table (directory of .npy files)
CACHE_DIR = DATA_DIR / "fp_cache"


# ------------------------------------------------------------------ decoding
def decode(source: bytes | str, sr: int, seconds: float | None = None) -> np.ndarray:
    """Any audio (bytes or path) to mono float32 at `sr`, with ffmpeg."""
    is_bytes = isinstance(source, (bytes, bytearray))
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", "pipe:0" if is_bytes else str(source)]
    if seconds:
        cmd += ["-t", f"{seconds:.2f}"]
    cmd += ["-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1"]
    out = subprocess.run(cmd, input=source if is_bytes else None, capture_output=True, timeout=60, check=False)
    y = np.frombuffer(out.stdout, dtype=np.float32).copy()
    if y.size < sr:
        raise ValueError("Could not read at least a second of audio from that recording.")
    return y


# --------------------------------------------------------------------- noise
NOISE_MODEL = DATA_DIR / "noise_model.joblib"  # scripts/train_noise.py
_noise_model = None
_noise_lock = threading.Lock()


def _classifier():
    global _noise_model
    with _noise_lock:
        if _noise_model is None and NOISE_MODEL.exists():
            import joblib

            _noise_model = joblib.load(NOISE_MODEL)
    return _noise_model


def _hum(y: np.ndarray, sr: int) -> int | None:
    """Mains hum (50 or 60 Hz and its harmonics) if clearly present."""
    f, p = scipy.signal.welch(y, sr, nperseg=sr)  # 1 Hz resolution
    best, base = None, 0.0
    for mains in (50, 60):
        ratios = []
        for k in (1, 2, 3):
            i = int(round(mains * k))
            if i + 6 >= len(p):
                continue
            around = np.r_[p[i - 6:i - 2], p[i + 3:i + 7]]
            ratios.append(p[i - 1:i + 2].max() / (np.median(around) + 1e-12))
        score = float(np.median(ratios)) if ratios else 0.0
        if score > max(base, 8.0):
            best, base = mains, score
    return best


def _stft(y: np.ndarray, n_fft: int = N_FFT, hop: int = HOP) -> np.ndarray:
    import librosa

    return librosa.stft(y, n_fft=n_fft, hop_length=hop, window="hann")


GATE, GATE_FLOOR, FLOOR_PCT = 2.0, 0.08, 15


def denoise(y: np.ndarray, sr: int = FP_SR, hum: int | None = None) -> tuple[np.ndarray, float]:
    """Remove hum and steady background noise. Returns the cleaned signal and
    the estimated signal-to-noise ratio in dB (before cleaning)."""
    import librosa

    y = scipy.signal.sosfiltfilt(scipy.signal.butter(4, 90, "highpass", fs=sr, output="sos"), y)
    if hum:
        for k in range(1, 8):
            f0 = hum * k
            if f0 >= sr / 2 - 50:
                break
            b, a = scipy.signal.iirnotch(f0, 30, fs=sr)
            y = scipy.signal.filtfilt(b, a, y)
    scale = max(1, int(round(sr / FP_SR)))
    n_fft, hop = N_FFT * 2 ** int(np.log2(scale)), HOP * 2 ** int(np.log2(scale))
    D = _stft(y.astype(np.float32), n_fft, hop)
    P = np.abs(D) ** 2
    # Noise floor per frequency: the quiet moments of each band (minimum
    # statistics). Music keeps moving; steady noise sits at the floor.
    floor = np.percentile(P, FLOOR_PCT, axis=1, keepdims=True) + 1e-12
    excess = np.clip(P - floor, 0, None)
    snr = 10 * np.log10(excess.mean() / floor.mean() + 1e-9)
    # Spectral gating with a soft Wiener-style mask, smoothed so it doesn't
    # leave "musical noise" chirps behind.
    gain = excess / (excess + GATE * floor)
    gain = scipy.ndimage.uniform_filter(gain, size=(3, 5))
    gain = np.maximum(gain, GATE_FLOOR)
    out = librosa.istft(D * gain, hop_length=hop, window="hann", length=len(y))
    return out.astype(np.float32), float(snr)


def noise_report(y48: np.ndarray | None, y_fp: np.ndarray) -> dict:
    """What is in the background, and how loud. `y48` is the recording at
    48 kHz (for the neural model), `y_fp` at the fingerprint rate.

    Background sounds are named by a classifier trained on real recordings
    (rain, traffic, talking, ...) mixed under real songs (scripts/
    train_noise.py). It listens to each 5 s of the recording and to what the
    noise filter removed from it, and names a sound only when it clearly
    beats "just music" (5% false alarms on plain music in tests)."""
    from . import deep

    hum = _hum(y_fp, FP_SR)
    _, snr = denoise(y_fp, FP_SR, hum)
    sounds: list[dict] = []
    model = _classifier()
    if model is not None and y48 is not None and deep.available():
        win = deep.SR * 5
        chunks = [y48[i:i + win] for i in range(0, max(1, len(y48) - win // 2), win)]
        chunks = [c for c in chunks if len(c) >= 2 * deep.SR] or [y48]
        removed = [(c - denoise(c, deep.SR, hum)[0]).astype(np.float32) for c in chunks]
        X = np.hstack([deep.embed_waves(chunks), deep.embed_waves(removed)])
        clf, thresh = model["classifier"], model["threshold"]
        p = clf.predict_proba(X)
        classes = list(clf.classes_)
        none = classes.index("none")
        p[:, none] = 0
        # A sound counts by its two strongest windows (one for short clips),
        # so one odd window doesn't raise a false alarm.
        k = min(2, len(chunks))
        strength = np.sort(p, axis=0)[-k:].mean(axis=0)
        for j in np.argsort(-strength)[:3]:
            if strength[j] >= thresh:
                sounds.append({"label": classes[j], "confidence": round(float(strength[j]), 2),
                               "in_windows": int((p[:, j] >= thresh).sum()), "windows": len(chunks)})
    if hum:
        sounds.insert(0, {"label": f"Electrical hum ({hum} Hz)", "confidence": None})
    level = "clean" if snr >= 15 else "some noise" if snr >= 6 else "noisy" if snr >= 0 else "very noisy"
    return {"snr_db": round(snr, 1), "level": level, "hum_hz": hum, "background": sounds}


# -------------------------------------------------------------- fingerprints
def peaks(y: np.ndarray, density: int = PEAKS_PER_SEC) -> tuple[np.ndarray, np.ndarray]:
    """Spectrogram peaks (time frame, frequency bin): local maxima that stand
    out from their neighbourhood, the strongest few per second."""
    S = np.log(np.abs(_stft(y))[FMIN_BIN:FMAX_BIN] + 1e-6)
    # Whiten per band so loud bass doesn't take every peak.
    S = S - np.median(S, axis=1, keepdims=True)
    local = scipy.ndimage.maximum_filter(S, size=(21, 13), mode="constant", cval=-np.inf)
    f, t = np.nonzero((S == local) & (S > 1.0))
    if not f.size:
        return np.array([], int), np.array([], int)
    strength = S[f, t]
    # Keep the strongest PEAKS_PER_SEC per second, spread over time.
    per_block = max(1, int(density * HOP * 43 / FP_SR))  # ~1 s blocks of 43 frames
    block = t // 43
    keep = np.zeros(f.size, dtype=bool)
    order = np.lexsort((-strength, block))
    _, first = np.unique(block[order], return_index=True)
    rank = np.arange(order.size) - np.repeat(first, np.diff(np.r_[first, order.size]))
    keep[order[rank < per_block]] = True
    t, f = t[keep], f[keep] + FMIN_BIN
    o = np.argsort(t, kind="stable")
    return t[o], f[o]


def hashes(y: np.ndarray, density: int = PEAKS_PER_SEC, fanout: int = FANOUT) -> tuple[np.ndarray, np.ndarray]:
    """(hash, anchor time) pairs. hash = f1 (9 bits) | f2 (9 bits) | dt (6 bits).
    Queries use more peaks than the index: in noise some of a song's peaks
    are lost, and extra query peaks give them more chances to line up."""
    t, f = peaks(y, density)
    hs, ts = [], []
    n = t.size
    for k in range(1, fanout * 3 + 1):  # targets: the next peaks in time
        if k >= n:
            break
        dt = t[k:] - t[:-k]
        ok = (dt >= 1) & (dt <= MAX_DT)
        if not ok.any():
            continue
        a = np.flatnonzero(ok)
        hs.append((f[a].astype(np.uint32) << 15) | (f[a + k].astype(np.uint32) << 6) | dt[a].astype(np.uint32))
        ts.append(t[a])
    if not hs:
        return np.array([], np.uint32), np.array([], np.int32)
    h, tt = np.concatenate(hs), np.concatenate(ts).astype(np.int32)
    # At most FANOUT targets per anchor: keep the nearest ones.
    key = np.lexsort((h & 63, tt))
    h, tt = h[key], tt[key]
    _, first = np.unique(tt, return_index=True)
    rank = np.arange(tt.size) - np.repeat(first, np.diff(np.r_[first, tt.size]))
    keep = rank < fanout
    return h[keep], tt[keep]


class _Table:
    """Hashes sorted for lookup: hash, song slot, anchor time."""

    def __init__(self, ids, h, song, t):
        self.ids, self.h, self.song, self.t = ids, h, song, t

    @classmethod
    def empty(cls):
        return cls(np.array([], np.int64), np.array([], np.uint32), np.array([], np.int32), np.array([], np.int16))

    def lookup(self, qh: np.ndarray, qt: np.ndarray):
        """(deezer id, time offset) for every hash the query shares."""
        if not qh.size or not self.h.size:
            return np.array([], np.int64), np.array([], np.int32)
        lo = np.searchsorted(self.h, qh, "left")
        hi = np.searchsorted(self.h, qh, "right")
        cnt = hi - lo
        total = int(cnt.sum())
        if total == 0:
            return np.array([], np.int64), np.array([], np.int32)
        qi = np.repeat(np.arange(qh.size), cnt)
        pos = np.repeat(lo - np.cumsum(np.r_[0, cnt[:-1]]), cnt) + np.arange(total)
        return self.ids[np.asarray(self.song[pos])], np.asarray(self.t[pos], np.int32) - qt[qi]


class FingerprintIndex:
    """Hashes of song previews, keyed by Deezer id.

    The main table (scripts/build_fingerprints.py) is memory-mapped from
    data/fingerprints/, so a large index costs little memory. Songs
    fingerprinted later (on the spot, during identification) are kept as
    small files in data/fp_cache/ and held in a second, in-memory table."""

    def __init__(self, path: Path | None = None, cache_dir: Path | None = None):
        self.path = Path(path if path is not None else DB_PATH)
        self.cache_dir = Path(cache_dir if cache_dir is not None else CACHE_DIR)
        self._lock = threading.Lock()
        self.main = _Table.empty()
        self.extra = _Table.empty()
        self._main_ids: set[int] = set()
        self._extra: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._dirty = False
        self.load()

    def load(self):
        if (self.path / "h.npy").exists():
            m = {k: np.load(self.path / f"{k}.npy", mmap_mode="r") for k in ("h", "song", "t")}
            ids = np.load(self.path / "ids.npy")
            self.main = _Table(ids, m["h"], m["song"], m["t"])
            self._main_ids = set(ids.tolist())
        if self.cache_dir.exists():
            for f in self.cache_dir.glob("*.npz"):
                try:
                    did = int(f.stem)
                    if did not in self._main_ids:
                        d = np.load(f)
                        self._extra[did] = (d["h"], d["t"])
                except (ValueError, OSError):
                    continue
            self._dirty = True

    def __len__(self):
        return len(self._main_ids) + len(self._extra)

    def has(self, deezer_id: int) -> bool:
        return int(deezer_id) in self._main_ids or int(deezer_id) in self._extra

    def add(self, deezer_id: int, h: np.ndarray, t: np.ndarray, persist: bool = True):
        if self.has(deezer_id):
            return
        if persist:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(self.cache_dir / f"{int(deezer_id)}.npz", h=h.astype(np.uint32), t=t.astype(np.int16))
        with self._lock:
            self._extra[int(deezer_id)] = (h.astype(np.uint32), t.astype(np.int16))
            self._dirty = True

    def _rebuild_extra(self):
        with self._lock:
            if not self._dirty:
                return
            ids = list(self._extra)
            if ids:
                h = np.concatenate([self._extra[i][0] for i in ids])
                s = np.concatenate([np.full(self._extra[i][0].size, k, np.int32) for k, i in enumerate(ids)])
                t = np.concatenate([self._extra[i][1] for i in ids])
                o = np.argsort(h, kind="stable")
                self.extra = _Table(np.array(ids, np.int64), h[o], s[o], t[o])
            self._dirty = False

    def match(self, qh: np.ndarray, qt: np.ndarray, only: set[int] | None = None, top: int = 10) -> list[dict]:
        """Songs whose hashes line up with the query's at one time offset.
        Returns [{deezer_id, score, offset_s}] best first; score = hashes
        agreeing on the best offset (±1 frame)."""
        self._rebuild_extra()
        parts = [tbl.lookup(qh, qt) for tbl in (self.main, self.extra)]
        song = np.concatenate([p[0] for p in parts])
        off = np.concatenate([p[1] for p in parts])
        if only is not None and song.size:
            keep = np.isin(song, list(only))
            song, off = song[keep], off[keep]
        if not song.size:
            return []
        # Histogram of (song, offset); ±1 frame tolerance via binning by 2
        # and adding the better neighbouring bin.
        ub, inv = np.unique(song, return_inverse=True)
        key = inv.astype(np.int64) * 100_000 + (off // 2 + 50_000)
        u, c = np.unique(key, return_counts=True)
        nxt = np.r_[c[1:], 0] * (np.r_[u[1:], -10] == u + 1)
        prv = np.r_[0, c[:-1]] * (np.r_[-10, u[:-1]] == u - 1)
        total = c + np.maximum(nxt, prv)
        s_of = u // 100_000
        order = np.lexsort((-total, s_of))
        first = np.r_[True, s_of[order][1:] != s_of[order][:-1]]
        best = order[first]
        best = best[np.argsort(-total[best])][:top]
        return [{"deezer_id": int(ub[s_of[k]]), "score": int(total[k]),
                 "offset_s": round(int((u[k] % 100_000) - 50_000) * 2 * HOP / FP_SR, 1)} for k in best]

    @staticmethod
    def write_main(path: Path, entries: dict[int, tuple[np.ndarray, np.ndarray]]):
        """Write a main table from {deezer id: (hashes, times)}."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        ids = list(entries)
        sizes = np.array([entries[i][0].size for i in ids])
        h = np.empty(sizes.sum(), np.uint32)
        song = np.empty(sizes.sum(), np.int32)
        t = np.empty(sizes.sum(), np.int16)
        pos = 0
        for k, i in enumerate(ids):
            n = sizes[k]
            h[pos:pos + n], t[pos:pos + n] = entries[i][0], entries[i][1]
            song[pos:pos + n] = k
            pos += n
        o = np.argsort(h, kind="stable")
        for name, arr in (("h", h[o]), ("song", song[o]), ("t", t[o]), ("ids", np.array(ids, np.int64))):
            tmp = path / f"{name}.tmp.npy"
            np.save(tmp, arr)
            os.replace(tmp, path / f"{name}.npy")


def pack_cache(path: Path | None = None, cache_dir: Path | None = None, chunk: int = 8_000_000) -> int:
    """Merge the songs in data/fp_cache/ into the memory-mapped main table.

    The main table is sorted by hash, and so are the new songs, so they are
    merged in a single streamed pass straight to disk (little memory, even
    with the full 40,000-song table). Returns the number of songs added."""
    path = Path(path if path is not None else DB_PATH)
    cache_dir = Path(cache_dir if cache_dir is not None else CACHE_DIR)
    old = FingerprintIndex(path, cache_dir=path / "__none__")
    files, new = {}, {}
    for f in sorted(cache_dir.glob("*.npz")) if cache_dir.exists() else []:
        try:
            did = int(f.stem)
        except ValueError:
            continue
        files[did] = f
        if did not in old._main_ids and did not in new:
            try:
                d = np.load(f)
                new[did] = (d["h"].astype(np.uint32), d["t"].astype(np.int16))
            except (OSError, ValueError, KeyError):
                continue
    if not new:
        for f in files.values():
            f.unlink(missing_ok=True)
        return 0
    if not old._main_ids:
        FingerprintIndex.write_main(path, new)
    else:
        base = len(old.main.ids)
        ids = list(new)
        h2 = np.concatenate([new[i][0] for i in ids])
        t2 = np.concatenate([new[i][1] for i in ids])
        s2 = np.concatenate([np.full(new[i][0].size, base + k, np.int32) for k, i in enumerate(ids)])
        o = np.argsort(h2, kind="stable")
        h2, t2, s2 = h2[o], t2[o], s2[o]
        h1, s1, t1 = old.main.h, old.main.song, old.main.t
        n, m = h1.size, h2.size
        # Final position of each new entry: after the old entries with a
        # hash <= its own, plus the new entries before it.
        at = np.searchsorted(h1, h2, side="right") + np.arange(m)
        outs = {}
        for name, dtype in (("h", np.uint32), ("song", np.int32), ("t", np.int16)):
            outs[name] = np.lib.format.open_memmap(path / f"{name}.tmp.npy", mode="w+", dtype=dtype, shape=(n + m,))
        for a in range(0, n + m, chunk):
            b = min(a + chunk, n + m)
            lo, hi = np.searchsorted(at, [a, b])  # new entries in [a, b)
            is_new = np.zeros(b - a, bool)
            is_new[at[lo:hi] - a] = True
            a1 = a - lo  # old entries before a
            b1 = a1 + (b - a) - (hi - lo)
            for name, old_arr, new_arr in (("h", h1, h2), ("song", s1, s2), ("t", t1, t2)):
                out = outs[name]
                seg = np.empty(b - a, out.dtype)
                seg[is_new] = new_arr[lo:hi]
                seg[~is_new] = old_arr[a1:b1]
                out[a:b] = seg
        for name, out in outs.items():
            out.flush()
            del out
        np.save(path / "ids.tmp.npy", np.r_[old.main.ids, np.array(ids, np.int64)])
        for name in ("h", "song", "t", "ids"):
            os.replace(path / f"{name}.tmp.npy", path / f"{name}.npy")
    for f in files.values():
        f.unlink(missing_ok=True)
    return len(new)


def reload_index() -> FingerprintIndex:
    """Swap in a fresh index after the main table was rewritten on disk.
    Requests already matching keep the old memory maps, which stay valid."""
    import time

    global _index
    fresh = FingerprintIndex()
    with _index_lock:
        _index = fresh
        _index_stamp.update(checked=time.monotonic(), mtime=_main_mtime(), **{"for": fresh})
    return fresh


_index: FingerprintIndex | None = None
_index_lock = threading.Lock()


_index_stamp = {"checked": 0.0, "mtime": None, "for": None}


def _main_mtime() -> float | None:
    try:
        return (DB_PATH / "ids.npy").stat().st_mtime
    except OSError:
        return None


def index() -> FingerprintIndex:
    """The shared index. If the main table was repacked on disk (by
    scripts/update_charts.py or the daily chart refresh), the new one is
    picked up within a minute."""
    import time

    global _index
    with _index_lock:
        if _index is None:
            _index = FingerprintIndex()
        if _index_stamp["for"] is not _index:  # a new index (or one set by tests)
            _index_stamp.update(checked=time.monotonic(), mtime=_main_mtime(), **{"for": _index})
            return _index
        if time.monotonic() - _index_stamp["checked"] < 60:
            return _index
        _index_stamp["checked"] = time.monotonic()
        mtime = _main_mtime()
        if mtime == _index_stamp["mtime"]:
            return _index
        _index_stamp["mtime"] = mtime
    return reload_index()


def fingerprint_preview(deezer_id: int) -> bool:
    """Download one song's preview and add its fingerprints to the index."""
    from . import deezer

    idx = index()
    if idx.has(deezer_id):
        return True
    url = deezer.preview_for(int(deezer_id))
    if not url:
        return False
    path = deezer.download_preview(url)
    try:
        y = decode(path, FP_SR)
    except ValueError:
        return False
    finally:
        os.unlink(path)
    h, t = hashes(y)
    idx.add(int(deezer_id), h, t)
    return True


def fingerprint_many(deezer_ids: list[int], workers: int = 8) -> None:
    todo = [d for d in dict.fromkeys(deezer_ids) if d and not index().has(d)]
    if not todo:
        return
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda d: _safe(fingerprint_preview, d), todo))


def _safe(fn, *a):
    try:
        return fn(*a)
    except Exception:
        return None


# ----------------------------------------------------------------- matching
def confidence(score: int, runner_up: int) -> float:
    """0..1 from aligned hashes. In tests a song that isn't the one playing
    lined up at most 6 hashes by chance; the right one ~20 with talking as
    loud as the music."""
    lead = score - max(runner_up, 5)
    return float(np.clip(1 - np.exp(-max(lead, 0) / 5), 0, 0.99))


MATCH_MIN = 8  # aligned hashes for a song to count as found
TWIN_SHARE = 0.5  # a runner-up this close (and well above chance) is the same recording


def runner_up(scores: list[int]) -> int:
    """The best score of a *different* song, for confidence. Charts and the
    catalog often hold one recording twice (single and album release, a
    soundtrack edition): both line up equally, which is no doubt at all.
    Chance matches line up at most ~6 hashes, so a runner-up with at least
    half the best score and twice MATCH_MIN is taken as the same recording."""
    if not scores:
        return 0
    for s in scores[1:]:
        if not (s >= TWIN_SHARE * scores[0] and s >= 2 * MATCH_MIN):
            return s
    return 0


QUERY_DENSITY, QUERY_FANOUT = 64, 12  # tuned on noisy clips (see README)


def match_audio(y_fp: np.ndarray, hum: int | None, only: set[int] | None = None) -> list[dict]:
    """Match the raw and the cleaned recording; keep each song's best."""
    cleaned, _ = denoise(y_fp, FP_SR, hum)
    out: dict[int, dict] = {}
    for sig, label in ((y_fp, "raw"), (cleaned, "cleaned")):
        qh, qt = hashes(sig, QUERY_DENSITY, QUERY_FANOUT)
        for m in index().match(qh, qt, only=only, top=15):
            if m["score"] > out.get(m["deezer_id"], {"score": -1})["score"]:
                out[m["deezer_id"]] = {**m, "via": label}
    return sorted(out.values(), key=lambda m: -m["score"])


QUICK_SURE = 0.85  # stop listening early at this confidence


def quick_check(source: bytes | str) -> dict:
    """Fingerprints only, for the first seconds of a recording still in
    progress: tells the page whether it can stop listening. No neural
    model, no searching new previews: a few hundred milliseconds."""
    return quick_match(decode(source, FP_SR, MAX_SECONDS))


def quick_match(y_fp: np.ndarray) -> dict:
    matches = match_audio(y_fp, _hum(y_fp, FP_SR))[:6]
    if not matches or matches[0]["score"] < MATCH_MIN:
        return {"sure": False, "confidence": 0.0, "seconds": round(len(y_fp) / FP_SR, 1)}
    conf = confidence(matches[0]["score"], runner_up([m["score"] for m in matches]))
    return {"sure": conf >= QUICK_SURE, "confidence": round(conf, 2),
            "deezer_id": int(matches[0]["deezer_id"]), "seconds": round(len(y_fp) / FP_SR, 1)}


# ---------------------------------------------------------------- pipeline
SHORTLIST = 40  # sound-alike songs whose previews are checked on the spot
MAX_SECONDS = 25
SILENT_RMS = 10 ** (-60 / 20)  # -60 dBFS: a muted or blocked microphone


def _song(eng, deezer_id: int, row_of: dict) -> dict | None:
    """Display info for a Deezer id: from the catalog if it is there."""
    from . import deezer

    row = row_of.get(int(deezer_id))
    if row is not None:
        info = eng.song_info(row)
        return {"title": info["title"], "artists": info["artists"], "cover": info.get("cover"),
                "track_id": info["track_id"], "deezer_id": int(deezer_id), "in_catalog": True,
                "genres": info["genres"][:3]}
    hit = deezer.track(int(deezer_id))
    if not hit:
        return None
    return {"title": hit["title"], "artists": hit["artist"], "cover": hit.get("cover"),
            "track_id": f"dz:{int(deezer_id)}", "deezer_id": int(deezer_id), "in_catalog": False,
            "genres": []}


def _hint_candidates(eng, hint: str) -> list[dict]:
    """Songs that fit words the listener remembers (title, artist or a line).
    Catalog matches first, then Deezer's search, which also knows newer songs."""
    from . import deezer, lyrics_search

    out, seen = [], set()
    idx = eng.deep_index
    if len(hint.split()) >= 3:  # maybe a line of the lyrics
        for h in lyrics_search.search(hint, limit=3):
            seen.add(((h["title"] or "").lower(), (h["artist"] or "").lower()))
            out.append({"deezer_id": h["deezer_id"], "row": None})
    for c in eng.search(hint, limit=6):
        did = int(idx.deezer_id[c["row"]]) if idx is not None and idx.deezer_id[c["row"]] > 0 else 0
        key = (c["title"].lower(), c["main_artist"].lower())
        if key not in seen:
            seen.add(key)
            out.append({"deezer_id": did, "row": c["row"]})
    for hit in deezer.search_tracks(hint, limit=8):
        key = ((hit["title"] or "").lower(), (hit["artist"] or "").lower())
        if key not in seen:
            seen.add(key)
            out.append({"deezer_id": int(hit["id"]), "row": None})
    return out


_row_cache: dict = {}


def _row_of(idx, df=None) -> dict:
    """Deezer id -> catalog row (built once per deep index).

    About 1,000 Deezer ids belong to several catalog versions of one song
    (remasters, remixes, live, "with ..." editions). Show the plain one: the
    shortest title, then the most popular."""
    if idx is None:
        return {}
    key = (id(idx), int((idx.deezer_id > 0).sum()))
    if key not in _row_cache:
        ok = np.flatnonzero(idx.deezer_id > 0)
        if df is not None and len(df) == len(idx.deezer_id):
            names = df["track_name"].astype(str).str.len().to_numpy()[ok]
            pop = df["popularity"].to_numpy()[ok] if "popularity" in df else np.zeros(len(ok))
            ok = ok[np.lexsort((pop, -names))]  # best last, so it wins in the dict
        _row_cache.clear()
        _row_cache[key] = dict(zip(idx.deezer_id[ok].astype(np.int64).tolist(), ok.tolist()))
    return _row_cache[key]


def _same_song_key(song: dict) -> tuple[str, str]:
    from .catalog import base_title, normalize

    first_artist = str(song.get("artists") or "").split(",")[0]
    return normalize(base_title(song.get("title") or "")), normalize(first_artist)


def _words_heard(source) -> str:
    """Words sung in the recording ('' if none usable)."""
    try:
        return lyrics_heard.transcribe(decode(source, lyrics_heard.SR, MAX_SECONDS))
    except Exception:
        return ""


def _from_service(source) -> list[dict]:
    """Songs a configured recognition service finds in the recording."""
    try:
        return external.recognise(decode(source, external.SR, MAX_SECONDS))
    except Exception:
        return []


def _short(text: str, n: int = 12) -> str:
    words = text.split()
    return " ".join(words[:n]) + ("…" if len(words) > n else "")


def _heard_candidates(heard: str, emb, idx, row_of: dict) -> list[int]:
    """Songs whose lyrics fit the words heard, the ones that also sound like
    the recording first."""
    from . import lyrics_search

    hits = lyrics_search.search(heard, HEARD_SEARCH)
    if emb is None or idx is None:
        return [int(h["deezer_id"]) for h in hits]
    sims = []
    for h in hits:
        r = row_of.get(int(h["deezer_id"]))
        sims.append(float(idx.vec[r] @ emb) if r is not None and idx.has[r] else None)
    known = [x for x in sims if x is not None]
    fill = min(known) if known else 0.0
    order = sorted(range(len(hits)), key=lambda i: -(HEARD_SOUND_WEIGHT * (sims[i] if sims[i] is not None else fill)
                                                     + 1 / (1 + 0.3 * i)))
    return [int(hits[i]["deezer_id"]) for i in order]


def _heard_check_ids(heard: str, heard_ids: list[int]) -> list[int]:
    """Songs to fingerprint and match against the recording when words were
    heard: the lyric matches, then Deezer's title search on the start and
    the end of the transcript (titles are often sung). Only being among them
    matters here, not the order: a fingerprint match settles it."""
    from . import deezer

    words = heard.split()
    queries = [" ".join(words[:8])] + ([" ".join(words[-8:])] if len(words) > 10 else [])
    titled = [int(h["id"]) for q in queries for h in deezer.search_tracks(q, limit=HEARD_TITLE_SEARCH)]
    return list(dict.fromkeys(heard_ids + titled))[:HEARD_CHECK]


HEARD_SEARCH = 8  # lyric search results to weigh by sound
HEARD_TITLE_SEARCH = 6  # Deezer title results per query, checked by fingerprint
HEARD_CHECK = 20  # songs fingerprinted on the spot from the words heard
HEARD_SOUND_WEIGHT = 4.0  # see scripts/evaluate_words.py


def identify_recording(source: bytes | str, eng, hint: str = "", use_neural: bool = True) -> dict:
    """The whole pipeline for one recording. Returns the noise report and up
    to 8 candidate songs, best first, each with how it was found."""
    import time

    from . import deep

    t0 = time.time()
    y_fp = decode(source, FP_SR, MAX_SECONDS)
    neural = use_neural and deep.available()
    y48 = decode(source, deep.SR, MAX_SECONDS) if neural else None
    seconds = len(y_fp) / FP_SR
    if np.sqrt(np.mean(y_fp.astype(np.float64) ** 2)) < SILENT_RMS:
        raise ValueError("The recording is silent: nothing reached the microphone. Check that the right "
                         "microphone is selected and not muted, then try again closer to the music.")
    hum = _hum(y_fp, FP_SR)
    # Naming the background takes the neural model most of a second: do it
    # while the fingerprints are matched.
    noise_job = ThreadPoolExecutor(1).submit(noise_report, y48, y_fp)
    idx = eng.deep_index
    row_of = _row_of(idx, getattr(eng, "df", None))

    # 1. Fingerprints against everything already indexed.
    matches = match_audio(y_fp, hum)
    found = matches and matches[0]["score"] >= MATCH_MIN
    # Not found: the recording may be from outside the song's preview. Listen
    # for the words sung (in parallel with the neural shortlist below).
    words_job = None
    if not found and use_neural and lyrics_heard.available():
        words_job = ThreadPoolExecutor(1).submit(_words_heard, source)
    # A full-song recognition service, if the server owner set one up: it
    # knows the whole song (and, with ACRCloud, hummed tunes).
    service_job = None
    if not found and external.available():
        service_job = ThreadPoolExecutor(1).submit(_from_service, source)
    sound_alike: dict[int, float] = {}
    emb = None
    # 2. Not found: shortlist by sound with the neural model, fingerprint
    #    those previews now and match again.
    if neural and idx is not None and idx.has.sum() >= 1000:
        emb = deep.embed_audio(y48)
        sims = idx.vec @ emb
        sims[~idx.has | (idx.deezer_id <= 0)] = -1
        top = np.argpartition(-sims, SHORTLIST)[:SHORTLIST]
        top = top[np.argsort(-sims[top])]
        sound_alike = {int(idx.deezer_id[r]): float(sims[r]) for r in top}
        if not found:
            fingerprint_many(list(sound_alike))
    # 3. Words the listener remembers: check those songs too.
    hinted: list[int] = []
    if hint.strip():
        cands = _hint_candidates(eng, hint.strip()[:200])
        hinted = [c["deezer_id"] for c in cands if c["deezer_id"]]
        fingerprint_many(hinted)
    if not found:
        matches = match_audio(y_fp, hum)
    heard = words_job.result() if words_job else ""
    heard_ids = _heard_candidates(heard, emb, idx, row_of) if heard else []
    # 4. The words point to songs that may not be indexed: fingerprint them
    #    now and match the recording again, so a guess can become a match.
    if heard and not (matches and matches[0]["score"] >= MATCH_MIN):
        check = _safe(_heard_check_ids, heard, heard_ids) or heard_ids
        fingerprint_many(check)
        verified = match_audio(y_fp, hum, only=set(check))
        if verified and verified[0]["score"] >= MATCH_MIN:
            best = {m["deezer_id"]: m for m in matches}
            for m in verified:
                if m["score"] > best.get(m["deezer_id"], {"score": -1})["score"]:
                    best[m["deezer_id"]] = {**m, "via_words": True}
            matches = sorted(best.values(), key=lambda m: -m["score"])

    service = service_job.result() if service_job else []
    service_ids = [x["deezer_id"] for x in service if x["deezer_id"]]
    if service_ids:  # their previews are worth having in the index too
        fingerprint_many(service_ids)

    # Candidates: fingerprint matches, then sound-alike and word matches.
    scores = [m["score"] for m in matches]
    out, seen, same = [], set(), set()
    fp_sure = bool(matches and matches[0]["score"] >= MATCH_MIN
                   and confidence(matches[0]["score"], runner_up(scores)) >= 0.5)
    if not fp_sure:
        for x in service[:3]:
            song = (_song(eng, x["deezer_id"], row_of) if x["deezer_id"] else None) or {
                "title": x["title"], "artists": x["artists"], "cover": None, "track_id": "",
                "deezer_id": x["deezer_id"], "in_catalog": False, "genres": []}
            key = _same_song_key(song)
            if key in same:
                continue
            same.add(key)
            what = "the hummed or sung tune" if x["humming"] else "the whole song"
            conf = x["score"] * (0.6 if x["humming"] else 0.95)
            out.append({**song, "confidence": round(conf, 2), "kind": "hummed" if x["humming"] else "service",
                        "service": x["service"],
                        "why": f"Recognised by {x['service']}, which matches {what}"})
            if x["deezer_id"]:
                seen.add(x["deezer_id"])
    for i, m in enumerate(matches):
        if m["score"] < 6 and out:
            break
        conf = confidence(m["score"], runner_up(scores) if i == 0 else scores[0])
        if conf <= 0 and m["score"] < MATCH_MIN:
            continue
        song = _song(eng, m["deezer_id"], row_of)
        key = song and _same_song_key(song)
        if song and key in same:  # another release of a song already listed
            seen.add(m["deezer_id"])
            continue
        if song:
            same.add(key)
            why = f"Fingerprint match: {m['score']} sound points line up"
            if m.get("via") == "cleaned":
                why += " after filtering out the background"
            if m.get("via_words"):
                why += f" (checked because of the words heard: \u201c{_short(heard)}\u201d)"
            out.append({**song, "confidence": round(conf, 2), "kind": "fingerprint", "why": why,
                        "at_s": m["offset_s"]})
            seen.add(m["deezer_id"])
    for did in hinted:
        if did in seen or len(out) >= 8:
            continue
        song = _song(eng, did, row_of)
        if song and _same_song_key(song) in same:
            continue
        if song:
            same.add(_same_song_key(song))
            out.append({**song, "confidence": 0.3 if did in sound_alike else 0.15, "kind": "words",
                        "why": "Matches the words you entered" + (" and sounds alike" if did in sound_alike else "")})
            seen.add(did)
    for k, did in enumerate(heard_ids):
        if did in seen or len(out) >= 8:
            continue
        song = _song(eng, did, row_of)
        if song and _same_song_key(song) in same:
            continue
        if song:
            same.add(_same_song_key(song))
            alike = did in sound_alike
            out.append({**song, "confidence": (0.35 if alike else 0.25) if k == 0 else (0.15 if alike else 0.1),
                        "kind": "heard", "why": f"Words heard in the recording: \u201c{_short(heard)}\u201d"
                                                + (" (and it sounds alike)" if alike else "")})
            seen.add(did)
    # With a sure match, a few alternatives are enough.
    sure = bool(out and out[0]["kind"] in ("fingerprint", "service") and out[0]["confidence"] >= 0.5)
    cap = min(8, len(out) + 3) if sure else 8
    sims = sorted(sound_alike.values(), reverse=True)
    hi, lo = (sims[0], sims[min(9, len(sims) - 1)]) if sims else (1.0, 0.0)
    for did, sim in sorted(sound_alike.items(), key=lambda kv: -kv[1]):
        if did in seen or len(out) >= cap:
            continue
        song = _song(eng, did, row_of)
        if song and _same_song_key(song) in same:
            continue
        if song:
            same.add(_same_song_key(song))
            # Up to 25%, by how close it is compared with the shortlist.
            rel = (sim - lo) / (hi - lo + 1e-6)
            out.append({**song, "confidence": round(float(np.clip(0.05 + 0.2 * rel, 0.03, 0.25)), 2),
                        "kind": "sound", "why": "Sounds very much like your recording (neural listening); "
                                                "may be another part of this song or a similar one"})
            seen.add(did)
    noise = noise_job.result()
    return {"seconds": round(seconds, 1), "noise": noise, "found": sure, "heard": heard,
            "service": ", ".join(external.services()) if service_job else "",
            "candidates": out, "indexed_songs": len(index()), "took_s": round(time.time() - t0, 1)}
