"""How well does Identify recognise songs through real background noise?

Takes songs from the fingerprint index, cuts a clip from each preview (like a
phone hearing part of the song), mixes in a real background recording at a
given loudness (ESC-50 sounds held out from noise training, or real voices
for talking and crowd chatter), optionally squeezes it through a phone-like
band (300-3400 Hz), and runs the same matching as the website.

    python scripts/evaluate_identify.py --songs 100 --seconds 10
    python scripts/evaluate_identify.py --early   # when the page can stop listening
"""
import argparse
import io
import os
import sys
from pathlib import Path

import numpy as np
import scipy.signal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_noise import ESC_FILES, SPEECH_FILE, fetch  # noqa: E402

from soundmatch import deezer, identify  # noqa: E402

SR = identify.FP_SR


def load(b: bytes) -> np.ndarray:
    import librosa
    import soundfile as sf

    y, sr = sf.read(io.BytesIO(b), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    return librosa.resample(y, orig_sr=sr, target_sr=SR)


def main():
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser()
    ap.add_argument("--songs", type=int, default=100)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--early", action="store_true",
                    help="check after 4, 7 and 10 s like the page does; also songs not indexed")
    args = ap.parse_args()
    rng = np.random.default_rng(7)

    # Background recordings: ESC-50 fold 5 (not used to train the classifier).
    noises = {"talking": [], "crowd": [], "street & traffic": [], "rain & wind": [], "household & people": []}
    groups = {"street & traffic": {"engine", "car_horn", "siren", "train", "airplane", "helicopter"},
              "rain & wind": {"rain", "wind", "thunderstorm", "sea_waves"},
              "household & people": {"vacuum_cleaner", "washing_machine", "clapping", "laughing", "footsteps",
                                     "keyboard_typing", "door_wood_knock", "crying_baby", "dog"}}
    for f in ESC_FILES:
        for r in pq.read_table(fetch(f), columns=["category", "fold", "audio"]).to_pylist():
            if r["fold"] != 5:
                continue
            for g, cats in groups.items():
                if r["category"] in cats:
                    noises[g].append(load(r["audio"]["bytes"]))
    voices = [load(r["audio"]["bytes"]) for r in pq.read_table(fetch(SPEECH_FILE), columns=["audio"]).to_pylist()]
    noises["talking"] = voices[-15:]
    for _ in range(15):
        k = rng.integers(3, 7)
        n = max(len(v) for v in voices)
        noises["crowd"].append(sum(np.resize(voices[i], n) for i in rng.choice(len(voices), k, replace=False)))

    idx = identify.index()
    ids = [int(i) for i in rng.choice(sorted(idx._main_ids | set(idx._extra)), args.songs, replace=False)]
    clips = {}
    for d in ids:
        url = deezer.preview_for(d)
        if not url:
            continue
        p = deezer.download_preview(url)
        try:
            y = identify.decode(p, SR)
        except ValueError:
            continue
        finally:
            os.unlink(p)
        n = int(args.seconds * SR)
        if len(y) > n:
            s = rng.integers(0, len(y) - n)
            clips[d] = y[s:s + n].astype(np.float64)
    print(f"{len(clips)} songs, {args.seconds:.0f} s clips, index of {len(idx)} songs")
    phone = scipy.signal.butter(4, [300, 3400], "band", fs=SR, output="sos")

    def run(kind, snr, band=False):
        right = 0
        for d, q in clips.items():
            y = q
            if kind:
                pool = noises[kind]
                n = np.resize(pool[rng.integers(len(pool))], len(q)).astype(np.float64)
                y = q + n * np.sqrt(np.mean(q ** 2) / (np.mean(n ** 2) * 10 ** (snr / 10) + 1e-12))
            if band:
                y = scipy.signal.sosfilt(phone, y)
            y = y.astype(np.float32)
            res = identify.match_audio(y, identify._hum(y, SR))
            right += bool(res) and res[0]["score"] >= identify.MATCH_MIN and same_song(res[0]["deezer_id"], d)
        return right / len(clips)

    if args.early:
        return early(clips, noises, rng, args)

    print(f"{'background':<22}{'music 6 dB louder':>18}{'equally loud':>14}{'noise 6 dB louder':>19}")
    print(f"{'none':<22}{run(None, 0):>18.2f}")
    for kind in noises:
        print(f"{kind:<22}" + "".join(f"{run(kind, s):>{w}.2f}" for s, w in ((6, 18), (0, 14), (-6, 19))))
    print(f"{'talking, phone mic':<22}" + "".join(f"{run('talking', s, True):>{w}.2f}" for s, w in ((6, 18), (0, 14), (-6, 19))))


_titles: dict[int, tuple] = {}


def same_song(a: int, b: int) -> bool:
    """The same id, or another release of the same recording (single and
    album): Identify lists those as one song."""
    if a == b:
        return True
    from soundmatch.catalog import base_title, normalize

    for d in (a, b):
        if d not in _titles:
            t = deezer.track(d) or {}
            _titles[d] = (normalize(base_title(t.get("title") or "")), normalize(t.get("artist") or ""))
    return bool(_titles[a][0]) and _titles[a] == _titles[b]


def mix(q, pool, snr, rng):
    n = np.resize(pool[rng.integers(len(pool))], len(q)).astype(np.float64)
    return q + n * np.sqrt(np.mean(q ** 2) / (np.mean(n ** 2) * 10 ** (snr / 10) + 1e-12))


def early(clips, noises, rng, args):
    """The page checks what it has heard after 4, 7 and 10 s and stops once
    a check is sure. How soon, and is a sure check ever the wrong song?"""
    times = (4, 7, 10)
    # Songs that are not in the index must never stop the recording.
    idx = identify.index()
    from soundmatch import DATA_DIR
    cat = np.load(DATA_DIR / "deep_index.npz")["deezer_id"].astype(np.int64)
    outside = [int(d) for d in rng.permutation(cat[cat > 0]) if not idx.has(int(d))][: len(clips) // 2]
    out_clips = []
    for d in outside:
        url = deezer.preview_for(d)
        if not url:
            continue
        p = deezer.download_preview(url)
        try:
            y = identify.decode(p, SR)[: int(10 * SR)]
            if len(y) >= 10 * SR:
                out_clips.append(y.astype(np.float64))
        except ValueError:
            pass
        finally:
            os.unlink(p)

    def first_sure(y, want):
        for t in times:
            r = identify.quick_match(y[: int(t * SR)].astype(np.float32))
            if r["sure"]:
                return t, r.get("deezer_id") == want
        return None, None

    print(f"{'background':<26}" + "".join(f"{'by ' + str(t) + ' s':>9}" for t in times) + f"{'wrong stops':>13}")
    for name, kind, snr in (("none", None, 0), ("talking, music +6 dB", "talking", 6),
                            ("crowd, equally loud", "crowd", 0), ("traffic, equally loud", "street & traffic", 0),
                            ("rain & wind, noise +6 dB", "rain & wind", -6)):
        hits, wrong = [], 0
        for d, q in clips.items():
            y = q if kind is None else mix(q, noises[kind], snr, rng)
            t, ok = first_sure(y, d)
            hits.append(t)
            wrong += ok is False
        n = len(hits)
        print(f"{name:<26}" + "".join(f"{sum(h is not None and h <= t for h in hits) / n:>9.2f}" for t in times)
              + f"{wrong:>13}")
    stops = sum(first_sure(y, -1)[0] is not None for y in out_clips)
    print(f"songs not indexed: {stops} of {len(out_clips)} stopped early (should be 0)")


if __name__ == "__main__":
    main()
