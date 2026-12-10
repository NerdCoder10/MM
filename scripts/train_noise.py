"""Train the background-sound classifier for the Identify page.

Real background recordings (ESC-50: rain, dogs, engines, sirens, ... and
LibriSpeech voices for talking and crowd chatter) are mixed under real song
previews at random loudness, from twice as loud as the music to a quarter as
loud. The neural audio model (deep.py) listens to each mix and to the part
the noise filter removes from it; a small classifier learns to name the
background sound from those two, or "none" for plain music.

ESC-50 fold 5 and a fifth of the songs are held out to measure accuracy.

    python scripts/train_noise.py            # ~30 min on a laptop CPU
"""
import argparse
import io
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from soundmatch import DATA_DIR, deep, deezer, identify  # noqa: E402
from soundmatch.catalog import load_catalog  # noqa: E402
from soundmatch.index import DeepIndex  # noqa: E402

HF = "https://huggingface.co/datasets/"
ESC_FILES = ["ashraq/esc50/resolve/main/data/train-00000-of-00002-2f1ab7b824ec751f.parquet",
             "ashraq/esc50/resolve/main/data/train-00001-of-00002-27425e5c1846b494.parquet"]
SPEECH_FILE = "hf-internal-testing/librispeech_asr_dummy/resolve/main/clean/validation-00000-of-00001.parquet"
DOWNLOADS = DATA_DIR / "noise_training"
SR = deep.SR
WIN = 5 * SR  # ESC clips are 5 s

# ESC-50 categories as shown to listeners (similar ones merged).
NAMES = {
    "dog": "Dog barking", "rooster": "Rooster", "pig": "Animals", "cow": "Animals", "frog": "Frogs",
    "cat": "Cat", "hen": "Animals", "insects": "Insects", "sheep": "Animals", "crow": "Birds",
    "rain": "Rain", "sea_waves": "Waves", "crackling_fire": "Fire crackling", "crickets": "Insects",
    "chirping_birds": "Birds", "water_drops": "Running water", "wind": "Wind", "pouring_water": "Running water",
    "toilet_flush": "Running water", "thunderstorm": "Thunder", "crying_baby": "Baby crying",
    "sneezing": "Coughing / sneezing", "clapping": "Applause", "breathing": "Breathing / snoring",
    "coughing": "Coughing / sneezing", "footsteps": "Footsteps", "laughing": "Laughter",
    "brushing_teeth": "Household sounds", "snoring": "Breathing / snoring", "drinking_sipping": "Household sounds",
    "door_wood_knock": "Knocking", "mouse_click": "Typing / clicking", "keyboard_typing": "Typing / clicking",
    "door_wood_creaks": "Door creaking", "can_opening": "Household sounds", "washing_machine": "Washing machine",
    "vacuum_cleaner": "Vacuum cleaner", "clock_alarm": "Alarm", "clock_tick": "Clock ticking",
    "glass_breaking": "Glass breaking", "helicopter": "Helicopter", "chainsaw": "Power tools",
    "siren": "Siren", "car_horn": "Car horn", "engine": "Engine", "train": "Train",
    "church_bells": "Bells", "airplane": "Airplane", "fireworks": "Fireworks", "hand_saw": "Power tools",
}


def fetch(path: str) -> Path:
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    out = DOWNLOADS / Path(path).name
    if not out.exists():
        print("downloading", Path(path).name, flush=True)
        urllib.request.urlretrieve(HF + path, out)
    return out


def read_audio(b: bytes) -> np.ndarray:
    import librosa
    import soundfile as sf

    y, sr = sf.read(io.BytesIO(b), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    return librosa.resample(y, orig_sr=sr, target_sr=SR)


def fit(y: np.ndarray, n: int, rng) -> np.ndarray:
    """Loop or crop to n samples."""
    if len(y) >= n:
        s = rng.integers(0, len(y) - n + 1)
        return y[s:s + n]
    return np.resize(y, n)


def features(clips: list[np.ndarray]) -> np.ndarray:
    """What the classifier sees: the neural embedding of the recording and of
    the part the noise filter removes."""
    out = []
    for i in range(0, len(clips), 32):
        batch = [c.astype(np.float32) for c in clips[i:i + 32]]
        removed = [(c - identify.denoise(c, SR, None)[0]).astype(np.float32) for c in batch]
        out.append(np.hstack([deep.embed_waves(batch), deep.embed_waves(removed)]))
        if i % 640 == 0:
            print(f"  {i}/{len(clips)}", flush=True)
    return np.vstack(out)


def main():
    import joblib
    import pyarrow.parquet as pq
    from sklearn.neural_network import MLPClassifier

    ap = argparse.ArgumentParser()
    ap.add_argument("--songs", type=int, default=120)
    ap.add_argument("--mixes", type=int, default=2, help="mixes per background clip")
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    # Background recordings.
    noise, fold = [], []
    for f in ESC_FILES:
        for r in pq.read_table(fetch(f), columns=["category", "fold", "audio"]).to_pylist():
            noise.append((NAMES[r["category"]], read_audio(r["audio"]["bytes"])))
            fold.append(r["fold"])
    voices = [read_audio(r["audio"]["bytes"]) for r in pq.read_table(fetch(SPEECH_FILE), columns=["audio"]).to_pylist()]
    for k in range(300):  # talking (one voice) and crowd chatter (3-6 voices)
        if k % 2 == 0:
            noise.append(("Talking", fit(voices[rng.integers(len(voices))], WIN, rng)))
        else:
            mix = sum(fit(voices[rng.integers(len(voices))], WIN, rng) for _ in range(rng.integers(3, 7)))
            noise.append(("Crowd chatter", mix))
        fold.append(5 if k >= 240 else 1)  # voices: last fifth held out

    # Music beds.
    df = load_catalog()
    idx = DeepIndex(df["track_id"].to_numpy())
    ids = rng.choice(idx.deezer_id[(idx.deezer_id > 0) & (df["popularity"].to_numpy() >= 40)], args.songs, replace=False)
    music = []
    for d in ids:
        try:
            p = deezer.download_preview(deezer.preview_for(int(d)))
            music.append(identify.decode(p, SR))
            os.unlink(p)
        except Exception:
            continue
    test_songs = set(range(len(music) * 4 // 5, len(music)))
    print(f"{len(noise)} background clips, {len(music)} songs", flush=True)

    def bed(test: bool):
        pool = [i for i in range(len(music)) if (i in test_songs) == test]
        return fit(music[pool[rng.integers(len(pool))]], WIN, rng).astype(np.float64)

    clips, labels, is_test, snrs = [], [], [], []
    for (name, n), fd in zip(noise, fold):
        if np.mean(n ** 2) < 1e-9:
            continue
        test = fd == 5
        for _ in range(args.mixes):
            m = bed(test)
            snr = rng.uniform(-6, 12)
            nn = fit(n, WIN, rng).astype(np.float64)
            y = m + nn * np.sqrt(np.mean(m ** 2) / (np.mean(nn ** 2) * 10 ** (snr / 10)))
            clips.append(y.astype(np.float16))
            labels.append(name)
            is_test.append(test)
            snrs.append(snr)
    for k in range(len(noise) // 3):  # plain music
        test = k % 5 == 4
        clips.append(bed(test).astype(np.float16))
        labels.append("none")
        is_test.append(test)
        snrs.append(99.0)
    cache = DOWNLOADS / f"features_{len(clips)}.npz"
    if cache.exists():
        X = np.load(cache)["X"]
    else:
        print(f"embedding {len(clips)} clips", flush=True)
        X = features(clips)
        np.savez(cache, X=X, y=np.array(labels), is_test=np.array(is_test), snrs=np.array(snrs))
    y, is_test, snrs = np.array(labels), np.array(is_test), np.array(snrs)

    # A small neural network beat logistic regression by 10-20 points in
    # held-out tests (it can tell, e.g., rain from applause under music).
    clf = MLPClassifier((512, 256), alpha=1e-2, max_iter=400, early_stopping=True, random_state=0)
    clf.fit(X[~is_test], y[~is_test])
    p = clf.predict_proba(X[is_test])
    classes = list(clf.classes_)
    none = classes.index("none")
    yt, st = y[is_test], snrs[is_test]
    # Report a sound only when it beats "none" clearly: pick the cut-off
    # that keeps false alarms on plain held-out music at 5%.
    plain = yt == "none"
    best_noise = np.where(np.arange(len(classes)) == none, 0, p).max(axis=1)
    thresh = float(np.quantile(best_noise[plain], 0.95))
    pred = np.array([classes[j] for j in np.where(np.arange(len(classes)) == none, -1, p).argmax(axis=1)])
    for lo, hi in ((-6, 0), (0, 6), (6, 12)):
        sel = (~plain) & (st >= lo) & (st < hi)
        named = (pred[sel] == yt[sel]) & (best_noise[sel] >= thresh)
        # The page lists up to three sounds above the cut-off.
        pn = np.where(np.arange(len(classes)) == none, 0, p[sel])
        top3 = np.argsort(-pn, axis=1)[:, :3]
        in3 = np.array([any(classes[j] == t and pn[i, j] >= thresh for j in top3[i]) for i, t in enumerate(yt[sel])])
        print(f"music {lo}..{hi} dB louder than the background: named first {named.mean():.2f}, "
              f"among those listed {in3.mean():.2f} (n={sel.sum()})")
    print(f"plain music: something named {np.mean(best_noise[plain] >= thresh):.2f}")
    clf.fit(X, y)  # final model on everything
    joblib.dump({"classifier": clf, "threshold": thresh}, identify.NOISE_MODEL, compress=3)
    print("saved", identify.NOISE_MODEL)


if __name__ == "__main__":
    main()
