"""How often does Identify find a song from the words sung alone?

This is the path for recordings from outside a song's 30 s preview, where no
fingerprint can match. For popular catalog songs it cuts a 12 s clip from the
preview, mixes in crowd chatter 6 dB under the music, transcribes it with the
speech recogniser, looks the words up with the lyric search and orders the
results by how much they sound like the recording. Fingerprints are not used
for the first numbers. "Confirmed" is the step after it: the songs the words
point to (lyric matches plus Deezer title search) are fingerprinted and
matched against the recording, as Identify does for songs it hadn't indexed
(here matching is limited to those songs, which gives the same answer).

    python scripts/evaluate_words.py --songs 60
    SOUNDMATCH_ASR_MODEL=openai/whisper-small python scripts/evaluate_words.py
    python scripts/evaluate_words.py --separate   # vocals isolated with Demucs first
"""
import argparse
import io
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_noise import SPEECH_FILE, fetch  # noqa: E402

from soundmatch import deep, deezer, identify, lyrics_heard, lyrics_search, server  # noqa: E402
from soundmatch.catalog import base_title, normalize  # noqa: E402


def right(did: int, eng, row_of, want_row: int) -> bool:
    df = eng.df
    if did == int(eng.deep_index.deezer_id[want_row]):
        return True
    hit = deezer.track(did)  # another release of the same song counts
    if not hit:
        return False
    a, b = normalize(hit["artist"]), normalize(df.at[want_row, "main_artist"])
    return (normalize(base_title(hit["title"])) == normalize(base_title(df.at[want_row, "track_name"]))
            and (a in b or b in a))


def main():
    import librosa
    import pyarrow.parquet as pq
    import soundfile as sf

    ap = argparse.ArgumentParser()
    ap.add_argument("--songs", type=int, default=60)
    ap.add_argument("--min-popularity", type=int, default=65)
    ap.add_argument("--separate", action="store_true", help="isolate the vocals with Demucs first")
    args = ap.parse_args()
    eng = server.engine()
    idx, df = eng.deep_index, eng.df
    row_of = identify._row_of(idx, df)
    rng = np.random.default_rng(3)
    ok = (df["popularity"].to_numpy() >= args.min_popularity) & idx.has & (idx.deezer_id > 0)
    seeds = rng.choice(np.flatnonzero(ok), args.songs, replace=False)
    voices = []
    for r in pq.read_table(fetch(SPEECH_FILE), columns=["audio"]).to_pylist():
        v, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        voices.append(librosa.resample(v, orig_sr=sr, target_sr=lyrics_heard.SR))

    n = heard = top1 = top3 = listed = confirmed = wrong = 0
    secs = []
    for i, s in enumerate(seeds):
        s = int(s)
        url = deezer.preview_for(int(idx.deezer_id[s]))
        if not url:
            continue
        p = deezer.download_preview(url)
        try:
            y = identify.decode(p, lyrics_heard.SR)[8 * lyrics_heard.SR: 20 * lyrics_heard.SR].astype(np.float64)
        except ValueError:
            continue
        finally:
            os.unlink(p)
        if len(y) < 10 * lyrics_heard.SR or np.mean(y ** 2) < 1e-6:
            continue
        crowd = sum(np.resize(voices[(i * 5 + k) % len(voices)], len(y)) for k in range(5))
        mix = (y + crowd * np.sqrt(np.mean(y ** 2) / np.mean(crowd ** 2)) * 0.5).astype(np.float32)
        n += 1
        t = time.time()
        words = lyrics_heard.transcribe(mix, separate=args.separate)
        secs.append(time.time() - t)
        if not words:
            continue
        heard += 1
        mix48 = librosa.resample(mix, orig_sr=lyrics_heard.SR, target_sr=deep.SR)
        ids = identify._heard_candidates(words, deep.embed_audio(mix48), idx, row_of)
        hits = [right(d, eng, row_of, s) for d in ids[:3]]
        top1 += bool(hits and hits[0])
        top3 += any(hits)
        check = identify._heard_check_ids(words, ids)
        listed += any(right(d, eng, row_of, s) for d in check)
        y_fp = librosa.resample(mix, orig_sr=lyrics_heard.SR, target_sr=identify.FP_SR)
        v = identify.match_audio(y_fp, identify._hum(y_fp, identify.FP_SR), only=set(check))
        if v and v[0]["score"] >= identify.MATCH_MIN:
            good = right(v[0]["deezer_id"], eng, row_of, s)
            confirmed += good
            wrong += not good
    print(f"{lyrics_heard.MODEL}{' + vocals separated' if args.separate else ''}: {n} songs, {np.mean(secs):.1f} s per 12 s clip")
    print(f"  usable words heard: {heard / n:.0%}")
    print(f"  right song first:   {top1 / n:.0%}")
    print(f"  right song in top 3: {top3 / n:.0%}")
    print(f"  right song among the {identify.HEARD_CHECK} checked: {listed / n:.0%}")
    print(f"  confirmed by fingerprint: {confirmed / n:.0%} (wrong: {wrong})")


if __name__ == "__main__":
    main()
