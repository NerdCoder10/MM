"""Pre-compute deep-listening embeddings for the most popular songs, so the
first searches on a fresh server are fast. Safe to stop and resume.

    python scripts/warm_deep_cache.py --top 3000
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from soundmatch import deep  # noqa: E402
from soundmatch.catalog import load_catalog  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    df = load_catalog().sort_values("popularity", ascending=False).head(args.top)
    tracks = list(zip(df["track_id"], df["track_name"], df["main_artist"]))
    start, done = time.time(), 0
    for i in range(0, len(tracks), args.batch):
        got = deep.embed_tracks(tracks[i:i + args.batch])
        done += len(got)
        print(f"{min(i + args.batch, len(tracks))}/{len(tracks)} checked, {done} embedded, "
              f"{time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
