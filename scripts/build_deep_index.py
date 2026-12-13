"""Pre-compute deep-listening embeddings and cover art for the whole catalog,
most popular songs first. Safe to stop and resume at any time.

    python scripts/build_deep_index.py                 # all songs
    python scripts/build_deep_index.py --limit 20000   # the 20,000 most popular
    python scripts/build_deep_index.py --consolidate   # merge shards into data/deep_index.npz

Speed is bounded by Deezer's API limit (~9 lookups/s): roughly 2.5 hours
for the full catalog on a 4-core machine. A running server picks up new
shards within a minute.
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("SOUNDMATCH_TORCH_THREADS", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from soundmatch import deep, index  # noqa: E402
from soundmatch.catalog import load_catalog  # noqa: E402


def fetch(row):
    track_id, title, artist = row
    try:
        hit, clip = deep.fetch_clip(title, artist)
    except Exception:
        return track_id, None, None, True  # network error: retry on a later run
    return track_id, hit, clip, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only the N most popular songs")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--consolidate", action="store_true")
    args = ap.parse_args()

    if args.consolidate:
        print(index.consolidate())
        return

    cat = load_catalog().sort_values("popularity", ascending=False)
    if args.limit:
        cat = cat.head(args.limit)
    done = index.done_track_ids()
    todo = [r for r in zip(cat["track_id"], cat["track_name"], cat["main_artist"]) if r[0] not in done]
    print(f"{len(todo)} songs to process ({len(done)} already done)", flush=True)
    deep.warm()

    start, processed, with_audio = time.time(), 0, 0
    with ThreadPoolExecutor(args.workers) as pool:
        # Pipeline: the next batch downloads while this one is embedded.
        pending = [pool.submit(fetch, r) for r in todo[0:args.batch]]
        for b in range(0, len(todo), args.batch):
            batch = [f.result() for f in pending]
            pending = [pool.submit(fetch, r) for r in todo[b + args.batch:b + 2 * args.batch]]
            clips = [x for x in batch if x[2] is not None]
            emb = deep.embed_waves([x[2] for x in clips]) if clips else []
            by_id = {x[0]: e for x, e in zip(clips, emb)}
            rows = [x for x in batch if not x[3]]  # skip network errors
            index.write_shard(
                f"shard_{int(time.time() * 1000)}",
                [x[0] for x in rows],
                [by_id.get(x[0], [0.0] * deep.DIM) for x in rows],
                [x[0] in by_id for x in rows],
                [(x[1] or {}).get("id") or -1 for x in rows],
                [(x[1] or {}).get("md5_image") or "" for x in rows],
            )
            processed += len(rows)
            with_audio += len(by_id)
            rate = processed / (time.time() - start)
            left = (len(todo) - b - len(batch)) / max(rate, 1e-9)
            print(f"{b + len(batch)}/{len(todo)}  audio {with_audio}/{processed}  "
                  f"{rate:.1f} songs/s  ~{left / 60:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
