"""Fingerprint song previews for the Identify page.

Downloads each song's 30 s Deezer preview, most popular songs first, and
stores its fingerprints in data/fp_cache/ (one small file per song, so the
build can stop and resume at any time). At the end, or with --pack, all of
them are packed into the memory-mapped table in data/fingerprints/.

    python scripts/build_fingerprints.py --min-popularity 50   # ~18,500 songs, ~1 h
    python scripts/build_fingerprints.py --min-popularity 0    # whole catalog, ~2 h, 1.5 GB
    python scripts/build_fingerprints.py --pack                # pack what is there

Songs that are not packed still work: the server loads data/fp_cache/ too.
About 4,000 fingerprints per song, 40 kB on disk once packed.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from soundmatch import identify  # noqa: E402
from soundmatch.catalog import load_catalog  # noqa: E402
from soundmatch.index import DeepIndex  # noqa: E402


def pack():
    entries = {}
    idx = identify.FingerprintIndex()
    main = idx.main
    # Keep what is already packed, add the cache.
    if main.h.size:
        for k, did in enumerate(main.ids.tolist()):
            entries[did] = None  # placeholder: read below in one pass
        song = np.asarray(main.song)
        order = np.argsort(song, kind="stable")
        bounds = np.searchsorted(song[order], np.arange(len(main.ids) + 1))
        h, t = np.asarray(main.h), np.asarray(main.t)
        for k, did in enumerate(main.ids.tolist()):
            sel = order[bounds[k]:bounds[k + 1]]
            entries[did] = (h[sel], t[sel])
    for f in identify.CACHE_DIR.glob("*.npz"):
        did = int(f.stem)
        if did not in entries:
            d = np.load(f)
            entries[did] = (d["h"], d["t"])
    identify.FingerprintIndex.write_main(identify.DB_PATH, entries)
    for f in identify.CACHE_DIR.glob("*.npz"):
        f.unlink()
    print(f"packed {len(entries)} songs into {identify.DB_PATH}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-popularity", type=int, default=50)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--pack", action="store_true", help="only pack the cache into the main table")
    args = ap.parse_args()
    if args.pack:
        return pack()
    df = load_catalog()
    idx = DeepIndex(df["track_id"].to_numpy())
    pop = df["popularity"].to_numpy()
    rows = np.flatnonzero((idx.deezer_id > 0) & (pop >= args.min_popularity))
    rows = rows[np.argsort(-pop[rows], kind="stable")]
    ids = list(dict.fromkeys(int(d) for d in idx.deezer_id[rows]))
    fp = identify.index()
    todo = [d for d in ids if not fp.has(d)]
    print(f"{len(ids)} songs, {len(ids) - len(todo)} already done, {len(todo)} to go", flush=True)
    if args.limit:
        todo = todo[:args.limit]
    t0 = time.time()
    for i in range(0, len(todo), 400):
        identify.fingerprint_many(todo[i:i + 400], workers=args.workers)
        done = min(i + 400, len(todo))
        rate = done / (time.time() - t0)
        print(f"{done}/{len(todo)}  {rate:.1f} songs/s  ~{(len(todo) - done) / rate / 60:.0f} min left", flush=True)
    pack()


if __name__ == "__main__":
    main()
