"""Fetch "fans also like" data: Deezer's related artists for catalog artists.

Deezer builds these lists from what its listeners play together, which is
the strongest signal of whether someone who likes one artist will like
another. Resumable: run it again to continue.

    python scripts/build_related.py                 # top 10,000 artists by popularity
    python scripts/build_related.py --top 17500     # every artist
    python scripts/build_related.py --verify        # check doubtful name matches

Writes data/related_artists.json:
    {normalised artist name: {"id", "name", "fans", "related": [names]}}
An empty entry ({}) means the artist was not found on Deezer.

Artists are matched by name, so a common name ("Black", "Miles") can pick a
different artist. --verify checks the doubtful ones (whose genres differ
from their related artists'): if none of the Deezer artist's top tracks is
one of the catalog artist's songs, the entry is marked "mismatch" and not
used.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("SOUNDMATCH_DEEZER_RPS", "3")  # leave quota for the server

from soundmatch import deezer  # noqa: E402
from soundmatch.catalog import base_title, load_catalog, normalize  # noqa: E402
from soundmatch.related import PATH, doubtful_artists  # noqa: E402


def save(data: dict) -> None:
    tmp = PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    tmp.replace(PATH)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=10_000)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    df = load_catalog()
    if args.verify:
        verify(df)
        return
    order = df.groupby("main_artist")["popularity"].sum().sort_values(ascending=False)
    data = json.loads(PATH.read_text()) if PATH.exists() else {}
    todo = [a for a in order.index[: args.top] if normalize(a) not in data]
    print(f"{len(todo)} artists to fetch ({len(data)} already done)", flush=True)

    start = time.time()
    with ThreadPoolExecutor(4) as pool:
        for i, (name, result) in enumerate(zip(todo, pool.map(deezer.artist_related, todo)), 1):
            if result is not None:  # None = network trouble: retry next run
                data[normalize(name)] = result
            if i % 200 == 0 or i == len(todo):
                save(data)
                rate = i / (time.time() - start)
                print(f"{i}/{len(todo)}  {rate:.1f}/s  ~{(len(todo) - i) / rate / 60:.0f} min left", flush=True)
    save(data)


def verify(df) -> None:
    from soundmatch.recommender import Recommender

    data = json.loads(PATH.read_text())
    eng = Recommender(df)
    todo = [a for a in doubtful_artists(eng) if "verified" not in data.get(a, {}) and data.get(a, {}).get("id")]
    print(f"{len(todo)} doubtful matches to verify", flush=True)
    titles = df.groupby(df["main_artist"].map(normalize))["track_name"].agg(lambda t: {base_title(x) for x in t})
    top = {}
    with ThreadPoolExecutor(4) as pool:
        for a, t in zip(todo, pool.map(lambda a: deezer.artist_top_titles(data[a]["id"]), todo)):
            top[a] = t
    bad = 0
    for a, t in top.items():
        if t is None:
            continue  # network trouble: try again next run
        ok = bool({base_title(x) for x in t} & titles.get(a, set()))
        data[a]["verified"] = ok
        if not ok:
            data[a]["mismatch"] = True
            bad += 1
    save(data)
    print(f"{bad} of {len(top)} were a different artist with the same name")


if __name__ == "__main__":
    main()
