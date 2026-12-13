"""Collect training data for the audio -> catalog-feature calibration model.

For a genre-stratified sample of catalog songs, download the 30 s Deezer
preview, run the full audio analysis and store the measurements next to
the song's catalog features. Output: data/calibration_samples.csv

    python scripts/collect_calibration.py --per-genre 6 --workers 4
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from soundmatch import DATA_DIR  # noqa: E402
from soundmatch.catalog import load_catalog  # noqa: E402

OUT = DATA_DIR / "calibration_samples.csv"


def work(row: dict) -> dict | None:
    from soundmatch import deezer
    from soundmatch.analyzer import analyze_file

    hit = deezer.lookup(row["track_name"], row["main_artist"])
    if not hit:
        return None
    path = deezer.download_preview(hit["preview"])
    try:
        analysis = analyze_file(path)
    except Exception:
        return None
    finally:
        os.unlink(path)
    return {"track_id": row["track_id"], **{f"a_{k}": v for k, v in analysis.raw.items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-genre", type=int, default=6)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    cat = load_catalog()
    cat = cat[cat["popularity"] >= 35]
    exploded = cat[["track_id", "genres"]].explode("genres")
    picked = (
        exploded.groupby("genres", group_keys=False)
        .apply(lambda g: g.sample(min(len(g), args.per_genre), random_state=args.seed))
        ["track_id"].unique()
    )
    done = set()
    if OUT.exists():
        done = set(pd.read_csv(OUT)["track_id"])
    todo = cat[cat["track_id"].isin(picked) & ~cat["track_id"].isin(done)]
    print(f"{len(todo)} songs to analyse ({len(done)} already done)", flush=True)

    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(work, r) for r in todo.to_dict("records")]
        for i, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            if res:
                rows.append(res)
            if i % 25 == 0 or i == len(futures):
                print(f"{i}/{len(futures)} processed, {len(rows)} usable", flush=True)
                _save(rows)
                rows = []
    _save(rows)


def _save(rows: list[dict]) -> None:
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(OUT, mode="a", header=not OUT.exists(), index=False)


if __name__ == "__main__":
    main()
