"""Offline quality check of the recommender against a naive baseline.

For random seed songs, compare the top-10 recommendations with the seed:
  genre_match   share of results sharing a genre with the seed
  scene_match   share in the same language/regional scene
  tempo_match   share within 8% tempo (half/double time allowed)
  energy_gap    mean |energy difference|
  mood_gap      mean |valence difference|
  artists       distinct artists in the 10 results

Baseline: plain nearest neighbours on the standardised raw descriptors,
which is what most "similar song" demos do.

    python scripts/evaluate.py --seeds 300
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from soundmatch.catalog import load_catalog  # noqa: E402
from soundmatch.recommender import Recommender, RecommendOptions  # noqa: E402

COLS = ["danceability", "energy", "loudness", "speechiness", "acousticness",
        "instrumentalness", "liveness", "valence", "tempo"]


def metrics(eng, seed_row, rows):
    df = eng.df
    s = df.iloc[seed_row]
    sg = set(s["genres"])
    t = np.log2(np.maximum(df["tempo"].to_numpy()[rows], 1) / max(s["tempo"], 1))
    folded = np.minimum(np.abs(t), np.abs(np.abs(t) - 1))
    return {
        "genre_match": np.mean([bool(sg & set(df.at[r, "genres"])) for r in rows]),
        "scene_match": np.mean(eng.scene[rows].argmax(1) == eng.scene[seed_row].argmax()),
        "tempo_match": np.mean(folded < np.log2(1.08)),
        "energy_gap": np.mean(np.abs(df["energy"].to_numpy()[rows] - s["energy"])),
        "mood_gap": np.mean(np.abs(df["valence"].to_numpy()[rows] - s["valence"])),
        "artists": len({eng.artist_keys[r] for r in rows}),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=300)
    args = ap.parse_args()
    eng = Recommender(load_catalog())
    df = eng.df
    Z = df[COLS].to_numpy(dtype=float)
    Z = (Z - Z.mean(0)) / Z.std(0)

    rng = np.random.default_rng(1)
    seeds = rng.choice(np.flatnonzero(df["popularity"].to_numpy() >= 40), args.seeds, replace=False)
    ours, strict, base = [], [], []
    for s in seeds:
        recs = eng.recommend([eng.seed_from_row(int(s))], RecommendOptions(count=10))
        ours.append(metrics(eng, s, [r["row"] for r in recs]))
        recs = eng.recommend([eng.seed_from_row(int(s))], RecommendOptions(count=10, same_language=True))
        strict.append(metrics(eng, s, [r["row"] for r in recs]))
        d = np.linalg.norm(Z - Z[s], axis=1)
        d[eng.song_keys == eng.song_keys[s]] = np.inf
        base.append(metrics(eng, s, np.argsort(d)[:10]))

    print(f"{'metric':<14}{'baseline':>10}{'SoundMatch':>12}{'+same lang':>12}")
    for k in ours[0]:
        print(f"{k:<14}{np.mean([m[k] for m in base]):>10.3f}{np.mean([m[k] for m in ours]):>12.3f}"
              f"{np.mean([m[k] for m in strict]):>12.3f}")


if __name__ == "__main__":
    main()
