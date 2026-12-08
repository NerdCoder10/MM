"""Offline quality check of the recommender against a naive baseline.

For random seed songs, compare the top-10 recommendations with the seed:
  genre_match   share of results sharing a genre with the seed
  scene_match   share in the same language/regional scene
  tempo_match   share within 8% tempo (half/double time allowed)
  energy_gap    mean |energy difference|
  mood_gap      mean |valence difference|
  artists       distinct artists in the 10 results
  sound_alike   mean neural-audio similarity of results to the seed (raw
                cosine; needs the deep index)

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
        "_rows": list(rows),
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
    idx = None
    try:
        from soundmatch import deep
        from soundmatch.index import DeepIndex
        idx = DeepIndex(df["track_id"].to_numpy())
        if idx.has.sum() < 1000:
            idx = None
    except Exception:
        idx = None
    if idx is not None:
        # Deep listening needs the seed's embedding: only seeds in the index.
        seeds = seeds[idx.has[seeds]]
        print(f"deep index: {idx.has.sum()} songs with audio; {len(seeds)} seeds evaluated")
    sound = {"base": [], "ours": [], "strict": [], "deep": []}

    def sound_alike(s, rows):
        if idx is None:
            return np.nan
        rows = [r for r in rows if idx.has[r]]
        return float(np.mean(idx.vec[rows] @ idx.vec[s])) if rows else np.nan

    ours, strict, base, deeper = [], [], [], []
    for s in seeds:
        recs = eng.recommend([eng.seed_from_row(int(s))], RecommendOptions(count=10))
        ours.append(metrics(eng, s, [r["row"] for r in recs]))
        recs = eng.recommend([eng.seed_from_row(int(s))], RecommendOptions(count=10, same_language=True))
        strict.append(metrics(eng, s, [r["row"] for r in recs]))
        d = np.linalg.norm(Z - Z[s], axis=1)
        d[eng.song_keys == eng.song_keys[s]] = np.inf
        base.append(metrics(eng, s, np.argsort(d)[:10]))
        for name, lst in (("base", base), ("ours", ours), ("strict", strict)):
            lst[-1]["sound_alike"] = sound_alike(s, lst[-1].pop("_rows", []))
        if idx is not None:
            sims = deep.similarity_array(idx.vec @ idx.vec[s]).astype(np.float32)
            sims[~idx.has] = np.nan
            recs = eng.recommend([eng.seed_from_row(int(s))], RecommendOptions(count=10, same_language=True),
                                 deep_all=sims)
            rows = [r["row"] for r in recs]
            deeper.append(metrics(eng, s, rows))
            deeper[-1].pop("_rows")
            deeper[-1]["sound_alike"] = sound_alike(s, rows)

    cols = [("baseline", base), ("SoundMatch", ours), ("+same lang", strict)]
    if deeper:
        cols.append(("+deep", deeper))
    print(f"{'metric':<14}" + "".join(f"{n:>12}" for n, _ in cols))
    for k in ours[0]:
        print(f"{k:<14}" + "".join(f"{np.nanmean([m[k] for m in lst]):>12.3f}" for _, lst in cols))


if __name__ == "__main__":
    main()
