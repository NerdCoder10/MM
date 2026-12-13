"""Does "Refine with my 👍 / 👎" learn what the user likes?

Simulated listeners: for each seed song, the listener likes a result if its
artist is one that fans of the seed's artist play (Deezer's related list,
which the ranking never sees), and dislikes every other result. After rating
round 1 they press Refine; round 2 is scored the same way.

Columns:
  round 1          the first results
  next 10          round 2 without any ratings (just the next-best songs):
                   the baseline Refine has to beat
  refined          round 2 after rating round 1

    python scripts/evaluate_refine.py --seeds 200
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import metrics  # noqa: E402

from soundmatch import server  # noqa: E402
from soundmatch import recommender  # noqa: E402
from soundmatch.recommender import RecommendOptions  # noqa: E402


def run(eng, idx, seed_row, liked=(), disliked=(), exclude=()):
    """The /api/recommend logic (deep listening on), with hold-out fans."""
    w = recommender.LIKED_WEIGHT
    seeds = [eng.seed_from_row(seed_row)] + [eng.seed_from_row(r, weight=w) for r in liked]
    neg = [eng.seed_from_row(r) for r in disliked]
    ids = set(eng.df["track_id"].to_numpy()[list(exclude) + list(liked) + list(disliked)])
    opts = RecommendOptions(count=10, same_language=True, fans_holdout=True, exclude_ids=ids)
    target = server._taste_vector([(seed_row, 1.0)] + [(r, w) for r in liked], list(disliked))
    deep_all = server._deep_all(target) if target is not None else None
    return [r["row"] for r in eng.recommend(seeds, opts, disliked=neg, deep_all=deep_all)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=200)
    args = ap.parse_args()
    eng = server.engine()
    idx = eng.deep_index
    df = eng.df
    ok = (df["popularity"].to_numpy() >= 40) & idx.has
    ok &= np.array([len(eng.related.own_list(a)) >= 5 for a in df["main_artist"]])
    seeds = np.random.default_rng(21).choice(np.flatnonzero(ok), args.seeds, replace=False)

    cols = {"round 1": [], "next 10": [], "refined": []}
    n_liked = []
    for s in seeds:
        s = int(s)
        own = set(eng.related.own_list(df.at[s, "main_artist"]).tolist())
        r1 = run(eng, idx, s)
        likes = [r for r in r1 if own & set(eng.related.artist_ids(df.at[r, "artist_list"]))]
        dislikes = [r for r in r1 if r not in likes]
        n_liked.append(len(likes))
        cols["round 1"].append(metrics(eng, s, r1, idx))
        cols["next 10"].append(metrics(eng, s, run(eng, idx, s, exclude=r1), idx))
        cols["refined"].append(metrics(eng, s, run(eng, idx, s, likes, dislikes, exclude=r1), idx))

    print(f"{len(seeds)} simulated listeners; liked {np.mean(n_liked):.1f} of 10 in round 1 on average")
    keys = ["fans_hit", "genre_match", "scene_match", "tempo_match", "sound_alike"]
    print(f"{'metric':<14}" + "".join(f"{n:>12}" for n in cols))
    for k in keys:
        print(f"{k:<14}" + "".join(f"{np.nanmean([m[k] for m in v]):>12.3f}" for v in cols.values()))


if __name__ == "__main__":
    main()
