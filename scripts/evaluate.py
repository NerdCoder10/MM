"""Offline quality check of the recommender against a naive baseline.

For random seed songs, compare the top-10 recommendations with the seed:
  genre_match   share of results sharing a style genre with the seed (origin
                tags such as "swedish" only count if the seed has no other)
  scene_match   share in the same language/regional scene
  tempo_match   share within 8% tempo (half/double time allowed)
  energy_gap    mean |energy difference|
  mood_gap      mean |valence difference|
  artists       distinct artists in the 10 results
  sound_alike   mean neural-audio similarity of results to the seed (raw
                cosine; needs the deep index)
  fans_hit      share of results by an artist that Deezer lists as related
                to the seed's artist, from what listeners play together: the
                closest offline proxy for "will someone who likes the seed
                like this". The ranking never sees that list (hold-out: it
                only uses links from other artists).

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
from soundmatch.recommender import ORIGIN_GENRES, Recommender, RecommendOptions  # noqa: E402

COLS = ["danceability", "energy", "loudness", "speechiness", "acousticness",
        "instrumentalness", "liveness", "valence", "tempo"]


def metrics(eng, seed_row, rows, idx=None):
    df = eng.df
    s = df.iloc[seed_row]
    # Style genres: tags like "swedish" or "british" say where an artist is
    # from, not what they sound like, so they only count if there is nothing else.
    sg = set(s["genres"]) - ORIGIN_GENRES or set(s["genres"])
    rows = list(rows)
    t = np.log2(np.maximum(df["tempo"].to_numpy()[rows], 1) / max(s["tempo"], 1))
    folded = np.minimum(np.abs(t), np.abs(np.abs(t) - 1))
    own = set(eng.related.own_list(s["main_artist"]).tolist())
    hits = [bool(own & set(eng.related.artist_ids(df.at[r, "artist_list"]))) for r in rows]
    with_audio = [r for r in rows if idx is not None and idx.has[r]]
    return {
        "genre_match": np.mean([bool(sg & set(df.at[r, "genres"])) for r in rows]),
        "scene_match": np.mean(eng.scene[rows].argmax(1) == eng.scene[seed_row].argmax()),
        "tempo_match": np.mean(folded < np.log2(1.08)),
        "energy_gap": np.mean(np.abs(df["energy"].to_numpy()[rows] - s["energy"])),
        "mood_gap": np.mean(np.abs(df["valence"].to_numpy()[rows] - s["valence"])),
        "artists": len({eng.artist_keys[r] for r in rows}),
        "sound_alike": float(np.mean(idx.vec[with_audio] @ idx.vec[seed_row])) if with_audio else np.nan,
        "fans_hit": np.mean(hits) if own else np.nan,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=300)
    args = ap.parse_args()
    eng = Recommender(load_catalog())
    df = eng.df
    Z = df[COLS].to_numpy(dtype=float)
    Z = (Z - Z.mean(0)) / Z.std(0)

    candidates = df["popularity"].to_numpy() >= 40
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
        candidates &= idx.has  # deep listening needs the seed's embedding
    if eng.related.available:
        # fans_hit needs a related list (5+ catalog artists) for the seed's artist.
        own = np.array([len(eng.related.own_list(a)) >= 5 for a in df["main_artist"]])
        candidates &= own
    rng = np.random.default_rng(1)
    pick = np.flatnonzero(candidates)
    seeds = rng.choice(pick, min(args.seeds, len(pick)), replace=False)
    print(f"{len(seeds)} seeds; deep index: {'none' if idx is None else int(idx.has.sum())} songs; "
          f"related lists: {int(eng.related.has_list.sum())} artists")

    def system(fans_weight=0.0, deep_on=False, same_language=False, strict=False):
        def run(s):
            deep_all = None
            if deep_on:
                deep_all = deep.similarity_array(idx.vec @ idx.vec[s]).astype(np.float32)
                deep_all[~idx.has] = np.nan
            recs = eng.recommend([eng.seed_from_row(int(s))],
                                 RecommendOptions(count=10, same_language=same_language, fans_holdout=True, strict=strict),
                                 deep_all=deep_all, fans_weight=fans_weight)
            return [r["row"] for r in recs]
        return run

    def baseline(s):
        d = np.linalg.norm(Z - Z[s], axis=1)
        d[eng.song_keys == eng.song_keys[s]] = np.inf
        return np.argsort(d)[:10]

    cols = [("baseline", baseline), ("SoundMatch", system()), ("+same lang", system(same_language=True))]
    if idx is not None:
        cols.append(("+deep", system(deep_on=True, same_language=True)))
    if eng.related.available:
        cols.append(("+fans", system(fans_weight=None, deep_on=idx is not None, same_language=True)))
    cols.append(("+strict", system(fans_weight=None, deep_on=idx is not None, same_language=True, strict=True)))
    results = {name: [metrics(eng, s, fn(s), idx) for s in seeds] for name, fn in cols}

    print(f"{'metric':<14}" + "".join(f"{n:>12}" for n, _ in cols))
    for k in next(iter(results.values()))[0]:
        print(f"{k:<14}" + "".join(f"{np.nanmean([m[k] for m in results[n]]):>12.3f}" for n, _ in cols))


if __name__ == "__main__":
    main()
