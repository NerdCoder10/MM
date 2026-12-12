"""How good are recommendations for songs outside the catalog?

Takes catalog songs, analyses their 30 s previews as if they were unknown
(the way a new release or an upload is handled), and compares the results
with the right answer: the song's real genres, language, tempo and artist
links, and the results for the same song used as a catalog seed.

Variants of the analysed seed:
  descriptors   artist unknown; genre guessed from the closest songs on the
                audio descriptors (the fallback)
  +neural       genre from the songs the neural model hears as closest
  +fans         artist known but not in the catalog: Deezer's related
                artists give genre, language and listener links (fans_hit is
                circular here: that list is also the yardstick)
  catalog seed  the song's own catalog entry (reference)

    python scripts/evaluate_outside.py --seeds 60
"""
import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import metrics  # noqa: E402

from soundmatch import deep, deezer, related, server  # noqa: E402
from soundmatch.catalog import normalize  # noqa: E402
from soundmatch.recommender import RecommendOptions  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=60)
    args = ap.parse_args()
    eng = server.engine()
    idx = eng.deep_index
    df = eng.df
    lists = json.loads(related.PATH.read_text())

    ok = (df["popularity"].to_numpy() >= 40) & idx.has & (idx.deezer_id > 0)
    ok &= np.array([len(eng.related.own_list(a)) >= 5 for a in df["main_artist"]])
    seeds = np.random.default_rng(11).choice(np.flatnonzero(ok), args.seeds, replace=False)

    names = ["descriptors", "+neural", "+fans", "catalog seed"]
    results = {n: [] for n in names}
    for k, s in enumerate(seeds, 1):
        s = int(s)
        title, artist = df.at[s, "track_name"], df.at[s, "main_artist"]
        key = f"deezer:{int(idx.deezer_id[s])}"
        ext = server._analyse(key, None, True)
        if ext is None:
            url = deezer.preview_for(int(idx.deezer_id[s]))
            if not url:
                continue
            path = deezer.download_preview(url)
            try:
                ext = server._analyse(key, path, True, label={"title": title, "artists": artist})
            except Exception as exc:
                print("skip", title, exc)
                continue
            finally:
                os.unlink(path)
        if ext["target"] is None:
            continue
        # A truly new song's artist has no songs in the index: hide them.
        hidden = np.flatnonzero((eng.artist_keys == eng.artist_keys[s]) & idx.has)
        idx.has[hidden] = False
        ext = server._with_bpm(key, ext, int(idx.deezer_id[s]))
        feats, _ = server._features(ext)
        # Identify the song (so its other versions are not recommended) without
        # revealing the artist to the genre / language / fans lookups.
        feats = {**feats, "track_name": title, "title_key": normalize(title), "artist_key": normalize(artist)}
        deep_all = deep.similarity_array(idx.vec @ ext["target"]).astype(np.float32)
        deep_all[~idx.has] = np.nan
        own = (lists.get(normalize(artist)) or {}).get("related", [])
        seeds_by_variant = {
            "descriptors": eng.seed_from_features(feats, text=title),
            "+neural": eng.seed_from_features(feats, deep_vec=ext["target"], text=title),
            "+fans": eng.seed_from_features(feats, deep_vec=ext["target"], related=own,
                                            text=f"{title} | {artist}"),
            "catalog seed": eng.seed_from_row(s),
        }
        opts = RecommendOptions(count=10, same_language=True, exclude_ids={df.at[s, "track_id"]})
        rows = {}
        for name, seed in seeds_by_variant.items():
            o = RecommendOptions(**{**opts.__dict__, "fans_holdout": name == "catalog seed"})
            rows[name] = [r["row"] for r in eng.recommend([seed], o, deep_all=deep_all)]
        idx.has[hidden] = True
        ref = {eng.artist_keys[r] for r in rows["catalog seed"]}
        for name in names:
            m = metrics(eng, s, rows[name], idx)
            m["same_as_catalog"] = len({eng.artist_keys[r] for r in rows[name]} & ref) / 10
            results[name].append(m)
        if k % 10 == 0:
            print(f"{k}/{len(seeds)}", flush=True)

    keys = ["fans_hit", "genre_match", "scene_match", "tempo_match", "mood_gap", "sound_alike", "same_as_catalog"]
    print(f"{len(results[names[0]])} songs analysed from their previews")
    print(f"{'metric':<16}" + "".join(f"{n:>14}" for n in names))
    for key in keys:
        print(f"{key:<16}" + "".join(f"{np.nanmean([m[key] for m in results[n]]):>14.3f}" for n in names))


if __name__ == "__main__":
    main()
