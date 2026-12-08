import json

import numpy as np
import pandas as pd

from soundmatch.related import TWO_HOP, Related


def _catalog():
    return pd.DataFrame({"artist_list": [["A"], ["B"], ["C"], ["D"], ["E", "B"], ["F"]]})


def test_links(tmp_path):
    path = tmp_path / "rel.json"
    # A's fans like B; C lists A (so A-C is linked both ways); B's fans like D.
    path.write_text(json.dumps({
        "a": {"related": ["B", "Not In Catalog"]},
        "c": {"related": ["A"]},
        "b": {"related": ["D"]},
        "f": {},
    }))
    r = Related(_catalog(), path)
    s = r.scores(["A"])
    assert np.allclose(s, [1, 1, 1, TWO_HOP, 1, 0])  # E shares a song with B
    assert sorted(r.own_list("A").tolist()) == [r.index["b"]]

    # Hold-out: A's own list is ignored; only C's link to A remains.
    h = r.scores(["A"], holdout=True)
    assert h[2] == 1 and h[1] < 1
    assert r.scores(["F"]) is None  # no links at all


def test_recommender_lifts_fan_favourites(tmp_path, monkeypatch):
    from soundmatch.catalog import load_catalog
    from soundmatch.recommender import Recommender, RecommendOptions

    eng = Recommender(load_catalog())
    seed = eng.seed_from_row(eng.search("dancing on my own robyn")[0]["row"])
    opts = RecommendOptions(count=10, include_seed_artist=False)
    base = eng.recommend([seed], opts, fans_weight=0)
    # Pretend listeners of Robyn love the artist of the 10th result.
    target = base[-1]["main_artist"]
    path = tmp_path / "rel.json"
    path.write_text(json.dumps({"robyn": {"related": [target]}}))
    eng.related = Related(eng.df, path)
    lifted = eng.recommend([seed], opts, fans_weight=0.3)
    pos = [r["main_artist"] for r in lifted].index(target)
    assert pos < 9
    assert lifted[pos]["breakdown"]["fans"] == 100
    assert "Fans of your song's artist like this artist" in lifted[pos]["why"]
