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


def test_mismatch_entries_are_ignored(tmp_path):
    path = tmp_path / "rel.json"
    path.write_text(json.dumps({"a": {"related": ["B"], "mismatch": True}, "c": {"related": ["D"]}}))
    r = Related(_catalog(), path)
    assert r.scores(["A"]) is None  # A's list was a different artist with the same name
    assert r.scores(["C"]) is not None


def test_outside_artist_links(tmp_path):
    """An artist outside the catalog brings their own Deezer list."""
    path = tmp_path / "rel.json"
    path.write_text(json.dumps({"b": {"related": ["D"]}}))
    r = Related(_catalog(), path)
    s = r.scores(["Someone New"], extra=["B"])
    assert np.allclose(s, [0, 1, 0, TWO_HOP, 1, 0])


def test_languages_follow_listener_links(tmp_path):
    from types import SimpleNamespace

    from soundmatch.related import propagate_scenes

    df = pd.DataFrame({"artist_list": [["X"]] + [[f"J{i}"] for i in range(6)]})
    path = tmp_path / "rel.json"
    path.write_text(json.dumps({"x": {"related": [f"J{i}" for i in range(6)]}}))
    scene = np.zeros((7, 3), dtype=np.float32)
    scene[0, 0] = 1  # X: tagged international
    scene[1:, 2] = 1  # J*: a regional scene
    eng = SimpleNamespace(related=Related(df, path), scene=scene, df=df)
    out = propagate_scenes(eng)
    assert out[0].argmax() == 2
    assert np.allclose(out[1:], scene[1:])
