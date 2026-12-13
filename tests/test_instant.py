import time

import numpy as np
import pytest

from soundmatch import index as index_mod
from soundmatch.catalog import load_catalog
from soundmatch.recommender import Recommender, RecommendOptions


@pytest.fixture(scope="module")
def eng():
    return Recommender(load_catalog())


@pytest.fixture
def tmp_index(tmp_path, monkeypatch):
    monkeypatch.setattr(index_mod, "SHARD_DIR", tmp_path / "shards")
    monkeypatch.setattr(index_mod, "CONSOLIDATED", tmp_path / "deep_index.npz")
    monkeypatch.setattr(index_mod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(index_mod.deep, "CACHE_DIR", tmp_path / "cache")
    return tmp_path


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def test_index_roundtrip_and_consolidate(tmp_index):
    rng = np.random.default_rng(0)
    ids = np.array(["a", "b", "c", "d"])
    emb = _unit(rng.normal(size=(3, 512))).astype(np.float32)
    index_mod.write_shard("s1", ids[:3], emb, [True, True, False], [1, 2, -1], ["m1", "m2", ""])
    idx = index_mod.DeepIndex(ids)
    assert idx.has.tolist() == [True, True, False, False]
    assert idx.known.tolist() == [True, True, True, False]
    assert idx.deezer_id[1] == 2 and idx.md5[0] == "m1"
    assert index_mod.done_track_ids() == {"a", "b", "c"}

    info = index_mod.consolidate()
    assert info == {"songs": 3, "with_audio": 2}
    assert not list((tmp_index / "shards").glob("*.npz"))
    idx2 = index_mod.DeepIndex(ids)
    # 8-bit storage keeps embeddings almost exact.
    assert float(idx2.vec[0] @ emb[0]) > 0.999
    assert idx2.has.tolist() == idx.has.tolist()


def test_deep_all_lifts_sound_alikes(eng):
    seed = eng.seed_from_row(eng.search("smells like teen spirit")[0]["row"])
    opts = RecommendOptions(count=5, include_seed_artist=False)
    base = eng.recommend([seed], opts)
    target = base[-1]["row"]
    deep_all = np.full(len(eng.df), np.nan, dtype=np.float32)
    deep_all[[r["row"] for r in base]] = 0.0
    deep_all[target] = 1.0
    boosted = eng.recommend([seed], opts, deep_all=deep_all)
    assert boosted[0]["row"] == target
    assert boosted[0]["breakdown"]["deep"] == 100
    assert "Sounds alike (neural listening)" in boosted[0]["why"]


def test_whole_catalog_scoring_is_fast(eng):
    seed = eng.seed_from_row(eng.search("blinding lights")[0]["row"])
    deep_all = np.random.default_rng(1).random(len(eng.df)).astype(np.float32)
    eng.recommend([seed], RecommendOptions(count=10), deep_all=deep_all)  # warm
    t = time.perf_counter()
    for _ in range(5):
        eng.recommend([seed], RecommendOptions(count=15, same_language=True), deep_all=deep_all)
    assert (time.perf_counter() - t) / 5 < 1.0


def test_min_genre_filter(eng):
    seed = eng.seed_from_row(eng.search("lose yourself eminem")[0]["row"])
    recs = eng.recommend([seed], RecommendOptions(count=10, min_genre=0.9))
    assert all("hip-hop" in r["genres"] or r["breakdown"]["genre"] >= 90 for r in recs)
