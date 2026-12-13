import os

import numpy as np
import pytest
from fastapi.testclient import TestClient

from soundmatch import deep
from soundmatch.catalog import load_catalog
from soundmatch.recommender import Recommender, RecommendOptions

needs_deep = pytest.mark.skipif(not deep.available() or os.environ.get("SOUNDMATCH_DEEP") == "0",
                                reason="deep-listening model not installed")


@pytest.fixture(scope="module")
def eng():
    return Recommender(load_catalog())


@pytest.fixture(scope="module")
def client():
    from soundmatch.server import app

    with TestClient(app) as c:
        yield c


def _recs(eng, query, **kw):
    seed = eng.search(query)[0]
    return seed, eng.recommend([eng.seed_from_row(seed["row"])], RecommendOptions(count=10, **kw))


def test_no_holiday_songs_for_normal_seed(eng):
    _, recs = _recs(eng, "mr brightside killers")
    assert not any(eng.holiday[r["row"]] for r in recs)


def test_holiday_seed_gets_holiday_songs(eng):
    _, recs = _recs(eng, "all i want for christmas is you")
    assert sum(eng.holiday[r["row"]] for r in recs) >= 2


def test_no_children_songs_for_adult_seed(eng):
    _, recs = _recs(eng, "blinding lights weeknd")
    assert not any({"children", "kids", "comedy"} & set(r["genres"]) for r in recs)


def test_same_language_filter(eng):
    seed, recs = _recs(eng, "dynamite bts", same_language=True)
    main = int(np.argmax(eng.scene[seed["row"]]))
    assert all(eng.scene[r["row"], main] >= 0.35 for r in recs)


def test_deep_fn_reorders(eng):
    seed = eng.search("smells like teen spirit")[0]
    s = eng.seed_from_row(seed["row"])
    opts = RecommendOptions(count=5, include_seed_artist=False)
    base = eng.recommend([s], opts)
    target = base[-1]["row"]
    # A deep score that only likes the last result should lift it to the top.
    boosted = eng.recommend([s], opts,
                            deep_fn=lambda rows: [1.0 if r == target else 0.0 for r in rows])
    assert boosted[0]["row"] == target
    assert "deep" in boosted[0]["breakdown"]


def test_api_search_track_recommend(client):
    hits = client.get("/api/search", params={"q": "clair de lune"}).json()
    assert hits
    tid = hits[0]["track_id"]
    assert client.get(f"/api/track/{tid}").json()["track_id"] == tid
    assert client.get("/api/track/nope").status_code == 404
    body = client.post("/api/recommend", json={"seeds": [tid], "count": 4}).json()
    assert len(body["results"]) == 4 and body["deep"] is False


def test_api_validation(client):
    assert client.post("/api/recommend", json={"seeds": [], "count": 4}).status_code == 422
    assert client.post("/api/recommend", json={"seeds": ["x"], "count": 40}).status_code == 422
    assert client.post("/api/recommend", json={"seeds": ["not-a-track"]}).status_code == 404


@needs_deep
def test_vibe_interpretation(eng):
    from soundmatch import vibe

    seed, readable, _ = vibe.interpret("sad acoustic song with female vocals", eng)
    assert readable["valence"] < 0.3 and readable["acousticness"] > 0.6
    assert "tempo" in seed.neutral
    seed, readable, _ = vibe.interpret("high energy gym workout rap at 140 bpm", eng)
    assert "hip-hop" in readable["genres"] and readable["tempo"] == 140


@needs_deep
def test_text_embeddings_understand_music():
    t = deep.embed_text(["heavy metal with distorted guitars", "soft classical piano",
                         "aggressive metal music"])
    assert t[0] @ t[2] > t[0] @ t[1]
