import numpy as np
import pytest

from soundmatch import analyzer, deezer, server


def test_fast_nn_median_matches_librosa():
    import librosa

    rng = np.random.default_rng(0)
    # A spectrogram with repetition (so neighbours matter) plus noise.
    base = rng.random((200, 40)).astype(np.float32)
    S = np.tile(base, (1, 8)) + 0.3 * rng.random((200, 320)).astype(np.float32)
    rows = np.zeros(200, dtype=bool)
    rows[20:120] = True
    ref = librosa.decompose.nn_filter(S, aggregate=np.median, metric="cosine", width=10)[rows]
    fast = analyzer._nn_median(S, 10, rows)
    assert np.allclose(ref, fast, atol=1e-6)


def test_short_audio_is_analysed():
    t = np.arange(analyzer.SR * 4) / analyzer.SR
    a = analyzer.analyze_signal((0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32))
    assert a.raw["vocal_presence"] == 0.0


def _hit(i, title, artist):
    return {"id": i, "title": title, "artist": artist, "cover": None, "preview": "x", "md5_image": None,
            "link": None}


def test_outside_search_skips_catalog_songs(monkeypatch):
    monkeypatch.setattr(deezer, "search_tracks", lambda q, limit: [
        _hit(1, "Blinding Lights", "The Weeknd"),           # in the catalog
        _hit(2, "Blinding Lights", "Some Cover Band"),      # not in the catalog
    ])
    out = server.search_outside("blinding lights")
    assert [o["deezer_id"] for o in out] == [2]


def test_analyse_by_deezer_id(monkeypatch):
    """A song picked from the outside search is looked up by its Deezer id,
    checked in the analysis cache, and only then downloaded."""
    monkeypatch.setattr(deezer, "track", lambda i: _hit(i, "New Song", "Nobody Known"))
    calls = []
    monkeypatch.setattr(server, "_analyse", lambda key, path, want_deep, label=None: calls.append((key, path)))

    class Downloaded(Exception):
        pass

    def fake_download(url):
        raise Downloaded

    monkeypatch.setattr(deezer, "download_preview", fake_download)
    with pytest.raises(Downloaded):
        server.analyze_by_name(server.PreviewRequest(deezer_id=42))
    assert calls == [("deezer:42", None)]


def test_by_name_needs_title_or_id():
    with pytest.raises(server.HTTPException):
        server.analyze_by_name(server.PreviewRequest())


def test_outside_song_is_a_normal_seed(monkeypatch, tmp_path):
    """An analysed song can be blended with catalog songs and looked up by id."""
    monkeypatch.setattr(server, "ANALYSIS_CACHE", tmp_path)
    rng = np.random.default_rng(1)
    t = np.arange(analyzer.SR * 12) / analyzer.SR
    beat = (np.sin(2 * np.pi * 2 * t) > 0.95).astype(np.float32)  # 120 BPM clicks
    y = (0.2 * np.sin(2 * np.pi * 330 * t) + 0.5 * beat + 0.02 * rng.normal(size=t.size)).astype(np.float32)
    a = analyzer.analyze_signal(y)
    import json

    server._cache_file("upload:abc").write_text(json.dumps(
        {"raw": a.raw, "report": a.report, "target": None, "label": {"title": "My demo", "artists": ""}}))

    info = server.track("up:abc")
    assert info["title"] == "My demo" and info["artists"] == "Uploaded audio" and info["external"]
    catalog_id = server.engine().search("blinding lights")[0]["track_id"]
    out = server.recommend(server.RecommendRequest(seeds=["up:abc", catalog_id], count=5))
    assert [s["track_id"] for s in out["seeds"]] == ["up:abc", catalog_id]
    assert len(out["results"]) == 5

    with pytest.raises(server.HTTPException):
        server.track("up:missing")


def test_upload_artist_from_form_wins(monkeypatch, tmp_path):
    """The artist typed in the form is used (and replaces an earlier one)."""
    import io
    import json

    monkeypatch.setattr(server, "ANALYSIS_CACHE", tmp_path)
    seen = []
    monkeypatch.setattr(deezer, "artist_related", lambda name: seen.append(name) or {"related": []})
    t = np.arange(analyzer.SR * 12) / analyzer.SR
    y = (0.2 * np.sin(2 * np.pi * 330 * t)).astype(np.float32)
    a = analyzer.analyze_signal(y)
    monkeypatch.setattr(server, "analyze_file", lambda path, max_seconds: a)
    from fastapi.testclient import TestClient

    client = TestClient(server.app)
    for artist in ("Robyn", "Adele"):
        r = client.post("/api/analyze/upload", files={"file": ("demo.wav", io.BytesIO(b"x" * 100))},
                        data={"count": "5", "artist": artist})
        assert r.status_code == 200, r.text
        assert r.json()["seed"]["artists"] == artist
    assert seen == ["Robyn", "Adele"]
    stored = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert stored["label"]["artists"] == "Adele"
