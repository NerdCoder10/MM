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
    monkeypatch.setattr(server, "_analyse", lambda key, path, want_deep: calls.append((key, path)))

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
