import numpy as np
import pytest

from soundmatch import identify

SR = identify.FP_SR


def song(seed: int, seconds: float = 30.0) -> np.ndarray:
    """A synthetic 'song': a chord progression with a melody and drums."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(SR * seconds)) / SR
    y = np.zeros_like(t)
    beat = 60 / rng.uniform(80, 140)
    notes = 220 * 2 ** (rng.integers(0, 24, size=int(seconds / beat) + 1) / 12)
    for i, f in enumerate(notes):
        s, e = int(i * beat * SR), int((i + 1) * beat * SR)
        seg = t[s:e] - t[s]
        env = np.exp(-seg * 3)
        y[s:e] += env * (np.sin(2 * np.pi * f * seg) + 0.5 * np.sin(2 * np.pi * 1.5 * f * seg)
                         + 0.3 * np.sin(2 * np.pi * 2 * f * seg))
        y[s:s + 300] += rng.standard_normal(min(300, e - s)) * np.hanning(min(300, e - s)) * 0.8
    return (y / np.abs(y).max() * 0.5).astype(np.float32)


@pytest.fixture()
def fresh_index(tmp_path, monkeypatch):
    idx = identify.FingerprintIndex(tmp_path / "fp", tmp_path / "cache")
    monkeypatch.setattr(identify, "_index", idx)
    return idx


def test_fingerprints_find_the_right_song_in_noise(fresh_index):
    songs = {1000 + k: song(k) for k in range(12)}
    for did, y in songs.items():
        h, t = identify.hashes(y)
        fresh_index.add(did, h, t, persist=False)
    rng = np.random.default_rng(0)
    for did in (1003, 1007):
        clip = songs[did][SR * 9: SR * 17].astype(np.float64)
        noise = rng.standard_normal(clip.size)
        noisy = clip + noise * np.sqrt(np.mean(clip ** 2) / (np.mean(noise ** 2) * 10 ** 0.5))  # 5 dB
        res = identify.match_audio(noisy.astype(np.float32), None)
        assert res[0]["deezer_id"] == did
        assert res[0]["score"] >= identify.MATCH_MIN
        assert abs(res[0]["offset_s"] - 9.0) < 0.2  # where in the song the clip is


def test_unknown_song_scores_low(fresh_index):
    for k in range(8):
        h, t = identify.hashes(song(k))
        fresh_index.add(2000 + k, h, t, persist=False)
    res = identify.match_audio(song(99)[: SR * 8], None)
    assert not res or res[0]["score"] < identify.MATCH_MIN


def test_quick_check_stops_only_when_sure(fresh_index):
    for k in range(8):
        h, t = identify.hashes(song(k))
        fresh_index.add(3000 + k, h, t, persist=False)
    hit = identify.quick_match(song(5)[SR * 10: SR * 14])  # 4 s, like the page's first check
    assert hit["sure"] and hit["deezer_id"] == 3005
    miss = identify.quick_match(song(99)[: SR * 4])  # a song that isn't indexed
    assert not miss["sure"]


def test_index_persists_and_packs(tmp_path):
    a = identify.FingerprintIndex(tmp_path / "fp", tmp_path / "cache")
    h, t = identify.hashes(song(3))
    a.add(42, h, t)
    b = identify.FingerprintIndex(tmp_path / "fp", tmp_path / "cache")  # reloads the cache
    assert b.has(42)
    identify.FingerprintIndex.write_main(tmp_path / "fp", {42: (h, t)})
    c = identify.FingerprintIndex(tmp_path / "fp", tmp_path / "none")
    assert c.has(42) and c.match(*identify.hashes(song(3)[SR * 5: SR * 13]))[0]["deezer_id"] == 42


def test_hum_is_detected_and_denoising_removes_steady_noise():
    rng = np.random.default_rng(1)
    t = np.arange(SR * 8) / SR
    music = song(5, 8)
    hum = 0.2 * (np.sin(2 * np.pi * 60 * t) + 0.5 * np.sin(2 * np.pi * 120 * t))
    hiss = 0.05 * rng.standard_normal(t.size)
    y = (music + hum + hiss).astype(np.float32)
    assert identify._hum(y, SR) == 60
    assert identify._hum(music, SR) is None
    cleaned, snr = identify.denoise(y, SR, 60)
    err_before = np.mean((y - music) ** 2)
    err_after = np.mean((cleaned - music) ** 2)
    assert err_after < 0.5 * err_before
    assert snr < identify.denoise(music, SR, None)[1]  # noisier input, lower estimate


def test_confidence_scale():
    assert identify.confidence(5, 4) == 0
    assert identify.confidence(25, 4) > 0.9
    assert identify.confidence(12, 4) > identify.confidence(9, 4)


def test_lyric_video_titles_are_split_into_artist_and_title():
    from soundmatch.lyrics_search import split_title

    assert split_title("Queen – Bohemian Rhapsody (Official Video Remastered)") == ("Queen", "Bohemian Rhapsody")
    assert split_title("Luis Fonsi ‒ Despacito (Lyrics / Lyric Video) ft. Daddy Yankee") == ("Luis Fonsi", "Despacito")
    assert split_title("Adele - Hello (Lyrics) \"hello from the other side\"")[1].startswith("Hello")
    assert split_title("Atif Aslam - Dil Diyan Gallan (Lyrics) | Tiger Zinda Hai") == ("Atif Aslam", "Dil Diyan Gallan")
    assert split_title("Relaxing piano music for studying") is None


def test_shared_deezer_id_shows_the_plain_version():
    import pandas as pd

    class Idx:
        deezer_id = np.array([7, 7, 7, 9, 0])

    df = pd.DataFrame({"track_name": ["Song - Club Mix", "Song", "Song (with Guest)", "Other", "None"],
                       "popularity": [55, 70, 80, 10, 0]})
    identify._row_cache.clear()
    rows = identify._row_of(Idx(), df)
    identify._row_cache.clear()
    assert rows == {7: 1, 9: 3}


def test_heard_words_drop_stock_phrases_and_loops():
    from soundmatch.lyrics_heard import clean

    assert clean("Thank you for watching.") == ""
    assert clean("Sous-titres réalisés par la communauté d'Amara.org") == ""
    assert clean("Untertitel im Auftrag des ZDF für funk, 2017") == ""
    assert clean("Gracias por ver el video.") == ""
    assert clean("I don't know, I don't know, I don't know, I don't know") == ""  # too few distinct words
    assert clean("jealousy, turning saints into the sea, jealousy, jealousy, jealousy") == \
        "jealousy turning saints into the sea jealousy"
    assert clean("Picture, picture, smile for the picture") == "picture smile for the picture"


def test_pack_cache_merges_into_the_main_table(tmp_path):
    main, cache = tmp_path / "fp", tmp_path / "cache"
    songs = {500 + k: identify.hashes(song(k)) for k in range(6)}
    identify.FingerprintIndex.write_main(main, {d: songs[d] for d in (500, 501, 502)})
    live = identify.FingerprintIndex(main, cache)
    for d in (503, 504, 505):
        live.add(d, *songs[d])  # written to the cache
    assert identify.pack_cache(main, cache, chunk=5_000) == 3  # small chunks: many merge steps
    assert not list(cache.glob("*.npz"))
    packed = identify.FingerprintIndex(main, cache)
    assert len(packed) == 6 and not packed._extra
    assert np.all(np.diff(packed.main.h.astype(np.int64)) >= 0)  # still sorted
    ref = identify.FingerprintIndex.write_main(tmp_path / "ref", songs) or identify.FingerprintIndex(tmp_path / "ref", cache)
    assert packed.main.h.size == ref.main.h.size
    for d in songs:  # every song is found at the right place
        clip = song(d - 500)[SR * 6: SR * 12]
        best = packed.match(*identify.hashes(clip))[0]
        assert best["deezer_id"] == d and abs(best["offset_s"] - 6.0) < 0.2


def test_index_reloads_after_repack(tmp_path, monkeypatch):
    main, cache = tmp_path / "fp", tmp_path / "cache"
    identify.FingerprintIndex.write_main(main, {1: identify.hashes(song(1))})
    monkeypatch.setattr(identify, "DB_PATH", main)
    monkeypatch.setattr(identify, "CACHE_DIR", cache)
    monkeypatch.setattr(identify, "_index", None)
    monkeypatch.setattr(identify, "_index_stamp", {"checked": 0.0, "mtime": None, "for": None})
    first = identify.index()
    assert first.has(1) and identify.index() is first
    first.add(2, *identify.hashes(song(2)))
    identify.pack_cache()
    identify._index_stamp["checked"] -= 120  # a minute has passed
    second = identify.index()
    assert second is not first and second.has(2) and not second._extra


def test_silent_recording_is_reported(tmp_path):
    import soundfile as sf

    p = tmp_path / "silence.wav"
    sf.write(p, np.zeros(SR * 6, np.float32), SR)
    with pytest.raises(ValueError, match="silent"):
        identify.identify_recording(str(p), eng=None, use_neural=False)


def test_twin_releases_do_not_lower_confidence():
    assert identify.runner_up([239, 239, 5]) == 5  # same recording twice: the real runner-up is 5
    assert identify.runner_up([40, 6]) == 6  # a chance match counts
    assert identify.runner_up([12, 9, 4]) == 9  # weak matches: no twin assumed
    assert identify.confidence(239, identify.runner_up([239, 239, 5])) > 0.9


def test_popular_artists_crawl_and_offline_cache(tmp_path, monkeypatch):
    import json
    from soundmatch import charts, deezer, related

    monkeypatch.setattr(charts, "ARTISTS", tmp_path / "artists.json")
    monkeypatch.setattr(related, "PATH", tmp_path / "related.json")
    (tmp_path / "related.json").write_text(json.dumps({"a": {"id": 1, "name": "A", "fans": 10}}))
    graph = {1: [{"id": 2, "name": "B", "nb_fan": 500}], 2: [{"id": 3, "name": "C", "nb_fan": 50}]}

    def fake(url):
        if "/related" in url:
            return {"data": graph.get(int(url.split("/artist/")[1].split("/")[0]), [])}
        if "/top" in url:
            aid = int(url.split("/artist/")[1].split("/")[0])
            return {"data": [{"id": aid * 100 + k} for k in range(2)]}
        return {"data": []}

    monkeypatch.setattr(deezer, "_get_json", fake)
    arts = charts.popular_artists()
    assert set(arts) == {1, 2, 3} and arts[2]["fans"] == 500
    # most fans first, artists beyond n left out
    assert charts.artist_top_ids(n_artists=2, per_artist=2, workers=1) == [200, 201, 300, 301]

    def offline(url):
        raise OSError("offline")

    monkeypatch.setattr(deezer, "_get_json", offline)
    assert set(charts.popular_artists(refresh=True)) == {1, 2, 3}  # the cached list is kept


def test_words_heard_lead_to_a_fingerprint_match(fresh_index, tmp_path, monkeypatch):
    """A song that isn't indexed but whose words were heard is fingerprinted
    on the spot and matched, instead of staying a guess."""
    import types

    import soundfile as sf

    from soundmatch import deep, lyrics_heard

    for k in range(6):
        h, t = identify.hashes(song(k))
        fresh_index.add(5000 + k, h, t, persist=False)
    target = song(42)

    def fake_fingerprint(did):
        if did == 4242:
            h, t = identify.hashes(target)
            fresh_index.add(did, h, t, persist=False)
        return True

    monkeypatch.setattr(identify, "fingerprint_preview", fake_fingerprint)
    monkeypatch.setattr(deep, "available", lambda: False)
    monkeypatch.setattr(lyrics_heard, "available", lambda: True)
    monkeypatch.setattr(identify, "_words_heard", lambda source: "words that were sung here")
    monkeypatch.setattr(identify, "_heard_candidates", lambda *a: [])
    monkeypatch.setattr(identify, "_heard_check_ids", lambda heard, ids: [5003, 4242])
    monkeypatch.setattr(identify, "_song", lambda eng, did, row_of: {"deezer_id": did, "title": f"S{did}",
                                                                      "artists": f"A{did}"})
    p = tmp_path / "clip.wav"
    sf.write(p, target[SR * 9: SR * 17], SR)
    res = identify.identify_recording(str(p), types.SimpleNamespace(deep_index=None, df=None), use_neural=True)
    top = res["candidates"][0]
    assert top["deezer_id"] == 4242 and top["kind"] == "fingerprint" and res["found"]
    assert "words heard" in top["why"]
