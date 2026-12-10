import numpy as np
import pytest

from soundmatch.analyzer import SR, analyze_signal, estimate_key
from soundmatch.catalog import base_title, load_catalog, normalize
from soundmatch.recommender import Recommender, RecommendOptions, camelot


def test_normalize_and_base_title():
    assert normalize("Beyoncé – Halo!") == "beyonce halo"
    assert base_title("Bohemian Rhapsody - Remastered 2011") == "bohemian rhapsody"


def test_camelot_wheel():
    assert camelot(0, 1) == (8, 1)   # C major = 8B
    assert camelot(9, 0) == (8, 0)   # A minor = 8A
    assert camelot(7, 1) == (9, 1)   # G major = 9B


def test_key_estimation_c_major_chord():
    chroma = np.zeros(12)
    chroma[[0, 4, 7]] = 1.0  # C E G
    chroma += 0.05
    key, mode, _ = estimate_key(chroma)
    assert (key, mode) == (0, 1)


def test_analyzer_finds_tempo_of_click_track():
    # 120 BPM clicks over an A4 tone, 12 seconds.
    t = np.arange(int(SR * 12)) / SR
    y = 0.2 * np.sin(2 * np.pi * 440 * t)
    for beat in np.arange(0, 12, 0.5):
        i = int(beat * SR)
        y[i:i + 400] += np.hanning(400) * 0.9
    a = analyze_signal(y.astype(np.float32))
    assert abs(a.raw["tempo"] - 120) < 4 or abs(a.raw["tempo"] - 60) < 2 or abs(a.raw["tempo"] - 240) < 8
    assert a.report["pitch"]["key"].startswith("A")


@pytest.fixture(scope="module")
def eng():
    return Recommender(load_catalog())


def test_search_finds_song(eng):
    hits = eng.search("smells like teen spirit")
    assert hits and hits[0]["main_artist"] == "Nirvana"


@pytest.mark.parametrize("count", [3, 15])
def test_recommend_count_and_rules(eng, count):
    seed = eng.search("smells like teen spirit")[0]
    recs = eng.recommend([eng.seed_from_row(seed["row"])], RecommendOptions(count=count))
    assert len(recs) == count
    titles = [base_title(r["title"]) for r in recs]
    assert "smells like teen spirit" not in titles
    artists = [r["main_artist"] for r in recs]
    assert len(artists) == len(set(artists))  # one song per artist by default
    assert all(0 <= r["match"] <= 100 for r in recs)


def test_genre_coherence(eng):
    seed = eng.search("clair de lune debussy")[0]
    recs = eng.recommend([eng.seed_from_row(seed["row"])], RecommendOptions(count=10))
    assert sum("classical" in r["genres"] or "piano" in r["genres"] for r in recs) >= 8
    assert not any("clair de lune" in normalize(r["title"]) and r["main_artist"] == "Claude Debussy" for r in recs)


def test_only_other_artists(eng):
    seed = eng.search("lose yourself eminem")[0]
    recs = eng.recommend([eng.seed_from_row(seed["row"])],
                         RecommendOptions(count=10, include_seed_artist=False))
    assert all(r["main_artist"] != "Eminem" for r in recs)


def test_strict_fit_keeps_tempo_genre_and_language(eng):
    df = eng.df
    rng = np.random.default_rng(5)
    for row in rng.choice(np.flatnonzero(df["popularity"].to_numpy() >= 50), 5, replace=False):
        seed = eng.seed_from_row(int(row))
        tempo_ok, genre_ok, scene_ok = eng._fit_checks(seed)
        recs = eng.recommend([seed], RecommendOptions(count=10))
        rows = [r["row"] for r in recs]
        assert len(rows) == 10
        assert tempo_ok[rows].all() and genre_ok[rows].all() and scene_ok[rows].all()


def test_strict_fit_relaxes_when_too_few_songs_fit(eng):
    seed = eng.seed_from_row(0)
    blocked = np.ones(len(eng.df), dtype=bool)
    blocked[:5] = False  # only five songs left: nothing can meet the artist minimum
    assert eng._strict_fit([seed], blocked, 10).all()
