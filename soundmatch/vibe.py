"""Vibe search: find songs from a description such as
"sad acoustic song with female vocals" or "90s grunge with angry vocals".

1. Understand the words. The CLAP text encoder (deep.py) compares the
   description with reference phrases: genre names ("grunge music") and the
   two ends of each descriptor ("calm, soft music" vs "energetic, loud
   music"). Keyword rules cover what the model reads poorly (sad vs. happy,
   vocal vs. instrumental, tempo numbers).
2. Shortlist with the normal recommender, using a seed built from step 1.
   Aspects the description doesn't mention are left neutral.
3. Re-rank by how well each candidate's real audio matches the words
   (CLAP audio-text similarity).
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np

from . import deep
from .recommender import Recommender, Seed

# (low phrase, high phrase) for descriptors the text model reads well.
POLES = {
    "energy": ("calm, soft, quiet, gentle, relaxing music",
               "energetic, loud, intense, powerful, aggressive music"),
    "acousticness": ("electronic music made with synthesizers and drum machines",
                     "acoustic music played on real acoustic instruments"),
    "danceability": ("free-flowing music without a beat",
                     "danceable music with a steady groove"),
}
POLE_THRESHOLD = 0.12  # smaller differences mean "not mentioned"

# Keyword rules: word -> {descriptor: value}.
KEYWORDS = {
    r"\b(sad|depress\w*|melanchol\w*|heartbr\w*|cry\w*|lonely|gloomy|dark|grief)\b": {"valence": 0.15},
    r"\b(happy|cheerful|joy\w*|uplifting|feel[- ]good|sunny|fun|bright|positive)\b": {"valence": 0.8},
    r"\b(angry|rage|aggressive|furious)\b": {"valence": 0.25, "energy": 0.9},
    r"\b(romantic|love song|sensual)\b": {"valence": 0.5},
    r"\b(instrumental|no vocals|without vocals|no singing)\b": {"instrumentalness": 0.85},
    r"\b(vocals?|singer|singing|sung|voice)\b": {"instrumentalness": 0.0},
    r"\b(rap|rapping|hip[- ]hop|spoken|bars)\b": {"speechiness": 0.3},
    r"\b(acoustic|unplugged|guitar and voice)\b": {"acousticness": 0.8},
    r"\b(electronic|synth\w*|edm|electro)\b": {"acousticness": 0.03},
    r"\b(live|concert)\b": {"liveness": 0.7},
    r"\b(chill|relax\w*|calm|mellow|sleep\w*|study\w*|lo-?fi|peaceful)\b": {"energy": 0.3},
    r"\b(workout|gym|hype|party|banger|intense)\b": {"energy": 0.85, "danceability": 0.7},
    r"\b(dance|danceable|groovy|club)\b": {"danceability": 0.8},
}
# Everyday words for genres -> catalog genre names.
GENRE_ALIASES = {
    r"\b(rap|rapper|hip[- ]?hop|trap|drill)\b": ["hip-hop"],
    r"\b(r ?& ?b|rnb|r and b)\b": ["r-n-b"],
    r"\b(bollywood|hindi|punjabi|desi)\b": ["indian", "pop-film"],
    r"\b(kpop|korean)\b": ["k-pop"],
    r"\b(jpop|japanese)\b": ["j-pop"],
    r"\b(latin|spanish|latino)\b": ["latin", "latino"],
    r"\b(brazilian|portuguese)\b": ["brazil", "mpb"],
    r"\b(dnb|drum ?(and|n|&) ?bass)\b": ["drum-and-bass"],
    r"\b(country|cowboy|nashville)\b": ["country"],
    r"\b(orchestra\w*|symphon\w*)\b": ["classical"],
    r"\b(lo-?fi)\b": ["chill", "study"],
    r"\b(christian|worship)\b": ["gospel"],
    r"\b(synth ?wave|retro ?wave|outrun|darksynth)\b": ["synth-pop", "electronic"],
    r"\b(vaporwave|chillwave)\b": ["chill", "synth-pop"],
    r"\b(shoegaze|dream ?pop|bedroom pop)\b": ["indie-pop", "indie"],
    r"\b(rave|festival)\b": ["edm", "dance"],
    r"\b(afrobeats|afro ?pop|amapiano)\b": ["afrobeat"],
    r"\b(boom ?bap|gangsta rap|conscious rap)\b": ["hip-hop"],
    r"\b(musical|broadway)\b": ["show-tunes"],
    r"\b(bossa ?nova)\b": ["mpb", "brazil"],
    r"\b(motown|neo[- ]?soul)\b": ["soul"],
    r"\b(nu[- ]?metal|thrash)\b": ["metal", "heavy-metal"],
    r"\b(post[- ]?grunge)\b": ["grunge", "alt-rock"],
    r"\b(pop[- ]?punk)\b": ["punk", "pop"],
    r"\b(lullab\w*)\b": ["sleep"],
}
# Hints that suggest a style without requiring it (80s music isn't all synth).
SOFT_GENRE_HINTS = {
    r"\b(80s|eighties)\b": ["synth-pop", "rock", "new-age"],
    r"\b(70s|seventies)\b": ["disco", "rock", "soul"],
    r"\b(60s|sixties)\b": ["rock-n-roll", "soul", "folk"],
    r"\b(90s|nineties)\b": ["grunge", "alt-rock", "r-n-b", "hip-hop"],
    r"\b(dreamy|ethereal|atmospheric)\b": ["ambient", "indie-pop", "chill"],
    r"\b(nostalgic|retro|vintage)\b": ["synth-pop", "soul", "rock-n-roll"],
    r"\b(movie|film|cinematic|epic)\b": ["classical", "ambient"],
}
TEMPO_WORDS = {
    r"\b(slow|ballad|downtempo)\b": 75.0,
    r"\b(fast|upbeat|uptempo|high[- ]tempo|running)\b": 150.0,
}


@lru_cache(maxsize=1)
def _pole_vectors():
    return {k: deep.embed_text(list(v)) for k, v in POLES.items()}


@lru_cache(maxsize=2)
def _genre_vectors(genres: tuple[str, ...]):
    return deep.embed_text([f"{g.replace('-', ' ')} music" for g in genres])


def warm(eng: Recommender) -> None:
    """Embed the reference phrases now, so the first vibe search is instant."""
    _pole_vectors()
    _genre_vectors(tuple(eng.genres))


def interpret(text: str, eng: Recommender) -> tuple[Seed, dict, np.ndarray]:
    """Turn a description into (seed, readable interpretation, text embedding)."""
    q = deep.embed_text([text])[0]
    low = text.lower()
    med = eng.df[["danceability", "energy", "loudness", "speechiness", "acousticness",
                  "instrumentalness", "liveness", "valence", "tempo", "duration_ms"]].median()
    f = {k: float(v) for k, v in med.items()}
    f.update({"key": -1, "mode": 1, "time_signature": 4, "popularity": None})
    mentioned: set[str] = set()

    for k, (lo, hi) in _pole_vectors().items():
        d = float(q @ hi - q @ lo)
        if abs(d) >= POLE_THRESHOLD:
            f[k] = float(np.clip(0.5 + d * 0.9, 0.03, 0.97))
            mentioned.add(k)
    for pattern, values in KEYWORDS.items():
        if re.search(pattern, low):
            f.update(values)
            mentioned.update(values)
    if "energy" in mentioned:
        f["loudness"] = -14 + 10 * f["energy"]
        mentioned.add("loudness")

    neutral = {"harmony", "meter", "reach"}
    bpm = re.search(r"(\d{2,3})\s*bpm", low)
    if bpm:
        f["tempo"] = float(bpm.group(1))
    else:
        for pattern, tempo in TEMPO_WORDS.items():
            if re.search(pattern, low):
                f["tempo"] = tempo
                break
        else:
            neutral.add("tempo")

    # Genres: how close the description is to "<genre> music".
    sims = _genre_vectors(tuple(eng.genres)) @ q
    top = np.argsort(-sims)[:3]
    named = [i for i, g in enumerate(eng.genres)
             if re.search(rf"\b{g.replace('-', '[- ]?')}\b", low)]
    for pattern, gs in GENRE_ALIASES.items():
        if re.search(pattern, low):
            named += [eng.genres.index(g) for g in gs if g in eng.genres]
    named = sorted(set(named))
    soft = sorted({eng.genres.index(g) for pattern, gs in SOFT_GENRE_HINTS.items()
                   if re.search(pattern, low) for g in gs if g in eng.genres})
    picks = named or soft or [int(i) for i in top if sims[i] >= sims[top[0]] - 0.03]
    aff = eng.G[picks].max(axis=0)
    if not named:
        aff = 0.4 + 0.6 * aff  # inferred genres count for less than named ones
    f["genres"] = [eng.genres[i] for i in picks]
    f["genres_named"] = bool(named)

    # A description in English most likely wants international (mostly
    # English-language) songs, unless it names a regional style.
    regional = [g for g in f["genres"] if g in _regional_genres()]
    if not regional:
        scene_seed = np.zeros(eng.scene.shape[1], dtype=np.float32)
        scene_seed[0] = 1.0
    else:
        rows = np.flatnonzero(eng.M[:, [eng.genres.index(g) for g in regional]].sum(axis=1) > 0)
        scene_seed = eng.scene[rows].mean(axis=0)

    seed = Seed(features=f, genres_affinity=aff, scene=scene_seed, neutral=frozenset(neutral),
                sound_mask=_mask(eng, mentioned))
    readable = {
        "genres": f["genres"],
        "tempo": None if "tempo" in neutral else round(f["tempo"]),
        **{k: round(f[k], 2) for k in sorted(mentioned) if k in
           ("energy", "valence", "danceability", "acousticness", "instrumentalness", "speechiness", "liveness")},
    }
    return seed, readable, q


def _regional_genres() -> set[str]:
    from .scene import SCENES

    return {g for gs in SCENES.values() for g in gs}


def _mask(eng: Recommender, mentioned: set[str]) -> np.ndarray:
    """Only compare the sound descriptors the description talks about."""
    m = np.array([1.0 if k in mentioned else 0.0 for k in eng.sound_names], dtype=np.float32)
    if m.sum() == 0:
        m[:] = 0.15  # nothing specific: sound barely matters, genre and audio decide
    return m


def text_match_fn(eng: Recommender, q: np.ndarray):
    """deep_fn for Recommender.recommend: audio-text similarity, scaled
    within the shortlist (raw CLAP audio-text scores sit in a narrow band)."""

    def fn(rows: list[int]) -> list[float]:
        info = [(eng.df.at[r, "track_id"], eng.df.at[r, "track_name"], eng.df.at[r, "main_artist"])
                for r in rows]
        emb = deep.embed_tracks(info)
        raw = np.array([float(emb[t[0]] @ q) if t[0] in emb else np.nan for t in info])
        ok = np.isfinite(raw)
        if ok.sum() < 2:
            return list(raw)
        lo, hi = np.nanpercentile(raw, 5), np.nanpercentile(raw, 95)
        return list(np.clip((raw - lo) / (hi - lo + 1e-9), 0, 1))

    return fn


def text_scores_all(idx, q: np.ndarray) -> np.ndarray:
    """Audio-text match for every song in the deep index, 0..1 (nan = no
    audio). Raw CLAP audio-text scores sit in a narrow band, so they are
    scaled against the catalog: the median song maps to 0, the top 0.3%
    to 1."""
    raw = idx.vec @ q
    out = np.full(len(raw), np.nan, dtype=np.float32)
    if idx.has.sum() < 50:
        return out
    vals = raw[idx.has]
    lo, hi = np.percentile(vals, 50), np.percentile(vals, 99.7)
    out[idx.has] = np.clip((vals - lo) / (hi - lo + 1e-9), 0, 1)
    return out
