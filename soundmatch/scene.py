"""Language / regional scene of each song.

Listeners rarely want a song in a language they don't follow, even if it
sounds alike. The catalog has no language field, so the scene is inferred:

1. Artist profile: the share of an artist's songs tagged with regional
   genres (k-pop, indian, sertanejo, turkish, ...).
2. Text model: a character n-gram classifier trained on titles, albums and
   artist names of songs whose scene is known. It recognises romanised
   Hindi/Punjabi, Portuguese, Turkish, etc. as well as non-Latin scripts.
3. Both are averaged per artist, so one artist's songs share one scene.

Result: an (n_songs, n_scenes) matrix of probabilities.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import DATA_DIR

SCENES = {
    "south-asian": {"indian", "pop-film"},
    "japanese": {"j-pop", "j-rock", "j-idol", "j-dance", "anime"},
    "korean": {"k-pop"},
    "chinese": {"cantopop", "mandopop"},
    "malay": {"malay"},
    "turkish": {"turkish"},
    "iranian": {"iranian"},
    "portuguese": {"brazil", "mpb", "sertanejo", "pagode", "forro", "samba"},
    "spanish": {"spanish", "latin", "latino", "reggaeton", "salsa", "tango"},
    "french": {"french"},
    "german": {"german"},
    "swedish": {"swedish"},
}
SCENE_NAMES = ["international"] + list(SCENES)
CACHE = DATA_DIR / "scenes.npy"
TEXT_MODEL = DATA_DIR / "scene_text.joblib"  # for songs outside the catalog

# Words that are very common in romanised Hindi / Punjabi / Urdu song titles
# and rare in English ones. Many Indian songs in the catalog are only tagged
# "pop", so these words help label them for the text model.
SOUTH_ASIAN_WORDS = {
    "ishq", "dil", "tere", "mere", "tera", "mera", "teri", "meri", "tujhe",
    "mujhe", "pyaar", "pyar", "jaan", "yaar", "yaara", "kya", "hai", "hain",
    "nahi", "kuch", "sanam", "saiyaan", "mahi", "rabba", "zindagi", "duniya",
    "dunya", "sajna", "sajan", "aaj", "raat", "tum", "hum", "kaise", "kyun",
    "aaja", "jaana", "khuda", "mohabbat", "aankhein", "ankhiyan", "naina",
    "chann", "kudi", "munda", "jatt", "gabru", "sohniye", "tainu", "mainu",
    "kinna", "lagdi", "pehla", "dard", "judaa", "mann", "tujhse", "humko",
    "tumhe", "saath", "rang", "barsaat", "dilbar", "sapna", "sapne", "pind",
    "jind", "jhanjar", "ishqa", "mitran", "yaariyan", "nachle", "bulleya",
    "tujh", "raabta", "ghar", "jaaneman", "deewana", "deewani", "mohabbatein",
    "bhai", "desi", "mahadev", "bholenath", "bhole", "jai", "ram", "bapu", "chhora",
    "chhori", "haryanvi", "gaana", "mitra", "sohna", "kithe",
}
# Name parts common among South Asian artists (checked in the artist field).
SOUTH_ASIAN_NAMES = {
    "singh", "sandhu", "dhillon", "gill", "sidhu", "kaur", "kumar", "sharma",
    "arijit", "ghoshal", "pritam", "badshah", "raftaar", "diljit", "dosanjh",
    "grewal", "aujla", "randhawa", "dhaliwal", "kapoor", "chauhan", "mangeshkar",
    "rafi", "rahman", "kakkar", "nautiyal", "aslam", "raval", "bagchi", "tandon",
    "mithoon", "harrdy", "sukhbir", "jassi", "brar", "bhullar", "moosewala",
    "khehra", "virk", "sekhon", "chahal", "bains", "pannu", "atwal", "mehra",
    "reshammiya", "nigam", "sonu", "shreya", "kishore", "lata", "asha", "bhosle",
    "sukhwinder", "anirudh", "ravichander", "ilaiyaraaja", "devi", "sriram",
    "carryminati", "emiway", "bantai", "krsna", "ikka", "seedhe", "maut", "dhanush",
    "yuvan", "shankar", "raja", "vijay", "thaman", "sanjith", "hegde", "mangli",
    "chinmayi", "shaan", "kumaar", "tanishk", "javed", "vishal", "shekhar", "neeti",
    "mohan", "papon", "salim", "sulaiman", "rahat", "fateh", "nusrat", "jubin",
    "aulakh", "multani", "bohemia", "shubh", "gurinder", "babbu",
    "arjan", "ammy", "garry", "nawab", "talwiinder", "hanumankind",
    "darshan", "armaan", "amaal", "sachet", "parampara", "palak", "muchhal",
}
# Whole artist names whose parts are too common elsewhere to use alone.
SOUTH_ASIAN_ARTISTS = {"mc stan", "mc square", "anupam roy", "kr$na", "divine", "dino james", "naezy", "dee mc"}


def _genre_scene(genres: list[str]) -> np.ndarray:
    v = np.zeros(len(SCENE_NAMES), dtype=np.float32)
    for i, name in enumerate(SCENE_NAMES[1:], 1):
        if SCENES[name] & set(genres):
            v[i] = 1
    if v.sum() == 0:
        v[0] = 1
    return v / v.sum()


def compute_scenes(df: pd.DataFrame) -> np.ndarray:
    if CACHE.exists() and TEXT_MODEL.exists():
        cached = np.load(CACHE)
        if cached.shape[0] == len(df):
            return cached
    return _fit(df)  # also saves the text model


_text_model = None


def text_scene(df: pd.DataFrame, text: str) -> np.ndarray:
    """Scene probabilities from a title and artist name alone ("Vou Por Aí |
    Marcelo D2" is Portuguese), for songs outside the catalog. The model is
    the catalog's own text model, trained once and saved."""
    global _text_model
    if _text_model is None:
        import joblib

        if not TEXT_MODEL.exists():
            _fit(df)
        _text_model = joblib.load(TEXT_MODEL)
    vec, clf = _text_model["vectorizer"], _text_model["classifier"]
    out = np.zeros(len(SCENE_NAMES), dtype=np.float32)
    out[clf.classes_] = clf.predict_proba(vec.transform([text.lower()]))[0]
    words = set(re.findall(r"[a-z]+", text.lower()))
    if words & SOUTH_ASIAN_NAMES or words & SOUTH_ASIAN_WORDS:
        out *= 0.3
        out[SCENE_NAMES.index("south-asian")] += 0.7
    return out


def _fit(df: pd.DataFrame) -> np.ndarray:
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    n, s = len(df), len(SCENE_NAMES)
    by_genre = np.vstack([_genre_scene(g) for g in df["genres"]])

    # Artist profile: mean genre-scene over all of an artist's songs.
    artists = df["artist_list"]
    flat = pd.DataFrame({
        "row": np.repeat(np.arange(n), artists.map(len)),
        "artist": [a for lst in artists for a in lst],
    })
    prof = pd.DataFrame(by_genre[flat["row"]], columns=SCENE_NAMES)
    prof["artist"] = flat["artist"].to_numpy()
    artist_prof = prof.groupby("artist")[SCENE_NAMES].mean()
    counts = flat.groupby("artist").size()

    def per_row(table: pd.DataFrame) -> np.ndarray:
        m = table.reindex(flat["artist"]).to_numpy()
        out = np.zeros((n, s), dtype=np.float32)
        np.add.at(out, flat["row"].to_numpy(), m)
        return out / artists.map(len).to_numpy()[:, None]

    artist_scene = per_row(artist_prof)

    # Text model, trained on songs whose scene is clear from their artist.
    text = (df["track_name"] + " | " + df["album_name"].fillna("") + " | " + df["artists"]).str.lower()
    label = artist_scene.argmax(axis=1)
    confident = artist_scene.max(axis=1) >= 0.8
    # "international" is the default label, so it also holds regional songs
    # that simply lack a regional tag; require popular-ish artists for it.
    many = artists.map(lambda lst: counts.get(lst[0], 0)).to_numpy() >= 3
    sa = SCENE_NAMES.index("south-asian")
    title_words = df["track_name"].str.lower().str.findall(r"[a-z]+")
    artist_words = df["artists"].str.lower().str.findall(r"[a-z]+")
    full_names = df["artist_list"].map(lambda lst: any(a.lower() in SOUTH_ASIAN_ARTISTS for a in lst))
    lexicon_hit = (
        title_words.map(lambda ws: len(SOUTH_ASIAN_WORDS & set(ws)) > 0)
        | artist_words.map(lambda ws: len(SOUTH_ASIAN_NAMES & set(ws)) > 0)
        | full_names
    ).to_numpy()
    label = np.where(lexicon_hit & (label == 0), sa, label)
    train = (confident | lexicon_hit) & ((label != 0) | many)

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3,
                          max_features=200_000, sublinear_tf=True)
    T = vec.fit_transform(text)
    text_prob = np.zeros((n, s), dtype=np.float32)
    for round_ in range(2):
        clf = LogisticRegression(max_iter=300, C=4.0)
        clf.fit(T[train], label[train])
        text_prob[:] = 0
        text_prob[:, clf.classes_] = clf.predict_proba(T)
        if round_ == 0:
            # Self-training: drop "international" examples the model
            # confidently thinks are regional (likely untagged regional songs).
            doubtful = (label == 0) & (text_prob[:, 0] < 0.4)
            train = train & ~doubtful

    # Average text predictions per artist too, then blend.
    prof_t = pd.DataFrame(text_prob[flat["row"]], columns=SCENE_NAMES)
    prof_t["artist"] = flat["artist"].to_numpy()
    artist_text = per_row(prof_t.groupby("artist")[SCENE_NAMES].mean())

    regional_tagged = artist_scene[:, 0] < 0.7
    scene = np.where(
        regional_tagged[:, None],
        0.7 * artist_scene + 0.3 * artist_text,
        0.35 * artist_scene + 0.45 * artist_text + 0.2 * text_prob,
    ).astype(np.float32)
    # A South Asian artist name is strong evidence on its own.
    named = (artist_words.map(lambda ws: len(SOUTH_ASIAN_NAMES & set(ws)) > 0) | full_names).to_numpy()
    scene[named] *= 0.3
    scene[named, sa] += 0.7
    scene /= scene.sum(axis=1, keepdims=True)
    np.save(CACHE, scene)
    joblib.dump({"vectorizer": vec, "classifier": clf}, TEXT_MODEL, compress=3)
    return scene
