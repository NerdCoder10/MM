"""Builds and loads the song catalog.

The catalog is the open "Spotify Tracks Dataset" (BSD licence, ~114k rows,
114 genres) hosted on Hugging Face. Every row holds the audio descriptors
of one song: danceability, energy, key, loudness, mode, speechiness,
acousticness, instrumentalness, liveness, valence, tempo, time signature.

Building the catalog:
  * merges rows that are the same track listed under several genres,
  * merges identical releases of one song (single / album / compilation),
    keeping the most popular release and the union of their genres,
  * adds normalised search keys.
"""
from __future__ import annotations

import re
import unicodedata
import urllib.request

import numpy as np
import pandas as pd

from . import DATA_DIR

DATASET_URL = (
    "https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset"
    "/resolve/main/dataset.csv"
)
RAW_PATH = DATA_DIR / "tracks_raw.csv"
CATALOG_PATH = DATA_DIR / "catalog.pkl"

FEATURES = [
    "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo", "key", "mode",
    "time_signature", "duration_ms", "popularity",
]

_VERSION_RE = re.compile(
    r"\s*[\(\[\-–].*?(remaster|version|edit|mix|live|mono|stereo|deluxe|"
    r"radio|acoustic|feat\.?|ft\.?|with |from |original|bonus|single).*$",
    re.IGNORECASE,
)


def normalize(text: str) -> str:
    """Lower-case, strip accents and punctuation: used for matching names."""
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^a-z0-9 ]+", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def base_title(title: str) -> str:
    """Title without version suffixes: 'Song - 2011 Remaster' -> 'song'."""
    return normalize(_VERSION_RE.sub("", str(title))) or normalize(title)


def download_raw(force: bool = False) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_PATH.exists() and not force:
        return
    print(f"Downloading dataset from {DATASET_URL} ...")
    urllib.request.urlretrieve(DATASET_URL, RAW_PATH)


def build_catalog() -> pd.DataFrame:
    download_raw()
    raw = pd.read_csv(RAW_PATH, index_col=0)
    raw = raw.dropna(subset=["track_name", "artists"])

    genres = raw.groupby("track_id")["track_genre"].agg(lambda g: sorted(set(g)))
    df = raw.drop_duplicates("track_id").set_index("track_id")
    df["genres"] = genres
    df = df.drop(columns=["track_genre"])

    df["artist_list"] = df["artists"].str.split(";")
    df["main_artist"] = df["artist_list"].str[0]
    df["artists"] = df["artist_list"].str.join(", ")
    df["title_key"] = df["track_name"].map(base_title)
    df["artist_key"] = df["main_artist"].map(normalize)

    # Merge identical releases of one song (same title + artist on a single,
    # an album and a compilation). Different versions such as "Acoustic" or
    # "Live" stay separate because they sound different; the recommender
    # still never returns another version of the seed song.
    df = df.sort_values("popularity", ascending=False)
    df["name_key"] = df["track_name"].map(normalize)
    song_key = df["artist_key"] + "|" + df["name_key"]
    merged_genres = df.groupby(song_key)["genres"].agg(
        lambda gs: sorted({g for lst in gs for g in lst})
    )
    df = df[~song_key.duplicated()].copy()
    df["genres"] = (df["artist_key"] + "|" + df["name_key"]).map(merged_genres)

    df["search_key"] = (df["title_key"] + " " + df["artists"].map(normalize))
    df = df.reset_index().rename(columns={"index": "track_id"})
    df["explicit"] = df["explicit"].astype(bool)
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=FEATURES).reset_index(drop=True)
    return df


def load_catalog(rebuild: bool = False) -> pd.DataFrame:
    if CATALOG_PATH.exists() and not rebuild:
        return pd.read_pickle(CATALOG_PATH)
    df = build_catalog()
    df.to_pickle(CATALOG_PATH)
    return df


def genre_list(df: pd.DataFrame) -> list[str]:
    return sorted({g for gs in df["genres"] for g in gs})


def multi_hot(df: pd.DataFrame, genres: list[str]) -> np.ndarray:
    idx = {g: i for i, g in enumerate(genres)}
    m = np.zeros((len(df), len(genres)), dtype=np.float32)
    for row, gs in enumerate(df["genres"]):
        for g in gs:
            m[row, idx[g]] = 1.0
    return m
