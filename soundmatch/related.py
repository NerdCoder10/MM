"""Listener links between artists ("fans also like").

Built from Deezer's related artists (scripts/build_related.py), which come
from what listeners actually play together. Audio similarity says a song
*sounds* like yours; this says people who like your artist tend to like
this one too, which predicts taste much better on its own.

The graph is made symmetric (if A lists B, B is linked to A as well), so an
artist without a list of their own still gets links from those who list them.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import DATA_DIR
from .catalog import normalize

PATH = DATA_DIR / "related_artists.json"
TWO_HOP = 0.35  # weight of a friend-of-a-friend link


class Related:
    def __init__(self, df: pd.DataFrame, path=PATH):
        data = json.loads(path.read_text()) if path.exists() else {}
        # Every artist credited on a catalog song gets an index.
        names = sorted({normalize(a) for lst in df["artist_list"] for a in lst})
        self.index = {n: i for i, n in enumerate(names)}
        n = len(names)
        rows, cols = [], []
        for a, entry in data.items():
            i = self.index.get(a)
            if i is None or not entry or entry.get("mismatch"):
                continue  # not found, or a different artist with the same name
            for b in entry.get("related", []):
                j = self.index.get(normalize(b))
                if j is not None and j != i:
                    rows.append(i)
                    cols.append(j)
        # out[a, b] = 1: a's listeners also like b (as Deezer lists it).
        self.out = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))
        self.out.sum_duplicates()
        self.out.data[:] = 1
        self.adj = self._symmetric(self.out)
        self.has_list = np.zeros(n, dtype=bool)
        for a, entry in data.items():
            if a in self.index and entry and not entry.get("mismatch"):
                self.has_list[self.index[a]] = True
        self.covered = np.asarray(self.adj.sum(axis=1)).ravel() > 0
        # Songs x artists (every credited artist).
        song_rows = np.repeat(np.arange(len(df)), df["artist_list"].map(len))
        artist_cols = [self.index[normalize(a)] for lst in df["artist_list"] for a in lst]
        self.song_artists = sp.csr_matrix(
            (np.ones(len(artist_cols), dtype=np.float32), (song_rows, artist_cols)), shape=(len(df), n))
        self.available = len(rows) > 0

    @staticmethod
    def _symmetric(out):
        return ((out + out.T) > 0).astype(np.float32).tocsr()

    def own_list(self, name: str) -> np.ndarray:
        """Catalog artists that Deezer lists as related to this artist."""
        i = self.index.get(normalize(name))
        return np.array([], dtype=int) if i is None else self.out[i].indices

    def artist_ids(self, names) -> list[int]:
        return [self.index[k] for k in (normalize(x) for x in names) if k in self.index]

    def known(self, names) -> bool:
        """Whether there are listener links for any of these artists."""
        return any(self.covered[i] for i in self.artist_ids(names))

    def scores(self, seed_artists, holdout=(), extra=(), liked=()) -> np.ndarray | None:
        """Per song, 0..1: 1 = an artist fans of the seed artists also like,
        TWO_HOP = liked by fans of those, 0 = no link. None if the seed
        artists have no links at all.

        holdout: artists whose own related lists are ignored, using only links
        from other artists (to evaluate honestly against those lists); True
        means all the seed artists.
        extra: artists linked directly to the seed by other means (Deezer's
        list for a seed artist who is not in the catalog).
        liked: artists of songs the user rated 👍. They count fully
        themselves; an artist their fans like gains half the way to 1 per 👍'd
        artist linking to it (1 link 0.5, 2 links 0.75, ...)."""
        ids = self.artist_ids(seed_artists)
        adj = self.adj
        if holdout is True:
            holdout = seed_artists
        if holdout:
            out = self.out.tolil()
            for i in self.artist_ids(holdout):
                out.rows[i], out.data[i] = [], []
            adj = self._symmetric(out.tocsr())
        extra_ids = self.artist_ids(extra)
        liked_ids = [i for i in self.artist_ids(liked) if i not in set(ids)]
        if not extra_ids and not liked_ids and (not ids or not any(adj[i].nnz for i in ids)):
            return None
        v = np.zeros(adj.shape[0], dtype=np.float32)
        v[ids] = 1
        direct = np.asarray(adj @ v).ravel() > 0
        direct[extra_ids] = True
        two = np.asarray(adj @ direct.astype(np.float32)).ravel() > 0
        artist_score = np.where(direct, 1.0, np.where(two, TWO_HOP, 0.0)).astype(np.float32)
        artist_score[ids] = 1.0  # the seed artists themselves
        if liked_ids:
            u = np.zeros(adj.shape[0], dtype=np.float32)
            u[liked_ids] = 1
            links = np.asarray(adj @ u).ravel()
            support = 1 - 0.5 ** links
            artist_score = artist_score + (1 - artist_score) * support
            artist_score[liked_ids] = 1.0
        # A song gets the best score among its credited artists.
        m = self.song_artists.multiply(artist_score[None, :]).tocsr()
        return np.asarray(m.max(axis=1).todense()).ravel().astype(np.float32)


def doubtful_artists(eng, threshold: float = 0.6) -> list[str]:
    """Artists whose genres differ from those of their listed related
    artists: often a different artist with the same name on Deezer."""
    rel = eng.related
    sa = rel.song_artists.tocsc()
    cnt = np.asarray(sa.sum(axis=0)).ravel()
    tags = (eng.M > 0).astype(np.float32)
    art = (sa.T @ tags) / np.maximum(cnt, 1)[:, None]
    deg = np.asarray(rel.out.sum(axis=1)).ravel()
    nb = (rel.out @ art) / np.maximum(deg, 1)[:, None]
    a, b = art @ eng.G, nb @ eng.G
    c = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)
    names = {i: n for n, i in rel.index.items()}
    return [names[i] for i in np.flatnonzero((deg >= 3) & (c < threshold))]


def propagate_scenes(eng, min_links: int = 5, share: float = 0.6) -> np.ndarray:
    """Fix languages with listener links. Many regional artists are only
    tagged "pop" or "rock", so the language model calls them international;
    but if most artists their fans play sing in one regional language, they
    very likely do too (aiko, Bizarrap, Prateek Kuhad). Returns the updated
    song x scene matrix; only artists with their own (not mismatched) list
    and enough links are moved."""
    rel = eng.related
    scene = eng.scene.copy()
    if not rel.available:
        return scene
    sa = rel.song_artists.tocsc()
    cnt = np.asarray(sa.sum(axis=0)).ravel()
    art_scene = (sa.T @ scene) / np.maximum(cnt, 1)[:, None]
    deg = np.asarray(rel.adj.sum(axis=1)).ravel()
    nb = (rel.adj @ art_scene) / np.maximum(deg, 1)[:, None]
    move = rel.has_list & (deg >= min_links) & (art_scene[:, 0] >= 0.5) & (nb[:, 1:].max(axis=1) >= share)
    if not move.any():
        return scene
    # Songs whose main (first-credited) artist moves.
    first = np.array([rel.index.get(normalize(lst[0]), -1) for lst in eng.df["artist_list"]])
    rows = np.flatnonzero((first >= 0) & move[np.maximum(first, 0)])
    scene[rows] = 0.4 * scene[rows] + 0.6 * nb[first[rows]]
    return scene / scene.sum(axis=1, keepdims=True)
