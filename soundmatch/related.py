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
            if i is None or not entry:
                continue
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
            if a in self.index and entry:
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

    def scores(self, seed_artists, holdout: bool = False) -> np.ndarray | None:
        """Per song, 0..1: 1 = an artist fans of the seed artists also like,
        TWO_HOP = liked by fans of those, 0 = no link. None if the seed
        artists have no links at all.

        holdout: ignore the seed artists' own related lists, using only links
        from other artists (to evaluate honestly against those lists)."""
        ids = self.artist_ids(seed_artists)
        adj = self.adj
        if holdout:
            out = self.out.tolil()
            for i in ids:
                out.rows[i], out.data[i] = [], []
            adj = self._symmetric(out.tocsr())
        if not ids or not any(adj[i].nnz for i in ids):
            return None
        v = np.zeros(adj.shape[0], dtype=np.float32)
        v[ids] = 1
        direct = np.asarray(adj @ v).ravel() > 0
        two = np.asarray(adj @ direct.astype(np.float32)).ravel() > 0
        artist_score = np.where(direct, 1.0, np.where(two, TWO_HOP, 0.0)).astype(np.float32)
        artist_score[ids] = 1.0  # the seed artists themselves
        # A song gets the best score among its credited artists.
        m = self.song_artists.multiply(artist_score[None, :]).tocsr()
        return np.asarray(m.max(axis=1).todense()).ravel().astype(np.float32)
