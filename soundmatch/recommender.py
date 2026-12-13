"""The similarity engine.

Given one or more seed songs (and optionally songs the listener liked or
disliked), every song in the catalog gets a match score in 0..1 built
from several separately-measured kinds of similarity:

  sound      weighted distance over the descriptors that shape how a song
             feels: energy, danceability, mood (valence), acoustic vs.
             electronic, vocal vs. instrumental, rap/spoken vs. sung,
             loudness, live feel, length
  genre      soft genre affinity. Genres are related to each other through
             co-occurrence, sound and name ("indie-pop" ~ "pop"), so a
             synth-pop seed can still match a dance-pop song
  tempo      BPM closeness; half- and double-time count as near matches
  harmony    key compatibility on the Camelot wheel
  meter      same time signature (3/4 waltz vs. 4/4)
  reach      similar popularity tier
  scene      same language / regional scene (see scene.py)

The candidate list is then re-ranked for variety: at most `per_artist`
songs per artist, never another version of a seed, and maximal marginal
relevance so the results are not 15 near-copies of each other.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .catalog import genre_list, multi_hot, normalize
from .deezer import COVER_URL
from .scene import compute_scenes

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Weight of each descriptor inside the "sound" distance.
SOUND_WEIGHTS = {
    "energy": 1.6,
    "valence": 1.3,
    "danceability": 1.2,
    "acousticness": 1.3,
    "instrumentalness": 1.2,
    "speechiness": 1.0,
    "loudness": 0.8,
    "liveness": 0.3,
    "duration": 0.25,
}

# Deep listening: how many top candidates are re-scored by sound, and how
# much that score counts in their final match.
DEEP_SHORTLIST = 36
DEEP_WEIGHT = 0.3
# Refine: how much a 👎 lowers songs that are similar to it in every respect,
# whether a 👎'd artist's other songs are dropped, and the weight of a 👍 song
# as an extra seed (tuned with scripts/evaluate_refine.py).
DISLIKE_PENALTY = 0.0
BLOCK_DISLIKED_ARTISTS = True
LIKED_WEIGHT = 0.5
# Genre tags that mostly say where an artist is from, not how they sound
# (many of these artists sing in English).
ORIGIN_GENRES = {"swedish", "german", "french", "british"}
# "Fans also like" (related.py): how far a listener link lifts a song.
FANS_WEIGHT = 2.0
# Strict fit: results must share tempo (within this many octaves, about 8%),
# a style genre and the language of the songs you picked, as long as at least
# STRICT_MIN_ARTISTS different artists qualify.
STRICT_TEMPO = float(np.log2(1.08))
STRICT_MIN_ARTISTS = 30

NOVELTY_GENRES = {"children", "kids", "comedy"}
HOLIDAY_RE = (r"\b(?:christmas|xmas|jingle|santa|sleigh|rudolph|mistletoe|navidad|"
              r"weihnacht\w*|noel|holiday|feliz navidad|silent night|snowman)\b")

# Weight of each kind of similarity in the final score.
SCORE_WEIGHTS = {
    "sound": 0.40,
    "genre": 0.27,
    "tempo": 0.11,
    "scene": 0.09,
    "harmony": 0.05,
    "reach": 0.05,
    "meter": 0.03,
}


@dataclass
class Seed:
    """A song used as the reference. Either a catalog row index, or a
    feature vector from audio analysis (row is None)."""

    features: dict
    genres_affinity: np.ndarray | None = None  # soft genre vector (G,)
    scene: np.ndarray | None = None  # language / regional scene probabilities
    # Components that carry no information for this seed (e.g. tempo for a
    # text description that doesn't mention speed): scored neutrally.
    neutral: frozenset = frozenset()
    # Optional per-descriptor mask for the sound distance (1 = compare).
    sound_mask: np.ndarray | None = None
    row: int | None = None
    weight: float = 1.0
    # For a song whose artist isn't in the catalog: artists their fans also
    # like (from Deezer), used like the catalog's own listener links.
    related: tuple = ()


@dataclass
class RecommendOptions:
    count: int = 10
    per_artist: int = 1
    include_seed_artist: bool = True
    popularity: str = "any"  # any | popular | hidden
    allow_explicit: bool = True
    diversity: float = 0.25  # 0 = pure similarity, 1 = maximum variety
    same_language: bool = False  # only songs from the seed's language scene
    min_genre: float = 0.0  # drop songs whose genre affinity is below this
    exclude_ids: set = field(default_factory=set)
    # Evaluation only: ignore the main seeds' own related lists (not those of
    # songs the user liked, which are fair game).
    fans_holdout: bool = False
    # Keep results to songs matching the seeds' tempo, genre and language
    # when enough of them exist (see Recommender._strict_fit).
    strict: bool = True


def core_title(title: str) -> str:
    """Title up to the first comma, colon or bracket: the name of the piece."""
    return normalize(re.split(r"[,:(\[]| - ", str(title))[0])


def camelot(key: int, mode: int) -> tuple[int, int]:
    """Position on the Camelot wheel: (number 1-12, 0=minor/A, 1=major/B)."""
    if key < 0:
        return (-1, mode)
    # C major = 8B, A minor = 8A. Each fifth up is +1.
    if mode == 1:
        num = (8 + 7 * key) % 12
    else:
        num = (8 + 7 * ((key + 3) % 12)) % 12
    return (num if num else 12, mode)


def key_name(key: int, mode: int) -> str:
    if key < 0:
        return "unknown key"
    return f"{NOTE_NAMES[int(key)]} {'major' if mode else 'minor'}"


class Recommender:
    def __init__(self, catalog: pd.DataFrame):
        self.df = catalog.reset_index(drop=True)
        df = self.df
        n = len(df)

        # ---- sound space (each column scaled to unit spread)
        cols = {
            "energy": df["energy"].to_numpy(),
            "valence": df["valence"].to_numpy(),
            "danceability": df["danceability"].to_numpy(),
            "acousticness": np.sqrt(df["acousticness"].to_numpy()),
            "instrumentalness": np.sqrt(df["instrumentalness"].to_numpy()),
            "speechiness": np.log10(df["speechiness"].to_numpy() * 100 + 1) / 2,
            "loudness": np.clip(df["loudness"].to_numpy(), -40, 2),
            "liveness": np.sqrt(df["liveness"].to_numpy()),
            "duration": np.log(df["duration_ms"].clip(30_000, 1_200_000).to_numpy()),
        }
        self.sound_names = list(SOUND_WEIGHTS)
        X = np.column_stack([cols[k] for k in self.sound_names]).astype(np.float32)
        self.sound_mean = X.mean(axis=0)
        self.sound_std = X.std(axis=0) + 1e-6
        self.sound_w = np.sqrt(np.array([SOUND_WEIGHTS[k] for k in self.sound_names], dtype=np.float32))
        self.X = ((X - self.sound_mean) / self.sound_std) * self.sound_w

        rng = np.random.default_rng(0)
        a, b = rng.integers(0, n, 20000), rng.integers(0, n, 20000)
        self.sound_scale = float(np.median(np.linalg.norm(self.X[a] - self.X[b], axis=1)))

        self.log_tempo = np.log2(df["tempo"].clip(30, 250).to_numpy())
        cam = [camelot(int(k), int(m)) for k, m in zip(df["key"], df["mode"])]
        self.cam_num = np.array([c[0] for c in cam])
        self.cam_mode = np.array([c[1] for c in cam])
        self.ts = df["time_signature"].to_numpy()
        self.pop = df["popularity"].to_numpy().astype(np.float32)
        self.explicit = df["explicit"].to_numpy()
        self.artist_keys = df["artist_key"].to_numpy()
        self.song_keys = (df["artist_key"] + "|" + df["title_key"]).to_numpy()

        # ---- genre space
        self.genres = genre_list(df)
        self.M = multi_hot(df, self.genres)
        self.M_norm = self.M / self.M.sum(axis=1, keepdims=True)
        self.G = self._genre_similarity()
        self._origin_mask = np.isin(self.genres, list(ORIGIN_GENRES))
        self.scene = compute_scenes(df)
        self.deep_index = None  # set by the server when a deep index exists
        from .related import Related, propagate_scenes

        self.related = Related(df)  # listener links; empty until built
        self.scene = propagate_scenes(self)
        self.scene_main = self.scene.argmax(axis=1)
        text = (df["track_name"] + " " + df["album_name"].fillna("")).str.lower()
        self.holiday = text.str.contains(HOLIDAY_RE, regex=True).to_numpy()

        self._search = df["search_key"].to_numpy(dtype=str)
        self._title = df["title_key"].to_numpy()
        self._artist = df["artist_key"].to_numpy()

    # ------------------------------------------------------------------ genres
    def _genre_similarity(self) -> np.ndarray:
        M = self.M
        counts = M.sum(axis=0)
        co = M.T @ M
        co_sim = co / np.minimum.outer(counts, counts)
        co_sim = np.sqrt(np.clip(co_sim, 0, 1))

        centroids = (M.T @ self.X) / counts[:, None]
        c = centroids / (np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-9)
        sound_sim = np.clip(c @ c.T, 0, 1) ** 2

        tokens = [set(g.replace("-n-", "-").split("-")) for g in self.genres]
        generic = {"music", "pop", "rock"}  # shared parts that still mean something
        tok = np.zeros_like(co_sim)
        for i, ti in enumerate(tokens):
            for j, tj in enumerate(tokens):
                shared = ti & tj
                if shared:
                    tok[i, j] = 0.8 if shared - generic or len(ti) == len(tj) == 1 else 0.6

        G = np.maximum(co_sim, tok)
        G = 0.75 * G + 0.25 * sound_sim
        np.fill_diagonal(G, 1.0)
        return G.astype(np.float32)

    def genre_affinity_for_row(self, row: int) -> np.ndarray:
        """Soft genre vector for a song: how related every genre is to it.

        Tags that only say where an artist is from (Robyn is "swedish", Oasis
        "british") count half when the song also has a style tag: fans of
        Robyn want synth-pop, not any Swedish song. Language is handled
        separately (scene.py)."""
        own = self.M[row] > 0
        origin = own & self._origin_mask
        style = own & ~self._origin_mask
        if not origin.any():
            return self.G[own].max(axis=0)
        if style.any():
            return np.maximum(self.G[style].max(axis=0), 0.5 * self.G[origin].max(axis=0))
        # Only an origin tag: take the style from the artist's other songs,
        # or else from the artists their fans also like.
        same_artist = self.M[self.artist_keys == self.artist_keys[row]] > 0
        style = same_artist.any(axis=0) & ~self._origin_mask
        if style.any():
            style_aff = self.G[style].max(axis=0)
        elif self.scene[row].argmax() != 0:
            # Sung in the local language: here the origin tag is the style
            # (Swedish-language pop listeners want Swedish-language pop).
            return self.G[own].max(axis=0)
        else:
            style_aff = self._style_from_fans(row)
            if style_aff is None:
                return self.G[own].max(axis=0)  # nothing better to go on
        return np.maximum(style_aff, 0.5 * self.G[origin].max(axis=0))

    def _style_from_fans(self, row: int) -> np.ndarray | None:
        """Genre affinity from the style tags of artists linked by listeners."""
        rel = getattr(self, "related", None)
        if rel is None or not rel.available:
            return None
        linked = set()
        for i in rel.artist_ids(self.df.at[row, "artist_list"]):
            linked.update(rel.adj[i].indices.tolist())
        songs = self._songs_by_artist_ids(linked)
        return self._style_from_songs(songs) if songs.size else None

    def _songs_by_artist_ids(self, ids) -> np.ndarray:
        rel = self.related
        mask = np.zeros(rel.adj.shape[0], dtype=np.float32)
        mask[list(ids)] = 1
        return np.flatnonzero(np.asarray(rel.song_artists @ mask).ravel() > 0)

    def _style_votes(self, songs: np.ndarray, weights: np.ndarray | None = None,
                     per_artist: bool = False) -> np.ndarray:
        """Votes (0..1) for each style genre among songs' tags. per_artist:
        every artist gets one vote however many of their songs are listed."""
        tags = (self.M[songs] > 0).astype(np.float32)
        tags[:, self._origin_mask] = 0
        if weights is None and per_artist:
            _, inv, cnt = np.unique(self.artist_keys[songs], return_inverse=True, return_counts=True)
            weights = 1.0 / cnt[inv]
        votes = tags.sum(axis=0) if weights is None else weights @ tags
        return votes / votes.max() if votes.max() > 0 else votes

    def _style_from_votes(self, votes: np.ndarray) -> np.ndarray | None:
        if votes.sum() == 0:
            return None
        full = votes / votes.max()
        return np.clip(full @ self.G / (full.sum() + 1e-9) * 3, 0, 1) * 0.5 + full * 0.5

    def _style_from_songs(self, songs: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray | None:
        """Soft genre affinity from a vote among songs' style tags."""
        return self._style_from_votes(self._style_votes(songs, weights))

    def _linked_style(self, linked_songs: np.ndarray, deep_vec=None) -> np.ndarray | None:
        """Genre for a song by an artist outside the catalog: each artist
        their fans also like votes once, narrowed by the genres of the songs
        the neural model hears as closest. Picks the right genre for 83% of
        test songs, against 73% for a plain vote over all linked songs."""
        votes = self._style_votes(linked_songs, per_artist=True)
        nn, w = self._deep_neighbours(deep_vec)
        if nn is not None and w.sum() > 0:
            votes = votes * (0.2 + self._style_votes(nn, w))
        return self._style_from_votes(votes)

    def _deep_neighbours(self, deep_vec, k: int = 50, skip_artist: str | None = None):
        idx = self.deep_index
        if deep_vec is None or idx is None or idx.has.sum() < 1000:
            return None, None
        sims = idx.vec @ deep_vec
        sims[~idx.has] = -1
        if skip_artist:
            sims[self._artist == skip_artist] = -1
        nn = np.argpartition(-sims, k)[:k]
        return nn, np.clip(sims[nn], 0, None)

    def neighbours(self, sound_vec: np.ndarray, k: int = 60) -> np.ndarray:
        d = np.linalg.norm(self.X - sound_vec, axis=1)
        return np.argpartition(d, k)[:k]

    def genre_affinity_from_neighbours(self, sound_vec: np.ndarray, k: int = 60) -> np.ndarray:
        """For analysed audio with no genre tag: vote among the nearest songs."""
        nn = self.neighbours(sound_vec, k)
        votes = self.M_norm[nn].sum(axis=0)
        votes = votes / (votes.max() + 1e-9)
        return np.clip(votes @ self.G / (votes.sum() + 1e-9) * 3, 0, 1) * 0.5 + votes * 0.5

    # ------------------------------------------------------------------ search
    def search(self, query: str, limit: int = 10) -> list[dict]:
        q = normalize(query)
        if not q:
            return []
        words = q.split()
        mask = np.ones(len(self.df), dtype=bool)
        for w in words:
            mask &= np.char.find(self._search, w) >= 0
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return []
        score = self.pop[idx].copy()
        score += np.where(self._title[idx] == q, 200, 0)
        score += np.array([60 if q.startswith(t) or t.startswith(q) else 0 for t in self._title[idx]])
        order = idx[np.argsort(-score)][:limit]
        return [self.song_info(int(i)) for i in order]

    def find(self, title: str, artist: str | None = None) -> int | None:
        hits = self.search(f"{title} {artist or ''}", limit=1)
        return hits[0]["row"] if hits else None

    # ------------------------------------------------------------------ seeds
    def seed_from_row(self, row: int, weight: float = 1.0) -> Seed:
        r = self.df.iloc[row]
        return Seed(features=r.to_dict(), genres_affinity=self.genre_affinity_for_row(row),
                    scene=self.scene[row], row=row, weight=weight)

    def sound_vector(self, f: dict) -> np.ndarray:
        raw = {
            "energy": f["energy"],
            "valence": f["valence"],
            "danceability": f["danceability"],
            "acousticness": np.sqrt(np.clip(f["acousticness"], 0, 1)),
            "instrumentalness": np.sqrt(np.clip(f["instrumentalness"], 0, 1)),
            "speechiness": np.log10(np.clip(f["speechiness"], 0, 1) * 100 + 1) / 2,
            "loudness": np.clip(f["loudness"], -40, 2),
            "liveness": np.sqrt(np.clip(f["liveness"], 0, 1)),
            "duration": np.log(np.clip(f["duration_ms"], 30_000, 1_200_000)),
        }
        v = np.array([raw[k] for k in self.sound_names], dtype=np.float32)
        return ((v - self.sound_mean) / self.sound_std) * self.sound_w

    def seed_from_features(self, f: dict, weight: float = 1.0, artist: str | None = None,
                           related: list[str] | None = None, deep_vec: np.ndarray | None = None,
                           text: str | None = None) -> Seed:
        """Seed from analysed audio. Genre and language scene come from the
        best source available:
          1. the artist's own songs, if the artist is in the catalog;
          2. the songs of artists their fans also like (`related`, from
             Deezer), for artists outside the catalog;
          3. the songs that sound most alike to the neural model (`deep_vec`)
             for genre, with a neutral-ish scene;
          4. the songs closest on the audio descriptors (weakest).
        For an artist outside the catalog, `text` (title and artist name)
        also votes on the language: "Vou Por Aí" is Portuguese."""
        vec = self.sound_vector(f)
        rows = np.flatnonzero(self._artist == normalize(artist)) if artist else np.array([], int)
        rel = getattr(self, "related", None)
        linked = rel.artist_ids(related or []) if rel is not None else []
        linked_songs = self._songs_by_artist_ids(linked) if len(linked) >= 3 else np.array([], int)
        if rows.size:
            aff = np.mean([self.genre_affinity_for_row(r) for r in rows], axis=0)
            aff = aff / (aff.max() + 1e-9)
            scene = self.scene[rows].mean(axis=0)
            f = {**f, "genres": sorted({g for r in rows for g in self.df.at[r, "genres"]})}
        elif linked_songs.size and (style := self._linked_style(linked_songs, deep_vec)) is not None:
            aff = style / (style.max() + 1e-9)
            scene = self.scene[linked_songs].mean(axis=0)
        else:
            idx = self.deep_index
            style = None
            if deep_vec is not None and idx is not None and idx.has.sum() >= 1000:
                sims = idx.vec @ deep_vec
                sims[~idx.has] = -1
                nn = np.argpartition(-sims, 50)[:50]
                style = self._style_from_songs(nn, weights=np.clip(sims[nn], 0, None))
            if style is not None:
                aff = 0.25 + 0.75 * style / (style.max() + 1e-9)
            else:
                aff = 0.5 + 0.5 * self.genre_affinity_from_neighbours(vec)
            # Language unknown: lean on "international", keep scene neutral-ish.
            scene = 0.5 * self.scene[self.neighbours(vec)].mean(axis=0)
            scene[0] += 0.5
        if text and not rows.size:
            from .scene import text_scene

            scene = 0.5 * scene / scene.sum() + 0.5 * text_scene(self.df, text)
        return Seed(features=f, genres_affinity=aff, scene=scene, weight=weight, related=tuple(related or ()))

    # ------------------------------------------------------------------ scoring
    def component_scores(self, seed: Seed) -> dict[str, np.ndarray]:
        f = seed.features
        vec = self.X[seed.row] if seed.row is not None else self.sound_vector(f)
        if seed.sound_mask is None:
            d = np.linalg.norm(self.X - vec, axis=1)
        else:
            m = seed.sound_mask
            kept = float(np.sum(m * self.sound_w ** 2) / np.sum(self.sound_w ** 2))
            d = np.linalg.norm((self.X - vec) * m, axis=1) / np.sqrt(max(kept, 1e-3))
        sound = np.exp(-np.log(2) * (d / (0.55 * self.sound_scale)) ** 2)

        if seed.genres_affinity is not None:
            genre = (self.M_norm @ seed.genres_affinity)
        else:
            genre = np.full(len(self.df), 0.5, dtype=np.float32)

        lt = np.log2(np.clip(f["tempo"], 30, 250))
        diff = np.abs(self.log_tempo - lt)
        folded = np.minimum(diff, np.abs(diff - 1) + 0.06)  # half/double time
        tempo = np.exp(-(folded / 0.1) ** 2)

        num, mode = camelot(int(f["key"]), int(f["mode"]))
        if num < 0:
            harmony = np.full(len(self.df), 0.5)
        else:
            step = np.abs(self.cam_num - num) % 12
            step = np.minimum(step, 12 - step)
            same_mode = self.cam_mode == mode
            harmony = np.select(
                [(step == 0) & same_mode, step == 0, (step == 1) & same_mode, step <= 2],
                [1.0, 0.85, 0.8, 0.45], 0.15,
            )
            harmony = np.where(self.cam_num < 0, 0.5, harmony)

        meter = np.where(self.ts == f["time_signature"], 1.0, 0.4)
        if seed.scene is not None:
            scene = self.scene @ seed.scene
            # Rescale: same scene ~1, unrelated ~0.
            scene = np.clip(scene / (seed.scene @ seed.scene + 1e-9), 0, 1)
        else:
            scene = np.full(len(self.df), 0.5, dtype=np.float32)
        if f.get("popularity") is None:
            reach = np.full(len(self.df), 0.5, dtype=np.float32)
        else:
            reach = 1 - np.abs(self.pop - f["popularity"]) / 100
        comp = {"sound": sound, "genre": genre, "tempo": tempo, "scene": scene,
                "harmony": harmony, "meter": meter, "reach": reach}
        for k in seed.neutral:
            comp[k] = np.full(len(self.df), 0.5, dtype=np.float32)
        return comp

    def score(self, seeds: list[Seed], disliked: list[Seed] | None = None):
        total_w = sum(s.weight for s in seeds)
        parts = {k: np.zeros(len(self.df), dtype=np.float32) for k in SCORE_WEIGHTS}
        for s in seeds:
            comp = self.component_scores(s)
            for k in parts:
                parts[k] += comp[k] * (s.weight / total_w)
        final = sum(SCORE_WEIGHTS[k] * parts[k] for k in SCORE_WEIGHTS)
        for s in disliked or []:
            comp = self.component_scores(s)
            neg = sum(SCORE_WEIGHTS[k] * comp[k] for k in SCORE_WEIGHTS)
            final = final - DISLIKE_PENALTY * np.clip(neg - 0.55, 0, None) * s.weight
        return final, parts

    # --------------------------------------------------------------- recommend
    def recommend(self, seeds: list[Seed], opts: RecommendOptions,
                  disliked: list[Seed] | None = None, deep_fn=None,
                  deep_weight: float | None = None, deep_all: np.ndarray | None = None,
                  deep_pool: int = 300, fans_weight: float | None = None) -> list[dict]:
        """Deep listening (deep.py) can be blended into the match score:
        `deep_all` holds a 0..1 sound-alike score for every catalog song
        (nan = no audio), from the pre-computed deep index; or
        `deep_fn(rows) -> scores` computes them for the best candidates only,
        when there is no index."""
        count = int(np.clip(opts.count, 3, 15))
        final, parts = self.score(seeds, disliked)
        final = final.copy()
        w = DEEP_WEIGHT if deep_weight is None else deep_weight
        fw = FANS_WEIGHT if fans_weight is None else fans_weight

        # "Fans also like": lift songs by artists that listeners of the seed
        # artists also play, when their genre and sound fit too. Only ever a
        # lift, so seeds without listener data rank as before.
        fans = None
        if fw > 0 and self.related is not None and self.related.available:
            holdout = self._seed_artist_names([sd for sd in seeds if sd.weight >= 1]) if opts.fans_holdout else ()
            main = [sd for sd in seeds if sd.weight >= 1] or seeds
            fans = self.related.scores(self._seed_artist_names(main), holdout=holdout,
                                       extra=[a for sd in main for a in sd.related],
                                       liked=self._seed_artist_names([sd for sd in seeds if sd not in main]))
        if fans is not None:
            parts["fans"] = fans
            # Move a linked song part of the way towards a perfect score.
            # (Not capped: a stronger link keeps ranking higher; the match %
            # shown is clipped at 100.)
            lift = fw * fans * (0.4 + 0.6 * parts["genre"]) * (0.4 + 0.6 * parts["sound"])
            final = final + lift * (1 - np.clip(final, 0, 1))

        deep_scores: dict[int, float] = {}
        blocked = np.zeros(len(self.df), dtype=bool)
        seed_rows = [s.row for s in seeds if s.row is not None]
        seed_songs = {self.song_keys[r] for r in seed_rows}
        seed_artists = {self.artist_keys[r] for r in seed_rows}
        blocked |= np.isin(self.song_keys, list(seed_songs))
        if opts.exclude_ids:
            blocked |= self.df["track_id"].isin(opts.exclude_ids).to_numpy()
        for s in seeds:
            t = s.features.get("title_key") or normalize(s.features.get("track_name", ""))
            a = s.features.get("artist_key") or normalize(s.features.get("main_artist", ""))
            if t and a:
                same_artist = self._artist == a
                blocked |= same_artist & (self._title == t)
                # Other recordings of the same piece ("Clair de Lune, L. 32" vs
                # "Suite bergamasque, L. 75: III. Clair de lune").
                core = core_title(s.features.get("track_name", "")) or t
                for r in np.flatnonzero(same_artist):
                    other = self._title[r]
                    other_core = core_title(self.df.at[r, "track_name"])
                    if (len(core) >= 4 and core in other) or (len(other_core) >= 4 and other_core in t):
                        blocked[r] = True
        if not opts.include_seed_artist:
            blocked |= np.isin(self.artist_keys, list(seed_artists))
        if BLOCK_DISLIKED_ARTISTS and disliked:
            blocked |= np.isin(self.artist_keys, [self.artist_keys[d.row] for d in disliked if d.row is not None])
        if not opts.allow_explicit:
            blocked |= self.explicit
        # Holiday songs only for a holiday seed.
        if not any(s.row is not None and self.holiday[s.row] for s in seeds):
            blocked |= self.holiday
        # Novelty genres (nursery rhymes, comedy) only when the seed is one.
        seed_genres = {g for s in seeds for g in (s.features.get("genres") or [])}
        for g in NOVELTY_GENRES - seed_genres:
            if g in self.genres:
                blocked |= self.M[:, self.genres.index(g)] > 0
        if opts.same_language and seeds[0].scene is not None:
            # Hard filter: keep songs that plausibly share the main scene.
            main = int(np.argmax(seeds[0].scene))
            others = np.delete(self.scene, main, axis=1).max(axis=1)
            blocked |= (self.scene[:, main] < 0.35) | (others > self.scene[:, main] + 0.1)
        if opts.popularity == "popular":
            blocked |= self.pop < 55
        elif opts.popularity == "hidden":
            blocked |= (self.pop > 45) | (self.pop < 10)
        if opts.min_genre > 0:
            blocked |= parts["genre"] < opts.min_genre
        if opts.strict:
            blocked |= ~self._strict_fit(seeds, blocked, count)
        final[blocked] = -np.inf

        pool_size = max(400, deep_pool if deep_all is not None else 0)
        pool = np.argpartition(-final, pool_size)[:pool_size]
        pool = pool[np.argsort(-final[pool])]
        pool = pool[np.isfinite(final[pool])]

        if deep_all is not None and pool.size:
            # Deep listening re-ranks the songs that already match on genre,
            # tempo, mood and language; it never overrides them across the
            # whole catalog (that cost genre and tempo accuracy in tests).
            pool = pool[:deep_pool]
            # The neural model hears timbre, voice and production well but
            # barely notices tempo, energy or mood, so its vote counts fully
            # only for songs whose tempo, genre and sound descriptors also fit.
            d = (deep_all[pool] * (0.4 + 0.6 * parts["tempo"][pool]) * (0.4 + 0.6 * parts["genre"][pool])
                 * (0.4 + 0.6 * parts["sound"][pool]))
            has = np.isfinite(d)
            # Songs without audio get the typical score of the shortlist, a
            # little lowered: unknown ranks below a good match, above a poor one.
            fill = float(np.median(d[has])) - 0.1 if has.any() else 0.5
            final[pool] = (1 - w) * final[pool] + w * np.where(has, np.nan_to_num(d), max(fill, 0.0))
            pool = pool[np.argsort(-final[pool])]
            deep_scores = {int(r): float(deep_all[r]) for r in pool if np.isfinite(deep_all[r])}
        elif deep_fn is not None and pool.size:
            # Re-score the best candidates (a few per artist at most) by sound.
            shortlist, per = [], {}
            for r in pool:
                a = self.artist_keys[r]
                if per.get(a, 0) < opts.per_artist + 1:
                    per[a] = per.get(a, 0) + 1
                    shortlist.append(int(r))
                if len(shortlist) >= DEEP_SHORTLIST:
                    break
            sims = np.asarray(deep_fn(shortlist), dtype=np.float32)
            for r, sim in zip(shortlist, sims):
                if np.isfinite(sim):
                    deep_scores[r] = float(sim)
                    final[r] = (1 - w) * final[r] + w * sim
                else:
                    # No audio to compare: keep it but rank it a bit lower.
                    final[r] -= 0.02
            if len(deep_scores) >= count:
                pool = np.array(shortlist)
                pool = pool[np.argsort(-final[pool])]

        # Maximal marginal relevance with an artist cap.
        lam = 1 - 0.5 * float(np.clip(opts.diversity, 0, 1))
        chosen: list[int] = []
        artist_count: dict[str, int] = {}
        titles: set[str] = set()
        while len(chosen) < count and pool.size:
            if chosen:
                dmin = np.min(np.linalg.norm(
                    self.X[pool][:, None, :] - self.X[chosen][None, :, :], axis=2), axis=1)
                redundancy = np.exp(-(dmin / (0.35 * self.sound_scale)) ** 2)
                mmr = lam * final[pool] - (1 - lam) * redundancy * 0.5
            else:
                mmr = final[pool]
            best_pos = int(np.argmax(mmr))
            best = int(pool[best_pos])
            pool = np.delete(pool, best_pos)
            artist = self.artist_keys[best]
            limit = opts.per_artist
            if artist_count.get(artist, 0) >= limit or self.song_keys[best] in titles:
                continue
            artist_count[artist] = artist_count.get(artist, 0) + 1
            titles.add(self.song_keys[best])
            chosen.append(best)

        chosen.sort(key=lambda i: -final[i])
        results = []
        for i in chosen:
            info = self.song_info(i)
            info["match"] = round(min(float(final[i]), 1.0) * 100, 1)
            info["breakdown"] = {k: round(float(parts[k][i]) * 100) for k in SCORE_WEIGHTS}
            info["why"] = self.explain(seeds[0].features, i, parts, seeds[0].neutral)
            if fans is not None:
                info["breakdown"]["fans"] = round(float(fans[i]) * 100)
                if fans[i] >= 1.0 and self.artist_keys[i] not in seed_artists:
                    info["why"] = ["Fans of your song's artist like this artist"] + info["why"][:3]
            if i in deep_scores:
                info["breakdown"]["deep"] = round(deep_scores[i] * 100)
                if deep_scores[i] >= 0.75:
                    info["why"] = ["Sounds alike (neural listening)"] + info["why"][:3]
            results.append(info)
        return results

    def _fit_checks(self, seed: Seed) -> list[np.ndarray]:
        """Same tempo (within 8%, half/double time allowed), a shared style
        genre, and the same language scene as one seed."""
        n = len(self.df)
        checks = []
        f = seed.features
        if "tempo" not in seed.neutral and f.get("tempo"):
            lt = np.log2(np.clip(f["tempo"], 30, 250))
            diff = np.abs(self.log_tempo - lt)
            checks.append(np.minimum(diff, np.abs(diff - 1)) < STRICT_TEMPO)
        else:
            checks.append(np.ones(n, dtype=bool))
        aff = seed.genres_affinity
        if "genre" not in seed.neutral and aff is not None and aff.max() > 0:
            # The seed's own style genres (origin tags count half, so they
            # drop out here unless there is nothing else).
            top = aff >= 0.95 * aff.max()
            checks.append((self.M[:, top] > 0).any(axis=1))
        else:
            checks.append(np.ones(n, dtype=bool))
        if seed.scene is not None:
            checks.append(self.scene_main == int(np.argmax(seed.scene)))
        else:
            checks.append(np.ones(n, dtype=bool))
        return checks

    def _strict_fit(self, seeds: list[Seed], blocked: np.ndarray, count: int) -> np.ndarray:
        """Songs that match the songs you picked on tempo, genre and language.

        Rated 👍 songs are only taste hints: the fit is measured against
        the songs you started from. With several seeds a song may fit any one
        of them. When too few songs (by distinct artists) pass every check,
        it relaxes: tempo goes first, then genre; language is kept longest."""
        core = [s for s in seeds if s.weight >= 1] or seeds
        per_seed = [self._fit_checks(s) for s in core]
        need = max(STRICT_MIN_ARTISTS, 2 * count)
        open_ = ~blocked
        for keep in ((0, 1, 2), (1, 2), (2,), ()):
            ok = np.zeros(len(self.df), dtype=bool)
            for checks in per_seed:
                m = np.ones(len(self.df), dtype=bool)
                for k in keep:
                    m &= checks[k]
                ok |= m
            if len(np.unique(self.artist_keys[ok & open_])) >= need:
                return ok
        return np.ones(len(self.df), dtype=bool)

    def _seed_artist_names(self, seeds: list[Seed]) -> list[str]:
        names = []
        for s in seeds:
            if s.row is not None:
                names += list(self.df.at[s.row, "artist_list"])
            elif s.features.get("main_artist"):
                names.append(s.features["main_artist"])
        return names

    # ----------------------------------------------------------------- display
    def song_info(self, row: int) -> dict:
        r = self.df.iloc[row]
        cover = None
        if self.deep_index is not None and self.deep_index.md5[row]:
            cover = COVER_URL.format(md5=self.deep_index.md5[row])
        return {
            "cover": cover,
            "row": int(row),
            "track_id": r["track_id"],
            "title": r["track_name"],
            "artists": r["artists"],
            "main_artist": r["main_artist"],
            "album": r["album_name"],
            "genres": list(r["genres"]),
            "popularity": int(r["popularity"]),
            "explicit": bool(r["explicit"]),
            "profile": profile(r.to_dict()),
        }

    def explain(self, seed: dict, row: int, parts: dict, neutral: frozenset = frozenset()) -> list[str]:
        r = self.df.iloc[row]
        out: list[tuple[float, str]] = []
        sg = set(seed.get("genres") or [])
        shared = sorted(sg & set(r["genres"]))
        if shared:
            out.append((0.9, f"Both {', '.join(shared[:2])}"))
        elif parts["genre"][row] > 0.6:
            out.append((0.6, f"Related genre ({', '.join(r['genres'][:2])})"))
        t1, t2 = max(float(seed["tempo"]), 1.0), max(float(r["tempo"]), 1.0)
        if "tempo" in neutral:
            pass
        elif abs(t1 - t2) / t1 < 0.04:
            out.append((0.8, f"Same tempo (~{round(t2)} BPM)"))
        elif abs(t1 - 2 * t2) / t1 < 0.05 or abs(2 * t1 - t2) / t1 < 0.05:
            out.append((0.5, f"Half/double-time groove ({round(t2)} BPM)"))
        for k, label in (("energy", "energy"), ("valence", "mood"), ("danceability", "groove"),
                         ("acousticness", "acoustic/electronic balance")):
            if abs(float(seed[k]) - float(r[k])) < 0.06:
                out.append((0.7 - abs(float(seed[k]) - float(r[k])), f"Matching {label}"))
        if (float(seed["instrumentalness"]) > 0.5) == (float(r["instrumentalness"]) > 0.5):
            kind = "instrumental" if r["instrumentalness"] > 0.5 else "vocal-led"
            out.append((0.4, f"Both {kind}"))
        if float(seed["speechiness"]) > 0.25 and float(r["speechiness"]) > 0.25:
            out.append((0.75, "Both rap / spoken-word heavy"))
        if parts["harmony"][row] >= 0.8:
            out.append((0.45, f"Harmonically compatible key ({key_name(int(r['key']), int(r['mode']))})"))
        out.sort(key=lambda x: -x[0])
        return [t for _, t in out[:4]]


def mood_label(valence: float, energy: float) -> str:
    if energy >= 0.6:
        return "euphoric / upbeat" if valence >= 0.5 else "intense / aggressive"
    if energy >= 0.35:
        return "warm / feel-good" if valence >= 0.5 else "moody / bittersweet"
    return "peaceful / sweet" if valence >= 0.5 else "melancholic / dark"


def profile(f: dict) -> dict:
    """Human-readable profile of a song's sound."""
    return {
        "tempo": round(float(f["tempo"])),
        "key": key_name(int(f["key"]), int(f["mode"])),
        "camelot": "".join(str(x) for x in (camelot(int(f["key"]), int(f["mode"]))[0],)) +
                   ("B" if int(f["mode"]) else "A") if int(f["key"]) >= 0 else "?",
        "time_signature": f"{int(f['time_signature'])}/4",
        "mood": mood_label(float(f["valence"]), float(f["energy"])),
        "voice": ("instrumental" if f["instrumentalness"] > 0.5 else
                  "rap / spoken" if f["speechiness"] > 0.33 else "sung vocals"),
        "texture": ("acoustic" if f["acousticness"] > 0.6 else
                    "electronic / produced" if f["acousticness"] < 0.15 else "mixed acoustic + electric"),
        "bars": {k: round(float(f[k]), 3) for k in
                 ("energy", "danceability", "valence", "acousticness",
                  "instrumentalness", "speechiness", "liveness")},
        "loudness": round(float(f["loudness"]), 1),
    }
