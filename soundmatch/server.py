"""SoundMatch web server.

    uvicorn soundmatch.server:app --port 8000
"""
from __future__ import annotations

import os
import shutil
import tempfile
import threading
from contextlib import asynccontextmanager, contextmanager
from functools import lru_cache

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import ROOT, calibration, deep, deezer
from .analyzer import analyze_file
from .catalog import load_catalog
from .recommender import Recommender, RecommendOptions, profile

WEB = ROOT / "web"
MAX_UPLOAD = 40 * 1024 * 1024
DEEP_ENABLED = os.environ.get("SOUNDMATCH_DEEP", "1") != "0" and deep.available()

# Audio analysis and deep listening are CPU-heavy: run a few at a time and
# tell other callers to retry rather than letting requests pile up.
HEAVY_SLOTS = threading.BoundedSemaphore(int(os.environ.get("SOUNDMATCH_HEAVY_SLOTS", "2")))


@contextmanager
def heavy_slot():
    if not HEAVY_SLOTS.acquire(timeout=90):
        raise HTTPException(503, "SoundMatch is busy analysing other songs. Please try again in a minute.")
    try:
        yield
    finally:
        HEAVY_SLOTS.release()


@lru_cache(maxsize=1)
def engine() -> Recommender:
    return Recommender(load_catalog())


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine()  # build/load the catalog before taking requests
    yield


app = FastAPI(title="SoundMatch", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


@app.get("/api/search")
def search(q: str, limit: int = 8):
    return engine().search(q[:200], limit=max(1, min(limit, 20)))


@app.get("/api/track/{track_id}")
def track(track_id: str):
    rows = _rows([track_id])
    if not rows:
        raise HTTPException(404, "Song not found in the catalog.")
    return engine().song_info(rows[0])


class Filters(BaseModel):
    count: int = Field(10, ge=3, le=15)
    per_artist: int = Field(1, ge=1, le=3)
    include_seed_artist: bool = True
    popularity: str = Field("any", pattern="^(any|popular|hidden)$")
    allow_explicit: bool = True
    diversity: float = Field(0.25, ge=0, le=1)
    same_language: bool = True
    deep: bool = False


class RecommendRequest(Filters):
    seeds: list[str] = Field(..., min_length=1, max_length=5)
    liked: list[str] = Field(default_factory=list, max_length=50)
    disliked: list[str] = Field(default_factory=list, max_length=50)
    exclude: list[str] = Field(default_factory=list, max_length=500)


def _rows(ids: list[str]) -> list[int]:
    index = _row_index()
    return [index[i] for i in ids if i in index]


@lru_cache(maxsize=1)
def _row_index() -> dict[str, int]:
    return {t: i for i, t in enumerate(engine().df["track_id"])}


def _options(req: Filters, exclude: set[str] = frozenset()) -> RecommendOptions:
    return RecommendOptions(
        count=req.count, per_artist=req.per_artist, include_seed_artist=req.include_seed_artist,
        popularity=req.popularity, allow_explicit=req.allow_explicit, diversity=req.diversity,
        same_language=req.same_language, exclude_ids=set(exclude),
    )


def _track_tuples(rows: list[int]) -> list[tuple[str, str, str]]:
    df = engine().df
    return [(df.at[r, "track_id"], df.at[r, "track_name"], df.at[r, "main_artist"]) for r in rows]


def _audio_match_fn(target: np.ndarray):
    """deep_fn comparing candidates' audio with a target embedding."""
    def fn(rows: list[int]) -> list[float]:
        info = _track_tuples(rows)
        emb = deep.embed_tracks(info)
        return [deep.similarity(target, emb[t[0]]) if t[0] in emb else np.nan for t in info]
    return fn


@app.post("/api/recommend")
def recommend(req: RecommendRequest):
    eng = engine()
    seed_rows = _rows(req.seeds)
    if not seed_rows:
        raise HTTPException(404, "Song not found in the catalog.")
    liked_rows, disliked_rows = _rows(req.liked), _rows(req.disliked)
    seeds = [eng.seed_from_row(r) for r in seed_rows]
    seeds += [eng.seed_from_row(r, weight=0.5) for r in liked_rows]
    disliked = [eng.seed_from_row(r) for r in disliked_rows]
    opts = _options(req, set(req.exclude) | set(req.liked) | set(req.disliked))

    deep_used = False
    if req.deep and DEEP_ENABLED:
        with heavy_slot():
            emb = deep.embed_tracks(_track_tuples(seed_rows + liked_rows))
            vecs = [emb[t] for t in req.seeds + req.liked if t in emb]
            weights = [1.0 if t in req.seeds else 0.5 for t in req.seeds + req.liked if t in emb]
            if vecs:
                target = np.average(np.vstack(vecs), axis=0, weights=weights)
                target /= np.linalg.norm(target) + 1e-9
                results = eng.recommend(seeds, opts, disliked=disliked, deep_fn=_audio_match_fn(target))
                deep_used = True
    if not deep_used:
        results = eng.recommend(seeds, opts, disliked=disliked)
    return {"seeds": [eng.song_info(r) for r in seed_rows], "results": results, "deep": deep_used}


@app.get("/api/media")
def media(title: str, artist: str = ""):
    hit = deezer.lookup(title[:200], (artist or "")[:200] or None)
    return hit or {}


def _analysis_response(path: str, filters: Filters, label: dict, artist: str | None = None):
    eng = engine()
    with heavy_slot():
        try:
            analysis = analyze_file(path)
        except Exception as exc:  # undecodable / silent / too short
            raise HTTPException(422, f"Could not analyse this audio: {exc}") from exc
        feats, method = calibration.features_from_analysis(analysis.raw)
        seed = eng.seed_from_features(feats, artist=artist)
        deep_fn = None
        if filters.deep and DEEP_ENABLED:
            deep_fn = _audio_match_fn(deep.embed_file(path))
        results = eng.recommend([seed], _options(filters), deep_fn=deep_fn)
    nearest_genres = seed.features.get("genres") or [
        eng.genres[i] for i in seed.genres_affinity.argsort()[::-1][:3]]
    return {
        "seed": {**label, "profile": profile(feats), "genres": nearest_genres, "analysis": analysis.report,
                 "estimate_method": method},
        "results": results,
        "deep": deep_fn is not None,
    }


@app.post("/api/analyze/upload")
def analyze_upload(file: UploadFile = File(...), count: int = Form(10), deep_listen: bool = Form(False)):
    filters = Filters(count=max(3, min(15, count)), deep=deep_listen, same_language=False)
    suffix = os.path.splitext(file.filename or "")[1][:8] or ".audio"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        size = 0
        while chunk := file.file.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD:
                tmp.close()
                os.unlink(tmp.name)
                raise HTTPException(413, "File too large (40 MB max).")
            tmp.write(chunk)
    try:
        return _analysis_response(tmp.name, filters, {"title": file.filename, "artists": "Uploaded audio"})
    finally:
        os.unlink(tmp.name)


class PreviewRequest(Filters):
    title: str = Field(..., min_length=1, max_length=200)
    artist: str = Field("", max_length=200)


@app.post("/api/analyze/by-name")
def analyze_by_name(req: PreviewRequest):
    """For songs outside the catalog: analyse their 30 s preview audio."""
    hit = deezer.lookup(req.title, req.artist or None)
    if not hit:
        raise HTTPException(404, "Couldn't find audio for that song. Try uploading the file instead.")
    path = deezer.download_preview(hit["preview"])
    try:
        return _analysis_response(path, req, {
            "title": hit["title"], "artists": hit["artist"], "cover": hit["cover"], "preview": hit["preview"],
        }, artist=hit["artist"])
    finally:
        os.unlink(path)


class VibeRequest(Filters):
    text: str = Field(..., min_length=3, max_length=300)
    exclude: list[str] = Field(default_factory=list, max_length=500)


@app.post("/api/vibe")
def vibe_search(req: VibeRequest):
    """Find songs from a description of a vibe."""
    if not DEEP_ENABLED:
        raise HTTPException(501, "Vibe search needs the deep-listening model (pip install -r requirements-deep.txt).")
    from . import vibe

    eng = engine()
    with heavy_slot():
        seed, readable, q = vibe.interpret(req.text, eng)
        opts = _options(req, set(req.exclude))
        results = eng.recommend([seed], opts, deep_fn=vibe.text_match_fn(eng, q), deep_weight=0.3)
    return {"interpretation": readable, "results": results, "deep": True}


@app.get("/api/about")
def about():
    eng = engine()
    return {
        "catalog_size": len(eng.df),
        "genres": len(eng.genres),
        "calibration": calibration.report(),
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "deep_listening": DEEP_ENABLED,
    }
