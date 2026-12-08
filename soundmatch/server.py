"""SoundMatch web server.

    uvicorn soundmatch.server:app --port 8000
"""
from __future__ import annotations

import os
import shutil
import tempfile
from functools import lru_cache

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import ROOT, calibration, deezer
from .analyzer import analyze_file
from .catalog import load_catalog
from .recommender import Recommender, RecommendOptions, profile

WEB = ROOT / "web"
MAX_UPLOAD = 40 * 1024 * 1024

app = FastAPI(title="SoundMatch")
app.mount("/static", StaticFiles(directory=WEB), name="static")


@lru_cache(maxsize=1)
def engine() -> Recommender:
    return Recommender(load_catalog())


@app.on_event("startup")
def warm() -> None:
    engine()


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


@app.get("/api/search")
def search(q: str, limit: int = 8):
    return engine().search(q, limit=min(limit, 20))


class RecommendRequest(BaseModel):
    seeds: list[str] = Field(..., min_length=1, max_length=5)
    liked: list[str] = Field(default_factory=list, max_length=50)
    disliked: list[str] = Field(default_factory=list, max_length=50)
    exclude: list[str] = Field(default_factory=list, max_length=500)
    count: int = Field(10, ge=3, le=15)
    per_artist: int = Field(1, ge=1, le=3)
    include_seed_artist: bool = True
    popularity: str = Field("any", pattern="^(any|popular|hidden)$")
    allow_explicit: bool = True
    diversity: float = Field(0.25, ge=0, le=1)


def _rows(ids: list[str]) -> list[int]:
    eng = engine()
    lookup = eng.df.reset_index().set_index("track_id")["index"]
    return [int(lookup[i]) for i in ids if i in lookup.index]


def _options(req) -> RecommendOptions:
    return RecommendOptions(
        count=req.count, per_artist=req.per_artist, include_seed_artist=req.include_seed_artist,
        popularity=req.popularity, allow_explicit=req.allow_explicit, diversity=req.diversity,
        exclude_ids=set(req.exclude) | set(req.liked) | set(req.disliked),
    )


@app.post("/api/recommend")
def recommend(req: RecommendRequest):
    eng = engine()
    seed_rows = _rows(req.seeds)
    if not seed_rows:
        raise HTTPException(404, "Song not found in the catalog.")
    seeds = [eng.seed_from_row(r) for r in seed_rows]
    seeds += [eng.seed_from_row(r, weight=0.5) for r in _rows(req.liked)]
    disliked = [eng.seed_from_row(r) for r in _rows(req.disliked)]
    results = eng.recommend(seeds, _options(req), disliked=disliked)
    return {"seeds": [eng.song_info(r) for r in seed_rows], "results": results}


@app.get("/api/media")
def media(title: str, artist: str = ""):
    hit = deezer.lookup(title, artist or None)
    return hit or {}


def _analysis_response(path: str, count: int, label: dict, duration_ms: float | None = None,
                       artist: str | None = None):
    eng = engine()
    try:
        analysis = analyze_file(path)
    except Exception as exc:  # undecodable / silent / too short
        raise HTTPException(422, f"Could not analyse this audio: {exc}") from exc
    feats, method = calibration.features_from_analysis(analysis.raw, duration_ms)
    seed = eng.seed_from_features(feats, artist=artist)
    results = eng.recommend([seed], RecommendOptions(count=count))
    prof = profile(feats)
    nearest_genres = seed.features.get("genres") or [
        eng.genres[i] for i in seed.genres_affinity.argsort()[::-1][:3]]
    return {
        "seed": {**label, "profile": prof, "genres": nearest_genres, "analysis": analysis.report,
                 "estimate_method": method},
        "results": results,
    }


@app.post("/api/analyze/upload")
def analyze_upload(file: UploadFile = File(...), count: int = Form(10)):
    count = max(3, min(15, count))
    suffix = os.path.splitext(file.filename or "")[1][:8] or ".audio"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        size = 0
        while chunk := file.file.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD:
                os.unlink(tmp.name)
                raise HTTPException(413, "File too large (40 MB max).")
            tmp.write(chunk)
    try:
        return _analysis_response(tmp.name, count, {"title": file.filename, "artists": "Uploaded audio"})
    finally:
        os.unlink(tmp.name)


class PreviewRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    artist: str = Field("", max_length=200)
    count: int = Field(10, ge=3, le=15)


@app.post("/api/analyze/by-name")
def analyze_by_name(req: PreviewRequest):
    """For songs outside the catalog: analyse their 30 s preview audio."""
    hit = deezer.lookup(req.title, req.artist or None)
    if not hit:
        raise HTTPException(404, "Couldn't find audio for that song. Try uploading the file instead.")
    path = deezer.download_preview(hit["preview"])
    try:
        return _analysis_response(path, req.count, {
            "title": hit["title"], "artists": hit["artist"], "cover": hit["cover"], "preview": hit["preview"],
        }, artist=hit["artist"])
    finally:
        os.unlink(path)


@app.get("/api/about")
def about():
    eng = engine()
    return {
        "catalog_size": len(eng.df),
        "genres": len(eng.genres),
        "calibration": calibration.report(),
        "ffmpeg": shutil.which("ffmpeg") is not None,
    }
