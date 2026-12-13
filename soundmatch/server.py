"""SoundMatch web server.

    uvicorn soundmatch.server:app --port 8000
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from functools import lru_cache

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import DATA_DIR, ROOT, calibration, deep, deezer, recommender
from .analyzer import analyze_file
from .catalog import load_catalog
from .index import DeepIndex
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
    eng = Recommender(load_catalog())
    if DEEP_ENABLED:
        eng.deep_index = DeepIndex(eng.df["track_id"].to_numpy())
    return eng


def deep_index() -> DeepIndex | None:
    idx = engine().deep_index
    if idx is not None:
        idx.reload()  # cheap; picks up new shards at most once a minute
    return idx


_related_state = {"checked": 0.0, "mtime": None}


def refresh_related() -> None:
    """Pick up new "fans also like" data (scripts/build_related.py) without
    a restart. Checks the file at most once a minute."""
    import time

    from . import related

    now = time.monotonic()
    if now - _related_state["checked"] < 60:
        return
    _related_state["checked"] = now
    mtime = related.PATH.stat().st_mtime if related.PATH.exists() else None
    if _related_state["mtime"] is None:
        _related_state["mtime"] = mtime  # loaded with the engine
    elif mtime != _related_state["mtime"]:
        _related_state["mtime"] = mtime
        eng = engine()
        eng.related = related.Related(eng.df)


def _warm_analyzer() -> None:
    from .analyzer import SR, analyze_signal

    t = np.arange(SR * 4) / SR
    try:
        analyze_signal((0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32))
    except Exception:
        pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine()  # build/load the catalog and deep index before taking requests
    # Warm up slow first-time work in the background: the neural model, and
    # the audio analyser's compiled code (otherwise the first analysis is slow).
    if DEEP_ENABLED:
        from . import vibe

        threading.Thread(target=lambda: (deep.warm(), vibe.warm(engine())), daemon=True).start()
    threading.Thread(target=_warm_analyzer, daemon=True).start()
    threading.Thread(target=_warm_identify, daemon=True).start()
    if os.environ.get("SOUNDMATCH_CHARTS", "1") != "0":
        from . import charts

        threading.Thread(target=charts.refresh_loop, daemon=True).start()
    yield


app = FastAPI(title="SoundMatch", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


@app.get("/api/search")
def search(q: str, limit: int = 8):
    return engine().search(q[:200], limit=max(1, min(limit, 20)))


@app.get("/api/search/outside")
def search_outside(q: str, limit: int = 5):
    """Songs that are not in the catalog, found on Deezer. Choosing one makes
    SoundMatch listen to its preview (see /api/analyze/by-name)."""
    from .catalog import base_title, normalize

    q = q.strip()[:200]
    if len(q) < 3:
        return []
    eng = engine()
    out = []
    for hit in deezer.search_tracks(q, limit=max(1, min(limit, 10)) + 3):
        title, artist = base_title(hit["title"] or ""), normalize(hit["artist"] or "")
        in_catalog = any(
            base_title(c["title"]) == title and artist in normalize(c["artists"])
            for c in eng.search(f"{hit['title']} {hit['artist']}", limit=3)
        )
        if not in_catalog:
            out.append({"deezer_id": hit["id"], "title": hit["title"], "artists": hit["artist"],
                        "cover": hit["cover"], "popular": hit.get("rank", 0) >= 400_000})
        if len(out) >= limit:
            break
    return out


@app.get("/api/track/{track_id}")
def track(track_id: str):
    if _is_external(track_id):
        ext = _external(track_id, want_deep=False)
        if ext is None:
            raise HTTPException(404, "This analysed song has expired. Search for it again.")
        return _external_info(track_id, ext)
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


def _vectors(rows: list[int]) -> dict[int, np.ndarray]:
    """Deep embeddings for catalog rows: from the index, or computed now
    (and remembered) for songs the index doesn't have yet."""
    idx = deep_index()
    out = {r: idx.vec[r] for r in rows if idx.has[r]}
    missing = [r for r in rows if r not in out and not idx.known[r]]
    if missing:
        with heavy_slot():
            emb = deep.embed_tracks(_track_tuples(missing))
        for r, t in zip(missing, _track_tuples(missing)):
            if t[0] in emb:
                idx.add(r, emb[t[0]])
                out[r] = emb[t[0]]
    return out


def _deep_all(target: np.ndarray) -> np.ndarray:
    """Sound-alike score of every catalog song vs. a target embedding."""
    idx = deep_index()
    sims = deep.similarity_array(idx.vec @ target).astype(np.float32)
    sims[~idx.has] = np.nan
    return sims


def _taste_vector(pos: list[tuple[int, float]], neg: list[int],
                  extra: list[tuple[np.ndarray, float]] = ()) -> np.ndarray | None:
    """Weighted mean of liked songs' embeddings, pushed away from disliked ones.
    `extra`: (embedding, weight) of liked songs outside the catalog."""
    vecs = _vectors([r for r, _ in pos] + neg)
    p = [(vecs[r], w) for r, w in pos if r in vecs] + list(extra)
    if not p:
        return None
    target = np.average(np.vstack([v for v, _ in p]), axis=0, weights=[w for _, w in p])
    n = [vecs[r] for r in neg if r in vecs]
    if n:
        target = target - 0.3 * np.mean(n, axis=0)
    return target / (np.linalg.norm(target) + 1e-9)


@app.post("/api/recommend")
def recommend(req: RecommendRequest):
    eng = engine()
    refresh_related()
    want_deep = req.deep and DEEP_ENABLED
    seed_rows = _rows(req.seeds)
    externals = {i: e for i in req.seeds if _is_external(i) and (e := _external(i, want_deep)) is not None}
    if not seed_rows and not externals:
        raise HTTPException(404, "Song not found in the catalog.")
    liked_rows, disliked_rows = _rows(req.liked), _rows(req.disliked)
    seeds = [eng.seed_from_row(r) for r in seed_rows]
    seeds += [_external_seed(e) for e in externals.values()]
    lw = recommender.LIKED_WEIGHT
    seeds += [eng.seed_from_row(r, weight=lw) for r in liked_rows]
    disliked = [eng.seed_from_row(r) for r in disliked_rows]
    opts = _options(req, set(req.exclude) | set(req.liked) | set(req.disliked))

    target = None
    if want_deep:
        extra = [(e["target"], 1.0) for e in externals.values() if e["target"] is not None]
        target = _taste_vector([(r, 1.0) for r in seed_rows] + [(r, lw) for r in liked_rows], disliked_rows,
                               extra=extra)
    if target is not None:
        results = eng.recommend(seeds, opts, disliked=disliked, deep_all=_deep_all(target))
    else:
        results = eng.recommend(seeds, opts, disliked=disliked)
    # Seeds in the order they were given.
    info = {eng.df.at[r, "track_id"]: eng.song_info(r) for r in seed_rows}
    info.update({i: _external_info(i, e) for i, e in externals.items()})
    return {"seeds": [info[i] for i in req.seeds if i in info], "results": results, "deep": target is not None}


@app.get("/api/preview/{track_id}")
def preview(track_id: str):
    """A fresh preview link for a catalog song (links expire after a while)."""
    rows = _rows([track_id])
    if not rows:
        raise HTTPException(404, "Song not found in the catalog.")
    idx = engine().deep_index
    if idx is not None and idx.deezer_id[rows[0]] > 0:
        url = deezer.preview_for(int(idx.deezer_id[rows[0]]))
        if url:
            return {"preview": url}
    t = _track_tuples(rows)[0]
    hit = deezer.lookup(t[1], t[2])
    return {"preview": hit.get("preview") if hit else None, "cover": hit.get("cover") if hit else None}


@app.get("/api/media")
def media(title: str, artist: str = ""):
    hit = deezer.lookup(title[:200], (artist or "")[:200] or None)
    return hit or {}


ANALYSIS_CACHE = DATA_DIR / "analysis_cache"


def _cache_file(key: str):
    return ANALYSIS_CACHE / f"{hashlib.sha1(key.encode()).hexdigest()}.json"


def _analyse(key: str, path: str | None, want_deep: bool, label: dict | None = None):
    """Listen to a song: descriptors (analyzer.py) and, in parallel, the deep
    embedding. Results are cached by `key` (Deezer id or file hash), so a song
    is only ever analysed once. Returns None if not cached and no `path`."""
    cache = _cache_file(key)
    if cache.exists():
        d = json.loads(cache.read_text())
        if d["target"] is not None or not want_deep:
            stored = d.setdefault("label", {})
            if label and any(stored.get(k) != v for k, v in label.items()):  # e.g. a fresher cover link
                if label.get("artists") != stored.get("artists"):
                    stored.pop("related", None)  # fetched for another artist
                stored.update(label)
                cache.write_text(json.dumps(d))
            return _from_cache(d)
    if path is None:
        return None
    with heavy_slot(), ThreadPoolExecutor(2) as pool:
        emb = pool.submit(deep.embed_file, path) if want_deep else None
        try:
            analysis = analyze_file(path, max_seconds=60.0)
        except Exception as exc:  # undecodable / silent / too short
            raise HTTPException(422, f"Could not analyse this audio: {exc}") from exc
        try:
            target = emb.result() if emb else None
        except Exception:
            target = None
    d = {"raw": analysis.raw, "report": analysis.report,
         "target": target.tolist() if target is not None else None, "label": label or {}}
    ANALYSIS_CACHE.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(d))
    return _from_cache(d)


def _from_cache(d: dict) -> dict:
    return {"raw": d["raw"], "report": d["report"], "label": d.get("label") or {},
            "target": np.array(d["target"], dtype=np.float32) if d.get("target") else None}


# Songs outside the catalog get ids too, so they work everywhere a catalog
# song does (blending, refining, links): "dz:<Deezer id>" or "up:<file hash>".
def _is_external(track_id: str) -> bool:
    return track_id.startswith(("dz:", "up:"))


def _cache_key(ext_id: str) -> str:
    kind, _, ident = ext_id.partition(":")
    return f"{'deezer' if kind == 'dz' else 'upload'}:{ident}"


def _external(ext_id: str, want_deep: bool) -> dict | None:
    """An analysed song outside the catalog, from the cache. Deezer songs are
    (re-)analysed if needed; uploads only exist in the cache."""
    key = _cache_key(ext_id)
    analysed = _analyse(key, None, want_deep)
    if analysed is None and ext_id.startswith("dz:") and ext_id[3:].isdigit():
        hit = deezer.track(int(ext_id[3:]))
        if hit:
            path = deezer.download_preview(hit["preview"])
            try:
                analysed = _analyse(key, path, want_deep, label=_label(hit))
            finally:
                os.unlink(path)
    if analysed is None:
        return None
    if ext_id.startswith("dz:") and ext_id[3:].isdigit():
        analysed = _with_bpm(key, analysed, int(ext_id[3:]))
    return _with_related(key, analysed)


def _remember(key: str, field: str, value):
    cache = _cache_file(key)
    if cache.exists():
        d = json.loads(cache.read_text())
        d.setdefault("label", {})[field] = value
        cache.write_text(json.dumps(d))


def _with_bpm(key: str, ext: dict, deezer_id: int) -> dict:
    """Deezer's own tempo for the song, when it has one (about a third of
    songs). In tests it always agreed with the catalog's tempo, while the
    tempo heard in a 30 s preview did 91% of the time."""
    label = ext["label"]
    if "bpm" in label:
        return ext
    hit = deezer.track(deezer_id)
    if hit is None:
        return ext  # network trouble or no preview: try again next time
    label["bpm"] = float(hit.get("bpm") or 0)
    _remember(key, "bpm", label["bpm"])
    return ext


def _with_related(key: str, ext: dict) -> dict:
    """Add the artists that fans of this song's artist also like (Deezer),
    once, and remember them with the analysis. For an artist who isn't in
    the catalog this is the best guide to genre, language and taste: in
    tests it raised genre matches for analysed songs from 23% to 73%."""
    label = ext["label"]
    if "related" in label or not label.get("artists"):
        return ext
    info = deezer.artist_related(label["artists"])
    if info is None:
        return ext  # network trouble: try again next time
    label["related"] = info.get("related", []) if info else []
    _remember(key, "related", label["related"])
    return ext


def _label(hit: dict) -> dict:
    return {"title": hit["title"], "artists": hit["artist"], "cover": hit["cover"]}


def _features(ext: dict):
    feats, method = calibration.features_from_analysis(ext["raw"])
    bpm = ext["label"].get("bpm") or 0
    if 40 <= bpm <= 250:
        feats["tempo"] = float(bpm)
    return feats, method


def _external_seed(ext: dict):
    eng = engine()
    feats, _ = _features(ext)
    artist = ext["label"].get("artists")
    if artist:
        feats["main_artist"] = artist  # so "only other artists" knows who it is
    text = " | ".join(x for x in (ext["label"].get("title"), artist) if x)
    return eng.seed_from_features(feats, artist=artist, related=ext["label"].get("related"),
                                  deep_vec=ext["target"], text=text or None)


def _external_info(ext_id: str, ext: dict) -> dict:
    eng = engine()
    feats, method = _features(ext)
    seed = _external_seed(ext)
    genres = seed.features.get("genres") or [eng.genres[i] for i in seed.genres_affinity.argsort()[::-1][:3]]
    label = ext["label"]
    return {"track_id": ext_id, "title": label.get("title") or "Analysed song",
            "artists": label.get("artists") or ("Uploaded audio" if ext_id.startswith("up:") else ""),
            "main_artist": label.get("artists") or "",
            "cover": label.get("cover"), "profile": profile(feats), "genres": genres,
            "analysis": _report(ext), "estimate_method": method, "external": True}


def _report(ext: dict) -> dict:
    bpm = ext["label"].get("bpm") or 0
    if not 40 <= bpm <= 250 or "rhythm" not in ext["report"]:
        return ext["report"]
    rhythm = {**ext["report"]["rhythm"], "tempo_bpm": round(float(bpm), 1)}
    return {**ext["report"], "rhythm": rhythm}


def _analysis_response(ext_id: str, filters: Filters):
    """Recommendations for one freshly analysed song."""
    out = recommend(RecommendRequest(seeds=[ext_id], **filters.model_dump(include=set(Filters.model_fields))))
    out["seed"] = out["seeds"][0]
    return out


def _audio_tags(path: str) -> dict:
    """Title and artist from the file's own tags (ID3 etc.), if it has them."""
    import subprocess

    try:
        out = subprocess.run(["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", path],
                             capture_output=True, timeout=10, check=False).stdout
        tags = json.loads(out or b"{}").get("format", {}).get("tags", {})
    except Exception:
        return {}
    tags = {k.lower(): str(v).strip()[:200] for k, v in tags.items()}
    return {k: tags[k] for k in ("title", "artist") if tags.get(k)}


@app.post("/api/analyze/upload")
def analyze_upload(file: UploadFile = File(...), count: int = Form(10), deep_listen: bool = Form(False),
                   artist: str = Form("", max_length=200)):
    filters = Filters(count=max(3, min(15, count)), deep=deep_listen, same_language=False)
    suffix = os.path.splitext(file.filename or "")[1][:8] or ".audio"
    digest = hashlib.sha1()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        size = 0
        while chunk := file.file.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD:
                tmp.close()
                os.unlink(tmp.name)
                raise HTTPException(413, "File too large (40 MB max).")
            digest.update(chunk)
            tmp.write(chunk)
    ext_id = f"up:{digest.hexdigest()}"
    tags = _audio_tags(tmp.name)
    # The artist guides genre, language and taste (see _with_related): from
    # the form, else from the file's tags.
    label = {"title": tags.get("title") or file.filename or "Uploaded audio",
             "artists": artist.strip() or tags.get("artist", "")}
    try:
        _analyse(_cache_key(ext_id), tmp.name, filters.deep and DEEP_ENABLED, label=label)
    finally:
        os.unlink(tmp.name)
    return _analysis_response(ext_id, filters)


class PreviewRequest(Filters):
    title: str = Field("", max_length=200)
    artist: str = Field("", max_length=200)
    deezer_id: int | None = Field(None, ge=1)  # from /api/search/outside


@app.post("/api/analyze/by-name")
def analyze_by_name(req: PreviewRequest):
    """For songs outside the catalog: analyse their 30 s preview audio."""
    if req.deezer_id:
        hit = deezer.track(req.deezer_id)
    elif req.title.strip():
        hit = deezer.lookup(req.title, req.artist or None)
    else:
        raise HTTPException(422, "Give a song title.")
    if not hit:
        raise HTTPException(404, "Couldn't find audio for that song. Try uploading the file instead.")
    want_deep = req.deep and DEEP_ENABLED
    ext_id = f"dz:{hit['id']}"
    key = _cache_key(ext_id)
    ext = _analyse(key, None, want_deep, label=_label(hit))  # cached: no download needed
    if ext is None:
        path = deezer.download_preview(hit["preview"])
        try:
            _analyse(key, path, want_deep, label=_label(hit))
        finally:
            os.unlink(path)
    return _analysis_response(ext_id, req)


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
    seed, readable, q = vibe.interpret(req.text, eng)
    opts = _options(req, set(req.exclude))
    # Genres the user named ("rap", "grunge") are a firm requirement.
    opts.min_genre = 0.7 if seed.features.get("genres_named") else 0.0
    idx = deep_index()
    if idx.has.sum() >= 1000:
        # Instant: match the words against every pre-computed song.
        # Descriptions are vaguer than a song, so the words' audio match
        # re-ranks a wider shortlist.
        results = eng.recommend([seed], opts, deep_all=vibe.text_scores_all(idx, q), deep_weight=0.35,
                                deep_pool=1500)
    else:
        # No index yet: listen to the best candidates now (slower).
        with heavy_slot():
            results = eng.recommend([seed], opts, deep_fn=vibe.text_match_fn(eng, q), deep_weight=0.3)
    return {"interpretation": readable, "results": results, "deep": True}


# ------------------------------------------------------------------ identify
def _warm_identify() -> None:
    from . import identify

    try:
        identify.index()
        identify._classifier()
        # Run the whole pipeline once on a made-up clip: the first real
        # recording otherwise waits ~6 s for the models' first run.
        rng = np.random.default_rng(0)
        t = np.arange(deep.SR * 5) / deep.SR
        y48 = (0.3 * np.sin(2 * np.pi * 330 * t) + 0.05 * rng.standard_normal(t.size)).astype(np.float32)
        import scipy.signal

        y_fp = scipy.signal.resample_poly(y48, identify.FP_SR, deep.SR).astype(np.float32)
        identify.match_audio(y_fp, None)
        if DEEP_ENABLED and deep.available():
            identify.noise_report(y48, y_fp)
            deep.embed_audio(y48)
            # The speech model for words sung: loading it takes most of a
            # minute, which the first song not found would otherwise wait.
            from . import lyrics_heard

            lyrics_heard.warm()
    except Exception:
        pass


@app.get("/identify")
def identify_page():
    return FileResponse(WEB / "identify.html")


@app.post("/api/identify")
def identify_song(file: UploadFile = File(...), hint: str = Form("", max_length=200)):
    """Recognise a song from a recording (microphone or file), even with
    background noise. Returns the noise report and the likely songs."""
    from . import identify

    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "Recording too large (40 MB max).")
    if len(data) < 1000:
        raise HTTPException(422, "That recording is empty. Try again, a little closer to the music.")
    with heavy_slot():
        try:
            out = identify.identify_recording(data, engine(), hint=hint, use_neural=DEEP_ENABLED)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    return out


@app.post("/api/identify/quick")
def identify_quick(file: UploadFile = File(...)):
    """Is the start of a recording already enough? Fingerprints only, so the
    page can stop listening as soon as the song is certain."""
    from . import identify

    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "Recording too large (40 MB max).")
    if len(data) < 1000:
        return {"sure": False, "confidence": 0.0, "seconds": 0}
    try:
        return identify.quick_check(data)
    except ValueError:
        # A partial recording that doesn't decode yet: keep listening.
        return {"sure": False, "confidence": 0.0, "seconds": 0}


@app.get("/api/identify/info")
def identify_info():
    """Which full-song recognition services this server uses, if any, so the
    page can say what it can recognise and where recordings may be sent."""
    from . import external

    services = external.services()
    return {"services": services, "humming": "ACRCloud" in services}


@app.get("/api/find")
def find_song(q: str, limit: int = 10):
    """Song search for the Identify page: the catalog and Deezer together
    (Deezer also knows new releases), duplicates merged, best first. Any mix
    of title, artist and remembered words works, and spelling slips are
    forgiven by both searches."""
    from .catalog import base_title, normalize

    q = q.strip()[:200]
    if len(q) < 2:
        return []
    limit = max(1, min(limit, 20))
    eng = engine()
    idx = eng.deep_index
    out, seen = [], {}
    from . import lyrics_search

    with ThreadPoolExecutor(3) as pool:
        dz = pool.submit(deezer.search_tracks, q, 12)
        # Three words or more may be a line of the lyrics.
        ly = pool.submit(lyrics_search.search, q, 3) if len(q.split()) >= 3 else None
        cat = eng.search(q, limit=limit)
        dz_hits = dz.result()
        ly_hits = ly.result() if ly else []
    for rank, c in enumerate(cat):
        key = (base_title(c["title"]), normalize(c["main_artist"]))
        did = int(idx.deezer_id[c["row"]]) if idx is not None and idx.deezer_id[c["row"]] > 0 else None
        seen[key] = len(out)
        out.append({"title": c["title"], "artists": c["artists"], "cover": c.get("cover"), "track_id": c["track_id"],
                    "deezer_id": did, "in_catalog": True, "score": 1.0 - rank * 0.05})
    for rank, h in enumerate(dz_hits):
        key = (base_title(h["title"] or ""), normalize(h["artist"] or ""))
        score = 0.95 - rank * 0.05 + min(h.get("rank", 0), 1_000_000) / 5_000_000
        if key in seen:
            item = out[seen[key]]
            item["score"] = max(item["score"], score) + 0.1  # both searches agree
            item["deezer_id"] = item["deezer_id"] or h["id"]
            item["cover"] = item["cover"] or h.get("cover")
            continue
        seen[key] = len(out)
        out.append({"title": h["title"], "artists": h["artist"], "cover": h.get("cover"), "track_id": f"dz:{h['id']}",
                    "deezer_id": h["id"], "in_catalog": False, "score": score})
    for h in ly_hits:
        key = (base_title(h["title"] or ""), normalize(h["artist"] or ""))
        # Several lyric videos agreeing is strong evidence: rank it first.
        score = 1.0 + min(h["votes"], 5) / 5
        if key in seen:
            item = out[seen[key]]
            item["score"] = max(item["score"], score)
            item["lyrics"] = True
            continue
        seen[key] = len(out)
        out.append({"title": h["title"], "artists": h["artist"], "cover": h.get("cover"), "track_id": f"dz:{h['deezer_id']}",
                    "deezer_id": h["deezer_id"], "in_catalog": False, "score": score, "lyrics": True})
    out.sort(key=lambda x: -x["score"])
    return out[:limit]


@app.get("/api/youtube")
def youtube_videos(q: str, limit: int = 3):
    """YouTube videos for a song, to check a match by ear and eye."""
    from . import youtube

    return youtube.search(q[:200], limit=max(1, min(limit, 5)))


@app.get("/api/deezer-preview/{deezer_id}")
def deezer_preview(deezer_id: int):
    url = deezer.preview_for(int(deezer_id))
    if not url:
        raise HTTPException(404, "No preview for that song.")
    return {"preview": url}


@app.get("/api/about")
def about():
    eng = engine()
    return {
        "catalog_size": len(eng.df),
        "genres": len(eng.genres),
        "calibration": calibration.report(),
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "deep_listening": DEEP_ENABLED,
        "deep_index_coverage": round(eng.deep_index.coverage, 4) if eng.deep_index is not None else 0,
    }
