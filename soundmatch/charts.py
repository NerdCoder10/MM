"""Current hits and popular artists' songs for Identify.

The catalog stops at the songs it was built from, but people mostly try to
identify what is playing now. Deezer publishes charts: the worldwide chart,
one per genre, and "Deezer Charts" playlists for each country (the current
top 100, and each recent year's). Their songs, and the top tracks of the
5,000 artists with the most fans on Deezer, are fingerprinted like the catalog, and the
server refreshes them once a day (see refresh_loop).
"""
from __future__ import annotations

import json
import os
import threading
import time

from . import DATA_DIR, deezer

CHARTS_USER = 637006841  # Deezer's "Deezer Charts" account
STATE = DATA_DIR / "charts.json"
REFRESH_EVERY = 24 * 3600
PACK_ABOVE = 1500  # songs held in memory before they are packed to disk


def _paged(url: str, limit: int = 100) -> list[dict]:
    sep = "&" if "?" in url else "?"
    out, start = [], 0
    while True:
        data = deezer._get_json(f"{url}{sep}limit={limit}&index={start}")
        items = data.get("data") or []
        out += items
        start += len(items)
        if not items or not data.get("next") or start >= data.get("total", 0):
            return out


def chart_ids() -> list[int]:
    """Deezer ids of every song on Deezer's charts right now, most important
    first (worldwide, then genres, then countries). [] when offline."""
    ids: list[int] = []
    try:
        ids += [t["id"] for t in _paged("https://api.deezer.com/chart/0/tracks")]
        for g in deezer._get_json("https://api.deezer.com/genre").get("data", []):
            if g.get("id"):
                ids += [t["id"] for t in _paged(f"https://api.deezer.com/chart/{g['id']}/tracks")]
        for p in _paged(f"https://api.deezer.com/user/{CHARTS_USER}/playlists"):
            if str(p.get("title", "")).startswith("Top "):
                ids += [t["id"] for t in _paged(f"https://api.deezer.com/playlist/{p['id']}/tracks")]
    except Exception:
        pass
    return [int(i) for i in dict.fromkeys(ids) if i]


TOP_ARTISTS = int(os.environ.get("SOUNDMATCH_CHART_ARTISTS", "5000"))  # artists with the most fans
TRACKS_PER_ARTIST = 25
ARTISTS = DATA_DIR / "popular_artists.json"
ARTISTS_EVERY = 7 * 24 * 3600
# Measured on 1,236 popular Deezer songs (rank 500,000+): the catalog and
# charts covered 34%, the top 25 tracks of 2,000 artists from the catalog's
# related-artists list 51%. Most songs still missing were by artists that list
# never had (Muse, Kanye West, ROSALIA...): it only knew artists related to
# catalog songs. Deezer's own related-artists links, crawled two steps out
# from the charts and genres, rank them properly; in a sample of missed songs,
# 63% of their artists were in that crawl's top 5,000 by fans, and 71% of
# those songs were in their artist's top 25.


def _crawl_artists(seeds: list[int], known: dict[int, dict], depth: int = 2,
                   breadth: int = 8000, workers: int = 8) -> dict[int, dict]:
    from concurrent.futures import ThreadPoolExecutor

    def related(i: int) -> list[dict]:
        try:
            return deezer._get_json(f"https://api.deezer.com/artist/{i}/related?limit=50").get("data", [])
        except Exception:
            return []

    frontier, seen = list(dict.fromkeys(seeds)), set()
    for _ in range(depth):
        todo = [i for i in frontier if i not in seen]
        seen.update(todo)
        found: list[int] = []
        with ThreadPoolExecutor(workers) as ex:
            for res in ex.map(related, todo):
                for a in res:
                    if a.get("id"):
                        known[int(a["id"])] = {"name": a.get("name", ""), "fans": int(a.get("nb_fan") or 0)}
                        found.append(int(a["id"]))
        frontier = sorted(set(found), key=lambda i: -known[i]["fans"])[:breadth]
    return known


def popular_artists(refresh: bool = False) -> dict[int, dict]:
    """Deezer artists with their fan counts, {id: {"name", "fans"}}: the
    catalog's related artists plus a crawl of Deezer's related-artists links
    from the chart and genre artists. Cached for a week."""
    from . import related

    try:
        cached = json.loads(ARTISTS.read_text())
        if not refresh and time.time() - cached.get("checked", 0) < ARTISTS_EVERY:
            return {int(k): v for k, v in cached["artists"].items()}
    except (OSError, ValueError, KeyError):
        cached = {}
    known: dict[int, dict] = {}
    try:
        for a in json.loads(related.PATH.read_text()).values():
            if a and a.get("id"):
                known[int(a["id"])] = {"name": a.get("name", ""), "fans": int(a.get("fans") or 0)}
    except (OSError, ValueError):
        pass
    seeds = sorted(known, key=lambda i: -known[i]["fans"])[:2000]
    try:
        urls = ["https://api.deezer.com/chart/0/artists?limit=100"]
        urls += [f"https://api.deezer.com/genre/{g['id']}/artists"
                 for g in deezer._get_json("https://api.deezer.com/genre").get("data", []) if g.get("id")]
        for url in urls:
            for a in deezer._get_json(url).get("data", []):
                known.setdefault(int(a["id"]), {"name": a.get("name", ""), "fans": 0})
                seeds.append(int(a["id"]))
    except Exception:
        pass
    before = len(known)
    known = _crawl_artists(seeds, known)
    if len(known) <= before and cached.get("artists"):  # offline: keep the old list
        return {int(k): v for k, v in cached["artists"].items()}
    try:
        ARTISTS.write_text(json.dumps({"checked": time.time(), "artists": known}))
    except OSError:
        pass
    return known


def artist_top_ids(n_artists: int = TOP_ARTISTS, per_artist: int = TRACKS_PER_ARTIST,
                   workers: int = 8) -> list[int]:
    """Deezer ids of the most played tracks of the artists with the most fans."""
    from concurrent.futures import ThreadPoolExecutor

    arts = popular_artists()
    top = sorted(arts, key=lambda i: -arts[i].get("fans", 0))[:n_artists]

    def tracks(aid: int) -> list[int]:
        try:
            data = deezer._get_json(f"https://api.deezer.com/artist/{aid}/top?limit={per_artist}")
        except Exception:
            return []
        return [t["id"] for t in data.get("data", []) if t.get("id")]

    with ThreadPoolExecutor(workers) as ex:
        ids = [i for res in ex.map(tracks, top) for i in res]
    return [int(i) for i in dict.fromkeys(ids)]


def refresh(workers: int = 4, log=print, pack: bool = False) -> dict:
    """Fingerprint chart songs that aren't indexed yet, and pack them to disk
    once enough are held in memory."""
    from . import identify

    t0 = time.time()
    ids = list(dict.fromkeys(chart_ids() + artist_top_ids()))
    idx = identify.index()
    todo = [d for d in ids if not idx.has(d)]
    for i in range(0, len(todo), 200):
        identify.fingerprint_many(todo[i:i + 200], workers=workers)
        log(f"charts: {min(i + 200, len(todo))}/{len(todo)} new songs fingerprinted")
    packed = 0
    if pack or len(identify.index()._extra) > PACK_ABOVE:
        packed = identify.pack_cache()
        identify.reload_index()
    state = {"checked": time.time(), "songs": len(ids), "added": len(todo), "packed": packed,
             "seconds": round(time.time() - t0)}
    try:
        STATE.write_text(json.dumps(state))
    except OSError:
        pass
    return state


def _last_checked() -> float:
    try:
        return float(json.loads(STATE.read_text()).get("checked", 0))
    except (OSError, ValueError):
        return 0.0


def refresh_loop(stop: threading.Event | None = None) -> None:
    """Background thread: refresh the charts when they are a day old."""
    stop = stop or threading.Event()
    stop.wait(60)  # let the server warm up first
    while not stop.is_set():
        if time.time() - _last_checked() >= REFRESH_EVERY:
            try:
                refresh(log=lambda *_: None)
            except Exception:
                pass
        stop.wait(3600)
