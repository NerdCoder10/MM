"""Current hits for Identify.

The catalog stops at the songs it was built from, but people mostly try to
identify what is playing now. Deezer publishes charts: the worldwide chart,
one per genre, and "Deezer Charts" playlists for each country (the current
top 100, and each recent year's). Their songs are fingerprinted like the
catalog, and the server refreshes them once a day (see refresh_loop).
"""
from __future__ import annotations

import json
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


def refresh(workers: int = 4, log=print, pack: bool = False) -> dict:
    """Fingerprint chart songs that aren't indexed yet, and pack them to disk
    once enough are held in memory."""
    from . import identify

    t0 = time.time()
    ids = chart_ids()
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
