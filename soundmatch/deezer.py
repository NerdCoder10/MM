"""Finds a song's 30-second preview and cover art through Deezer's public API.

Used for: cover art and audio previews on the website, and fetching audio
to analyse songs that are not in the catalog.
"""
from __future__ import annotations

import json
import tempfile
import urllib.parse
import urllib.request
import time

from .catalog import base_title, normalize

API = "https://api.deezer.com/search"
UA = {"User-Agent": "SoundMatch/1.0"}


def _get_json(url: str, timeout: float = 8.0) -> dict:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def _matches(hit: dict, title: str, artist: str | None) -> bool:
    t_ok = base_title(hit.get("title", "")) == base_title(title) or (
        base_title(title) in normalize(hit.get("title", ""))
    )
    if not artist:
        return t_ok
    a = normalize(artist)
    h = normalize(hit.get("artist", {}).get("name", ""))
    return t_ok and (a == h or a in h or h in a)


# Preview URLs are signed and expire after a while, so cache results briefly.
_CACHE: dict[tuple, tuple[float, dict | None]] = {}
_TTL = 20 * 60


def lookup(title: str, artist: str | None = None) -> dict | None:
    """Return {title, artist, preview, cover, link} for the best match, or None."""
    key = (title, artist)
    hit = _CACHE.get(key)
    if hit and time.time() - hit[0] < _TTL:
        return hit[1]
    result = _lookup(title, artist)
    if len(_CACHE) > 5000:
        _CACHE.clear()
    _CACHE[key] = (time.time(), result)
    return result


def _lookup(title: str, artist: str | None) -> dict | None:
    queries = []
    if artist:
        queries.append(f'artist:"{artist}" track:"{base_title(title) or title}"')
        queries.append(f"{artist} {title}")
    else:
        queries.append(title)
    for q in queries:
        try:
            data = _get_json(f"{API}?{urllib.parse.urlencode({'q': q, 'limit': 10})}")
        except Exception:
            return None
        hits = data.get("data", [])
        for hit in hits:
            if hit.get("preview") and _matches(hit, title, artist):
                return _pack(hit)
        if not artist and hits and hits[0].get("preview"):
            return _pack(hits[0])
    return None


def _pack(hit: dict) -> dict:
    return {
        "title": hit.get("title"),
        "artist": hit.get("artist", {}).get("name"),
        "preview": hit.get("preview"),
        "cover": hit.get("album", {}).get("cover_medium"),
        "link": hit.get("link"),
    }


def download_preview(url: str) -> str:
    """Download a preview mp3 to a temporary file and return its path."""
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = resp.read()
    tmp = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
    tmp.write(data)
    tmp.close()
    return tmp.name
