"""Finds a song's 30-second preview and cover art through Deezer's public API.

Used for: cover art and audio previews on the website, and fetching audio
to analyse songs that are not in the catalog.
"""
from __future__ import annotations

import json
import tempfile
import threading
import time
import urllib.parse
import urllib.request

from .catalog import base_title, normalize

API = "https://api.deezer.com/search"
TRACK_API = "https://api.deezer.com/track/"
UA = {"User-Agent": "SoundMatch/1.0"}
COVER_URL = "https://cdn-images.dzcdn.net/images/cover/{md5}/250x250-000000-80-0-0.jpg"


class _RateLimiter:
    """Deezer allows about 50 API requests per 5 seconds per client."""

    def __init__(self, per_second: float):
        self.interval = 1.0 / per_second
        self.next = 0.0
        self.lock = threading.Lock()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            delay = self.next - now
            self.next = max(now, self.next) + self.interval
        if delay > 0:
            time.sleep(delay)


_limiter = _RateLimiter(9.0)


def _get_json(url: str, timeout: float = 8.0) -> dict:
    for attempt in range(4):
        _limiter.wait()
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.load(resp)
        err = data.get("error") if isinstance(data, dict) else None
        if err and err.get("code") == 4:  # quota exceeded: back off and retry
            time.sleep(2.0 * (attempt + 1))
            continue
        return data
    return {}


def cover_url(md5: str | None) -> str | None:
    return COVER_URL.format(md5=md5) if md5 else None


_PREVIEWS: dict[int, tuple[float, str | None]] = {}


def preview_for(deezer_id: int) -> str | None:
    """A fresh (signed, expiring) preview URL for a known Deezer track."""
    hit = _PREVIEWS.get(deezer_id)
    if hit and time.time() - hit[0] < _TTL:
        return hit[1]
    try:
        url = _get_json(f"{TRACK_API}{int(deezer_id)}").get("preview") or None
    except Exception:
        return None
    if len(_PREVIEWS) > 5000:
        _PREVIEWS.clear()
    _PREVIEWS[deezer_id] = (time.time(), url)
    return url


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
        "id": hit.get("id"),
        "md5_image": hit.get("album", {}).get("md5_image"),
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
