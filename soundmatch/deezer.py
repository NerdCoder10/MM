"""Finds a song's 30-second preview and cover art through Deezer's public API.

Used for: cover art and audio previews on the website, and fetching audio
to analyse songs that are not in the catalog.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import urllib.parse
import urllib.request

from .catalog import base_title, normalize

API = "https://api.deezer.com/search"
TRACK_API = "https://api.deezer.com/track/"
ARTIST_API = "https://api.deezer.com/artist/"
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


# Several processes may share the quota (server, index builder, ...): each
# can be given a smaller share.
_limiter = _RateLimiter(float(os.environ.get("SOUNDMATCH_DEEZER_RPS", "9")))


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


def artist_related(name: str) -> dict | None:
    """Deezer's related artists for an artist (from what listeners play
    together): {"id", "name", "fans", "related": [names]}. None if not found."""
    try:
        data = _get_json(f"{API}/artist?{urllib.parse.urlencode({'q': name, 'limit': 10})}")
    except Exception:
        return None
    want = normalize(name)
    same = [a for a in data.get("data", []) if normalize(a.get("name", "")) == want]
    if not same:
        return {}  # not on Deezer under this name
    artist = max(same, key=lambda a: a.get("nb_fan", 0))
    try:
        rel = _get_json(f"{ARTIST_API}{artist['id']}/related?limit=50")
    except Exception:
        return None
    return {"id": artist["id"], "name": artist["name"], "fans": artist.get("nb_fan", 0),
            "related": [a["name"] for a in rel.get("data", [])]}


def artist_top_titles(artist_id: int, limit: int = 100) -> list[str] | None:
    """Titles of an artist's most played tracks on Deezer (None on error)."""
    try:
        data = _get_json(f"{ARTIST_API}{int(artist_id)}/top?limit={limit}")
    except Exception:
        return None
    if data.get("error"):
        return None
    return [t.get("title", "") for t in data.get("data", [])]


def search_tracks(query: str, limit: int = 8) -> list[dict]:
    """Free-text song search (for songs outside the catalog). Cached briefly."""
    key = ("search", query, limit)
    hit = _CACHE.get(key)
    if hit and time.time() - hit[0] < _TTL:
        return hit[1]
    try:
        data = _get_json(f"{API}?{urllib.parse.urlencode({'q': query, 'limit': limit * 2})}", timeout=5.0)
    except Exception:
        return []
    out, seen = [], set()
    for h in data.get("data", []):
        packed = _pack(h)
        ident = (base_title(packed["title"] or ""), normalize(packed["artist"] or ""))
        if not packed["preview"] or ident in seen:
            continue  # no audio to analyse, or another version of the same song
        seen.add(ident)
        out.append(packed)
        if len(out) >= limit:
            break
    if len(_CACHE) > 5000:
        _CACHE.clear()
    _CACHE[key] = (time.time(), out)
    return out


def track(deezer_id: int) -> dict | None:
    """One Deezer track by id, with a fresh preview link. Cached briefly."""
    key = ("track", int(deezer_id))
    hit = _CACHE.get(key)
    if hit and time.time() - hit[0] < _TTL:
        return hit[1]
    try:
        data = _get_json(f"{TRACK_API}{int(deezer_id)}")
    except Exception:
        return None  # network trouble: don't cache
    result = None if data.get("error") or not data.get("preview") else _pack(data)
    _CACHE[key] = (time.time(), result)
    return result


def _pack(hit: dict) -> dict:
    return {
        "id": hit.get("id"),
        "md5_image": hit.get("album", {}).get("md5_image"),
        "title": hit.get("title"),
        "artist": hit.get("artist", {}).get("name"),
        "preview": hit.get("preview"),
        "cover": hit.get("album", {}).get("cover_medium"),
        "link": hit.get("link"),
        "rank": hit.get("rank") or 0,  # Deezer popularity; hit songs are ~400k+
        "bpm": hit.get("bpm"),  # only from the track lookup, not search; 0 = unknown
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
