"""Find a song from words you remember from it (a line of the lyrics).

Neither the catalog nor Deezer search lyrics. YouTube does, through lyric
videos, which carry the words in their titles and descriptions. So: search
YouTube for the words plus "lyrics", read "Artist - Title" from the top video
titles, let each video vote, and resolve the winners to real songs on Deezer
(with previews). In tests a single remembered line found the right song for
English, Hindi/Punjabi and Spanish lyrics alike.
"""
from __future__ import annotations

import re
import threading
import time

from . import deezer, youtube
from .catalog import base_title, normalize

_cache: dict[str, tuple[float, list[dict]]] = {}
_lock = threading.Lock()
_TTL = 24 * 3600
_NOISE = re.compile(
    r"[\(\[\{][^\)\]\}]*[\)\]\}]"  # (Lyrics), [Official Video], {HD}
    r"|\b(official|music|lyric|lyrics|letra|video|audio|hd|4k|visualizer|remaster(ed)?|"
    r"live|explicit|clean|with)\b"
    r"|\|.*$|//.*$",
    re.I,
)
_SPLIT = re.compile(r"\s+[-–—‒:]\s+")


def split_title(video_title: str) -> tuple[str, str] | None:
    """('Queen', 'Bohemian Rhapsody') from 'Queen – Bohemian Rhapsody (Official
    Video Remastered)'. Order isn't known yet: Deezer decides later."""
    t = _NOISE.sub(" ", video_title)
    t = re.sub(r"\b(ft|feat|featuring)\.?\s.*$", "", t, flags=re.I)
    parts = [p.strip(" \"'“”‘’.,") for p in _SPLIT.split(t) if p.strip(" \"'“”‘’.,")]
    if len(parts) < 2:
        return None
    return parts[0], parts[1]


def _resolve(a: str, b: str) -> dict | None:
    """The Deezer song for an artist/title pair (either order)."""
    na, nb = normalize(a), normalize(b)
    # Compare without a leading "the": "The Black Eyed Peas" = "Black Eyed Peas".
    for hit in deezer.search_tracks(f"{a} {b}", limit=5):
        title, artist = base_title(hit["title"] or ""), normalize(hit["artist"] or "")
        artist = re.sub(r"^the ", "", artist)
        if not title or not artist:
            continue
        if ((title in nb or nb in title) and (artist in na or na in artist)) or \
           ((title in na or na in title) and (artist in nb or nb in artist)):
            return hit
    return None


def search(words: str, limit: int = 5) -> list[dict]:
    """Songs whose lyrics likely contain `words`, best first:
    [{deezer_id, title, artist, cover, votes}]. [] when unsure or offline."""
    q = " ".join(words.split())[:200]
    if len(q) < 6:
        return []
    with _lock:
        hit = _cache.get(q.lower())
        if hit and time.time() - hit[0] < _TTL:
            return hit[1][:limit]
    pairs: dict[tuple[str, str], list] = {}
    for rank, v in enumerate(youtube.search(f"{q} lyrics", limit=8)):
        sp = split_title(v["title"])
        if not sp:
            continue
        key = tuple(sorted((normalize(sp[0]), normalize(sp[1]))))
        entry = pairs.setdefault(key, [sp, 0.0])
        entry[1] += 1.0 / (1 + 0.3 * rank)  # higher results count more
    out, seen = [], {}
    for (sp, votes) in sorted(pairs.values(), key=lambda e: -e[1])[:4]:
        song = _resolve(*sp)
        if song is None:
            continue
        # Versions of one song (an "Edit", a remaster) merge into one entry.
        key = (base_title(song["title"] or ""), normalize(song["artist"] or ""))
        if key in seen:
            seen[key]["votes"] = round(seen[key]["votes"] + votes, 2)
            continue
        seen[key] = {"deezer_id": int(song["id"]), "title": song["title"], "artist": song["artist"],
                     "cover": song.get("cover"), "votes": round(votes, 2)}
        out.append(seen[key])
    out.sort(key=lambda x: -x["votes"])
    with _lock:
        _cache[q.lower()] = (time.time(), out)
    return out[:limit]
