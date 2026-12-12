"""Find a song's video on YouTube, so a listener can check a match.

Uses YouTube's public search page (no API key needed) and reads the first
video results from the data embedded in it. The page embeds the video with
youtube-nocookie.com, and only once the listener asks for it.
"""
from __future__ import annotations

import json
import re
import threading
import time
import urllib.parse
import urllib.request

SEARCH_URL = "https://www.youtube.com/results?search_query="
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36",
      "Accept-Language": "en-US,en;q=0.8"}
_TTL = 24 * 3600
_cache: dict[str, tuple[float, list[dict]]] = {}
_lock = threading.Lock()
_VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")


def _videos(data) -> list[dict]:
    """All videoRenderer entries, in page order."""
    out, stack = [], [data]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            vr = node.get("videoRenderer")
            if isinstance(vr, dict) and _VIDEO_ID.match(str(vr.get("videoId", ""))):
                title = "".join(r.get("text", "") for r in vr.get("title", {}).get("runs", []))
                channel = "".join(r.get("text", "") for r in vr.get("ownerText", {}).get("runs", []))
                length = vr.get("lengthText", {}).get("simpleText", "")
                out.append({"id": vr["videoId"], "title": title, "channel": channel, "length": length,
                            "_order": len(out)})
            else:
                stack.extend(reversed(list(node.values())))
        elif isinstance(node, list):
            stack.extend(reversed(node))
    return out


def search(query: str, limit: int = 3) -> list[dict]:
    """[{id, title, channel, length}] for a song query; [] on any trouble."""
    query = " ".join(query.split())[:200]
    if not query:
        return []
    with _lock:
        hit = _cache.get(query)
        if hit and time.time() - hit[0] < _TTL:
            return hit[1][:limit]
    try:
        req = urllib.request.Request(SEARCH_URL + urllib.parse.quote_plus(query), headers=UA)
        with urllib.request.urlopen(req, timeout=10) as resp:
            page = resp.read().decode("utf-8", "replace")
        m = re.search(r"var ytInitialData\s*=\s*(\{.*?\});\s*</script>", page, re.S)
        vids = _videos(json.loads(m.group(1))) if m else []
        if not vids:  # layout changed: fall back to bare ids
            seen = []
            for v in re.findall(r'"videoId":"([A-Za-z0-9_-]{11})"', page):
                if v not in seen:
                    seen.append(v)
            vids = [{"id": v, "title": "", "channel": "", "length": ""} for v in seen]
    except Exception:
        return []
    for v in vids:
        v.pop("_order", None)
    # Prefer the official audio/video and skip obvious non-matches (covers,
    # reactions, karaoke) unless nothing else is there.
    bad = re.compile(r"\b(reaction|karaoke|cover|tutorial|lesson|slowed|reverb|8d|nightcore)\b", re.I)
    vids = [v for v in vids if not bad.search(v["title"])] + [v for v in vids if bad.search(v["title"])]
    with _lock:
        _cache[query] = (time.time(), vids)
    return vids[:limit]
