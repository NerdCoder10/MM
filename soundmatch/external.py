"""Optional full-song recognition by a commercial service.

SoundMatch's own index only has 30 s previews, so a recording from another
part of a song, or someone humming, can't be matched by fingerprint. Services
that license whole catalogs can: AudD (music) and ACRCloud (music, and
humming when the project has it). They are used only when the server owner
sets their own credentials, and only for recordings the fingerprints didn't
recognise; the recording (up to 15 s) is then sent to that service.

    SOUNDMATCH_AUDD_TOKEN=...                      # https://dashboard.audd.io
    SOUNDMATCH_ACR_HOST=identify-eu-west-1.acrcloud.com
    SOUNDMATCH_ACR_KEY=...  SOUNDMATCH_ACR_SECRET=...  # an ACRCloud project

Each returns songs as {"title", "artists", "deezer_id", "score", "humming",
"service"}, best first, or [] when nothing was recognised or the service
can't be reached.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import io
import json
import os
import time
import urllib.request
import uuid

import numpy as np

SR = 16000
SECONDS = 15  # ACRCloud: "files under about 15 seconds work better"
TIMEOUT = 8.0


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def services() -> list[str]:
    out = []
    if _env("SOUNDMATCH_AUDD_TOKEN"):
        out.append("AudD")
    if _env("SOUNDMATCH_ACR_HOST") and _env("SOUNDMATCH_ACR_KEY") and _env("SOUNDMATCH_ACR_SECRET"):
        out.append("ACRCloud")
    return out


def available() -> bool:
    return bool(services())


def wav_bytes(y16: np.ndarray) -> bytes:
    """The loudest SECONDS of a 16 kHz recording as a mono 16-bit WAV."""
    import soundfile as sf

    n = SECONDS * SR
    if len(y16) > n:  # keep the loudest stretch: most likely the music
        e = np.convolve(y16.astype(np.float64) ** 2, np.ones(SR), "valid")[::SR // 4]
        win = max(1, (n - SR) // (SR // 4))
        s = int(np.argmax(np.convolve(e, np.ones(win), "valid"))) * (SR // 4) if len(e) > win else 0
        y16 = y16[s:s + n]
    buf = io.BytesIO()
    sf.write(buf, np.clip(y16, -1, 1), SR, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _multipart(fields: dict, file_field: str, data: bytes) -> tuple[bytes, str]:
    b = uuid.uuid4().hex
    parts = []
    for k, v in fields.items():
        parts.append(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    parts.append(f'--{b}\r\nContent-Disposition: form-data; name="{file_field}"; filename="clip.wav"\r\n'
                 f"Content-Type: audio/wav\r\n\r\n".encode() + data + b"\r\n")
    parts.append(f"--{b}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={b}"


def _post(url: str, fields: dict, file_field: str, data: bytes) -> dict:
    body, ctype = _multipart(fields, file_field, data)
    req = urllib.request.Request(url, data=body, method="POST",
                                 headers={"Content-Type": ctype, "User-Agent": "SoundMatch"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def _int(v) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


# ------------------------------------------------------------------- AudD
def parse_audd(data: dict) -> list[dict]:
    if data.get("status") != "success" or not isinstance(data.get("result"), dict):
        return []
    r = data["result"]
    if not r.get("title"):
        return []
    return [{"title": r["title"], "artists": r.get("artist") or "",
             "deezer_id": _int((r.get("deezer") or {}).get("id")),
             "score": 1.0, "humming": False, "service": "AudD"}]


def audd(wav: bytes) -> list[dict]:
    return parse_audd(_post("https://api.audd.io/", {"api_token": _env("SOUNDMATCH_AUDD_TOKEN"),
                                                     "return": "deezer"}, "file", wav))


# --------------------------------------------------------------- ACRCloud
def acr_signature(secret: str, key: str, timestamp: str, data_type: str = "audio") -> str:
    to_sign = "\n".join(["POST", "/v1/identify", key, data_type, "1", timestamp])
    return base64.b64encode(hmac.new(secret.encode(), to_sign.encode(), hashlib.sha1).digest()).decode()


def parse_acr(data: dict) -> list[dict]:
    if (data.get("status") or {}).get("code") != 0:
        return []
    meta = data.get("metadata") or {}
    out = []
    for kind in ("music", "humming"):
        for m in meta.get(kind) or []:
            if not m.get("title"):
                continue
            try:
                score = float(m.get("score") or 0)
            except (TypeError, ValueError):
                score = 0.0
            if score > 1:  # music scores are 0-100, humming 0-1
                score /= 100
            ext = (m.get("external_metadata") or {}).get("deezer") or {}
            out.append({"title": m["title"], "artists": ", ".join(a.get("name", "") for a in m.get("artists") or []),
                        "deezer_id": _int((ext.get("track") or {}).get("id")),
                        "score": round(score, 2), "humming": kind == "humming", "service": "ACRCloud"})
    return sorted(out, key=lambda s: (s["humming"], -s["score"]))


def acrcloud(wav: bytes) -> list[dict]:
    key, secret = _env("SOUNDMATCH_ACR_KEY"), _env("SOUNDMATCH_ACR_SECRET")
    ts = str(int(time.time()))
    fields = {"access_key": key, "sample_bytes": str(len(wav)), "timestamp": ts,
              "signature": acr_signature(secret, key, ts), "data_type": "audio", "signature_version": "1"}
    host = _env("SOUNDMATCH_ACR_HOST").removeprefix("https://").removeprefix("http://").split("/")[0]
    return parse_acr(_post(f"https://{host}/v1/identify", fields, "sample", wav))


def recognise(y16: np.ndarray) -> list[dict]:
    """Ask each configured service in turn; the first that knows the song wins."""
    if not available():
        return []
    wav = wav_bytes(y16)
    for name in services():
        try:
            songs = audd(wav) if name == "AudD" else acrcloud(wav)
        except Exception:
            continue
        if songs:
            return songs
    return []
