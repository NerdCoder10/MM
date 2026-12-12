"""Words sung in a recording, for finding the song by its lyrics.

Fingerprints only cover each song's 30 s preview. A recording from another
part of the song (a verse, the bridge) has no fingerprint to match, but its
words still say which song it is. A speech recogniser (Whisper, run locally)
writes down what it hears; Identify then looks those words up with the
lyric search.

Whisper was trained on speech, so on music it sometimes invents stock phrases
("Thank you for watching") or repeats one phrase until it runs out of room.
Both are caught here: a transcript is used only when it has enough distinct
words.
"""
from __future__ import annotations

import os
import re
import threading

import numpy as np

MODEL = os.environ.get("SOUNDMATCH_ASR_MODEL", "openai/whisper-small")  # 29% vs 18% (base); see README
ENABLED = os.environ.get("SOUNDMATCH_ASR", "1") != "0"
SR = 16000
SEPARATE = os.environ.get("SOUNDMATCH_ASR_SEPARATE", "0") == "1"  # isolate vocals first (Demucs)
MIN_WORDS = 4  # distinct words needed before a transcript is searched

# Phrases Whisper writes on music and silence that no lyric search should see.
_STOCK = re.compile(
    r"thank(s| you) (so much )?for watching|please subscribe|subscribe to|like and subscribe|"
    r"see you (in the )?next (time|video)|subtitles? (by|from)|captions? by|translated by|"
    r"amara\.org|www\.|\.com|♪|\[music\]|\(music\)|\[applause\]|"
    # The same credits and sign-offs in the other languages Whisper saw on
    # subtitled videos; a credit takes the rest of its sentence with it.
    r"(sous[- ]?titr|subt[ií]tul|untertitel|sottotitol|legenda)[^.!?\n]*|"
    r"merci d'avoir regard[ée]|gracias por (ver|mirar)|vielen dank f[üu]rs? zu(schauen|sehen)|"
    r"grazie per la visione|obrigad[oa] por assistir|продолжение следует|редактор субтитров[^.!?\n]*",
    re.I,
)

_pipe = None
_lock = threading.Lock()
_run_lock = threading.Lock()


def available() -> bool:
    if not ENABLED:
        return False
    try:
        import transformers  # noqa: F401
    except ImportError:
        return False
    return True


def _model():
    global _pipe
    with _lock:
        if _pipe is None:
            import transformers
            from transformers import pipeline

            transformers.logging.set_verbosity_error()  # per-call deprecation chatter
            pipe = pipeline("automatic-speech-recognition", model=MODEL, device="cpu")
            gc = pipe.model.generation_config
            gc.max_length = None
            gc.max_new_tokens = 64  # a 25 s clip has fewer words; stops runaway loops
            gc.no_repeat_ngram_size = 4
            gc.task = "transcribe"
            _pipe = pipe
    return _pipe


def warm() -> None:
    if available():
        try:
            transcribe(np.zeros(SR * 2, dtype=np.float32))
        except Exception:
            pass


def clean(text: str) -> str:
    """Drop stock phrases and repeated phrases; '' when too little is left."""
    text = _STOCK.sub(" ", text or "")
    words = re.findall(r"[^\W_]+(?:'[^\W_]+)?", text.lower())
    # Collapse a phrase (1-6 words) repeated back to back: "jealousy, jealousy,
    # jealousy" is one "jealousy" to a search engine.
    out: list[str] = []
    for w in words:
        out.append(w)
        for n in range(1, 7):
            if len(out) >= 2 * n and out[-n:] == out[-2 * n:-n]:
                del out[-n:]
                break
    if len(set(out)) < MIN_WORDS:
        return ""
    return " ".join(out[:40])


_sep = None


def vocals(y16: np.ndarray) -> np.ndarray:
    """The singing alone, separated from the band with Demucs (htdemucs).
    Returns the input unchanged if Demucs is not installed."""
    global _sep
    try:
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model
    except ImportError:
        return y16
    import scipy.signal

    with _lock:
        if _sep is None:
            _sep = get_model("htdemucs").eval()
    sr = _sep.samplerate
    y = scipy.signal.resample_poly(y16, sr // 100, SR // 100).astype(np.float32)
    with torch.no_grad():
        out = apply_model(_sep, torch.tensor(np.stack([y, y]))[None], split=True, overlap=0.1, progress=False)[0]
    v = out[_sep.sources.index("vocals")].mean(0).numpy()
    return scipy.signal.resample_poly(v, SR // 100, sr // 100).astype(np.float32)


def transcribe(y16: np.ndarray, separate: bool | None = None) -> str:
    """Cleaned words heard in mono 16 kHz audio ('' if none usable)."""
    if not available() or y16.size < SR:
        return ""
    if SEPARATE if separate is None else separate:
        y16 = vocals(y16)
    asr = _model()
    with _run_lock:
        out = asr(np.ascontiguousarray(y16, dtype=np.float32))
    return clean(out.get("text", ""))
