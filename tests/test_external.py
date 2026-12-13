import base64
import hashlib
import hmac
import io
import types

import numpy as np
import soundfile as sf

from soundmatch import external, identify


def test_off_unless_configured(monkeypatch):
    for k in ("SOUNDMATCH_AUDD_TOKEN", "SOUNDMATCH_ACR_HOST", "SOUNDMATCH_ACR_KEY", "SOUNDMATCH_ACR_SECRET"):
        monkeypatch.delenv(k, raising=False)
    assert not external.available() and external.recognise(np.zeros(16000)) == []
    monkeypatch.setenv("SOUNDMATCH_ACR_HOST", "identify-eu-west-1.acrcloud.com")
    monkeypatch.setenv("SOUNDMATCH_ACR_KEY", "k")
    assert external.services() == []  # the secret is missing
    monkeypatch.setenv("SOUNDMATCH_ACR_SECRET", "s")
    monkeypatch.setenv("SOUNDMATCH_AUDD_TOKEN", "t")
    assert external.services() == ["AudD", "ACRCloud"]


def test_parse_audd():
    ok = {"status": "success", "result": {"artist": "Imagine Dragons", "title": "Warriors",
                                          "deezer": {"id": 79875060}}}
    assert external.parse_audd(ok) == [{"title": "Warriors", "artists": "Imagine Dragons", "deezer_id": 79875060,
                                        "score": 1.0, "humming": False, "service": "AudD"}]
    assert external.parse_audd({"status": "success", "result": None}) == []
    assert external.parse_audd({"status": "error", "error": {"error_code": 900}}) == []


def test_parse_acrcloud_music_and_humming():
    data = {"status": {"msg": "Success", "code": 0}, "metadata": {
        "humming": [{"title": "Hum", "artists": [{"name": "H"}], "score": "0.88",
                     "external_metadata": {"deezer": {"track": {"id": "602351"}}}}],
        "music": [{"title": "Song", "artists": [{"name": "A"}, {"name": "B"}], "score": 100,
                   "external_metadata": {"deezer": {"track": {"id": "110265034"}}}}]}}
    songs = external.parse_acr(data)
    assert [s["title"] for s in songs] == ["Song", "Hum"]  # a music match before a hummed one
    assert songs[0]["artists"] == "A, B" and songs[0]["deezer_id"] == 110265034 and songs[0]["score"] == 1.0
    assert songs[1]["humming"] and songs[1]["score"] == 0.88
    assert external.parse_acr({"status": {"code": 1001, "msg": "No result"}}) == []


def test_acr_signature_follows_the_documented_string():
    sig = external.acr_signature("secret", "key", "1700000000")
    want = base64.b64encode(hmac.new(b"secret", b"POST\n/v1/identify\nkey\naudio\n1\n1700000000",
                                     hashlib.sha1).digest()).decode()
    assert sig == want


def test_wav_keeps_the_loudest_15_seconds():
    sr = external.SR
    y = np.zeros(sr * 40, np.float32)
    y[sr * 20: sr * 32] = 0.5 * np.sin(np.arange(sr * 12) * 0.1)
    clip, got = sf.read(io.BytesIO(external.wav_bytes(y)))
    assert got == sr and len(clip) == sr * external.SECONDS
    assert np.mean(np.abs(clip) > 0.1) > 0.5  # mostly the loud part


def test_service_answer_comes_first(tmp_path, monkeypatch):
    from soundmatch import deep, lyrics_heard

    idx = identify.FingerprintIndex(tmp_path / "fp", tmp_path / "cache")
    monkeypatch.setattr(identify, "_index", idx)
    monkeypatch.setattr(deep, "available", lambda: False)
    monkeypatch.setattr(lyrics_heard, "available", lambda: False)
    monkeypatch.setattr(external, "available", lambda: True)
    monkeypatch.setattr(external, "services", lambda: ["AudD"])
    monkeypatch.setattr(external, "recognise", lambda y: [
        {"title": "Whole Song", "artists": "Band", "deezer_id": 0, "score": 1.0, "humming": False, "service": "AudD"}])
    rng = np.random.default_rng(0)
    p = tmp_path / "clip.wav"
    sf.write(p, (rng.standard_normal(identify.FP_SR * 8) * 0.1).astype(np.float32), identify.FP_SR)
    res = identify.identify_recording(str(p), types.SimpleNamespace(deep_index=None, df=None), use_neural=True)
    top = res["candidates"][0]
    assert top["title"] == "Whole Song" and top["kind"] == "service" and res["found"]
    assert res["service"] == "AudD"
