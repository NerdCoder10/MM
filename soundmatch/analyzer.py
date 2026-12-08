"""Deep audio analysis of a song from its raw audio.

`analyze_file(path)` decodes any audio format that ffmpeg/libsndfile can
read and measures:

  rhythm  - tempo (BPM), beat strength, beat regularity, pulse clarity,
            onset density, estimated meter (3/4 vs 4/4), groove (swing)
  pitch   - musical key and mode (Krumhansl-Schmuckler on the chroma),
            key confidence, melody pitch (median note, range in semitones)
  voice   - vocal presence (foreground/background separation in the voice
            band), voiced-pitch fraction, speech-likeness
  tone    - timbre (MFCCs), brightness (spectral centroid), noisiness
            (flatness), spectral contrast, harmonic vs percussive balance
  energy  - loudness (dBFS), dynamic range, intensity over time

The raw measurements are returned in `AudioAnalysis.raw` (a flat dict of
floats, used by the calibration model) and grouped for display in
`AudioAnalysis.report`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.stats

SR = 22050
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Krumhansl-Kessler key profiles.
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


@dataclass
class AudioAnalysis:
    raw: dict[str, float]
    report: dict[str, dict] = field(default_factory=dict)


def _lazy_librosa():
    import librosa  # imported lazily: it is slow to import

    return librosa


def load_audio(path: str, max_seconds: float = 120.0) -> np.ndarray:
    """Load mono audio. Long files are analysed from a window in the middle,
    which avoids quiet intros and fade-outs."""
    librosa = _lazy_librosa()
    total = librosa.get_duration(path=path)
    offset = 0.0
    if total > max_seconds:
        offset = max(0.0, (total - max_seconds) / 2)
    y, _ = librosa.load(path, sr=SR, mono=True, offset=offset, duration=max_seconds)
    if y.size < SR * 3:
        raise ValueError("Audio is too short to analyse (need at least 3 seconds).")
    peak = np.max(np.abs(y))
    if peak < 1e-4:
        raise ValueError("Audio is silent.")
    return y.astype(np.float32)


def estimate_key(chroma_mean: np.ndarray) -> tuple[int, int, float]:
    """Return (pitch class 0-11, mode 1=major/0=minor, confidence 0-1)."""
    best = (0, 1, -2.0)
    scores = []
    for tonic in range(12):
        for mode, profile in ((1, _MAJOR), (0, _MINOR)):
            r = np.corrcoef(chroma_mean, np.roll(profile, tonic))[0, 1]
            scores.append(r)
            if r > best[2]:
                best = (tonic, mode, r)
    scores = np.sort(np.array(scores))[::-1]
    confidence = float(np.clip((scores[0] - scores[1]) * 4 + scores[0] * 0.5, 0, 1))
    return best[0], best[1], confidence


def _nn_median(S: np.ndarray, width: int, rows: np.ndarray) -> np.ndarray:
    """librosa.decompose.nn_filter(S, aggregate=np.median, metric="cosine",
    width=width)[rows], computed with matrix products instead of a sparse
    graph: same result, several times faster.

    Like librosa: take each frame's k + 2*width most similar frames, drop
    those closer than `width` in time, keep at most k (lowest indices first).
    """
    t = S.shape[1]
    k = int(2 * np.ceil(np.sqrt(t - 2 * width + 1)))
    m = min(t - 1, k + 2 * width)
    F = S / np.maximum(np.linalg.norm(S, axis=0, keepdims=True), 1e-12)
    sim = F.T @ F
    np.fill_diagonal(sim, -np.inf)
    cand = np.argpartition(-sim, m - 1, axis=1)[:, :m]
    cand.sort(axis=1)
    far = np.abs(cand - np.arange(t)[:, None]) >= width
    keep = far & (np.cumsum(far, axis=1) <= k)
    counts = keep.sum(axis=1)
    sub = S[rows]
    out = np.empty((sub.shape[0], t), dtype=S.dtype)
    for c in np.unique(counts):  # frames with the same number of neighbours
        r = np.where(counts == c)[0]
        if c == 0:
            out[:, r] = sub[:, r]
        else:
            out[:, r] = np.median(sub[:, cand[r][keep[r]].reshape(len(r), c)], axis=2)
    return out


def analyze_signal(y: np.ndarray, sr: int = SR) -> AudioAnalysis:
    librosa = _lazy_librosa()
    duration = len(y) / sr
    hop = 512

    stft = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop))
    power = stft ** 2
    harmonic, percussive = librosa.decompose.hpss(stft)
    y_harm = librosa.istft(harmonic, hop_length=hop, length=len(y))

    # ---------------------------------------------------------------- rhythm
    onset_env = librosa.onset.onset_strength(S=librosa.amplitude_to_db(stft), sr=sr, hop_length=hop)
    tempo_beat, beats = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, hop_length=hop)
    tempo_beat = float(np.atleast_1d(tempo_beat)[0])
    # The beat tracker's default prior pulls estimates towards 120 BPM. A
    # flat prior over 40-220 BPM agreed with the catalog's tempos for 85% of
    # 160 test previews, against 69%. (tempo_beat is kept: the calibration
    # models were trained on it.)
    tempo = float(librosa.feature.tempo(onset_envelope=onset_env, sr=sr, hop_length=hop,
                                        prior=scipy.stats.uniform(40, 180))[0])
    beat_times = librosa.frames_to_time(beats, sr=sr, hop_length=hop)
    ibi = np.diff(beat_times)
    beat_regularity = float(1 - np.clip(np.std(ibi) / np.mean(ibi), 0, 1)) if len(ibi) > 2 else 0.0
    beat_strength = float(np.mean(onset_env[beats]) / (np.mean(onset_env) + 1e-9)) if len(beats) else 0.0

    ac = librosa.autocorrelate(onset_env - onset_env.mean())
    ac = ac / (ac[0] + 1e-9)
    min_lag = int(0.25 * sr / hop)  # ignore lags shorter than 250 ms
    max_lag = min(len(ac) - 1, int(2.0 * sr / hop))
    pulse_clarity = float(np.max(ac[min_lag:max_lag])) if max_lag > min_lag else 0.0

    onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, hop_length=hop)
    onset_rate = len(onsets) / duration

    # Meter: compare autocorrelation at 3 and 4 beats.
    meter = 4
    if len(ibi) > 4:
        beat_lag = int(round(np.median(ibi) * sr / hop))
        a3 = ac[min(3 * beat_lag, len(ac) - 1)]
        a4 = ac[min(4 * beat_lag, len(ac) - 1)]
        meter = 3 if a3 > a4 * 1.15 else 4

    # Swing: ratio of onset strength at off-beat 2/3 position vs. 1/2.
    swing = 0.0
    if len(beats) > 4:
        b = beats[:-1]
        step = np.diff(beats)
        half = onset_env[np.clip(b + step // 2, 0, len(onset_env) - 1)].mean()
        third = onset_env[np.clip(b + (2 * step) // 3, 0, len(onset_env) - 1)].mean()
        swing = float(np.clip((third - half) / (third + half + 1e-9), -1, 1))

    # ----------------------------------------------------------------- pitch
    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr, hop_length=hop)
    chroma_mean = chroma.mean(axis=1)
    key, mode, key_conf = estimate_key(chroma_mean)
    chroma_norm = chroma_mean / (chroma_mean.sum() + 1e-9)
    tonal_entropy = float(-(chroma_norm * np.log2(chroma_norm + 1e-12)).sum() / np.log2(12))

    # Melody pitch with pYIN. G2..C6 covers the singing range and skips most bass.
    f0, voiced_flag, voiced_prob = librosa.pyin(
        y_harm, fmin=librosa.note_to_hz("G2"), fmax=librosa.note_to_hz("C6"),
        sr=sr, frame_length=2048, hop_length=1024,
    )
    voiced_fraction = float(np.mean(voiced_flag)) if voiced_flag is not None else 0.0
    f0v = f0[voiced_flag] if voiced_flag is not None else np.array([])
    if f0v.size > 10:
        midi = librosa.hz_to_midi(f0v)
        pitch_median = float(np.median(midi))
        pitch_range = float(np.percentile(midi, 95) - np.percentile(midi, 5))
        # Share of consecutive voiced frames that stay within half a semitone:
        # high for sustained singing/instruments, low for rap or glides.
        pitch_steadiness = float(np.mean(np.abs(np.diff(midi)) < 0.5))
    else:
        pitch_median, pitch_range, pitch_steadiness = 0.0, 0.0, 0.0

    # ----------------------------------------------------------------- voice
    # REPET-SIM style separation: repeating background vs. varying foreground.
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    band = (freqs >= 250) & (freqs <= 4000)
    width = int(librosa.time_to_frames(2, sr=sr, hop_length=hop))
    if stft.shape[1] > 2 * width + 2:
        s_filter = np.minimum(stft[band], _nn_median(stft, width, band))
        mask_fg = librosa.util.softmask(stft[band] - s_filter, 10 * s_filter, power=2)
        fg_band = (mask_fg * power[band]).sum()
    else:  # too short to find repetitions
        fg_band = 0.0
    vocal_presence = float(fg_band / (power[band].sum() + 1e-9))

    # ------------------------------------------------------------- timbre/tone
    mel = librosa.feature.melspectrogram(S=power, sr=sr)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=13)
    centroid = librosa.feature.spectral_centroid(S=stft, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(S=stft, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(S=stft, sr=sr)[0]
    flatness = librosa.feature.spectral_flatness(S=stft)[0]
    contrast = librosa.feature.spectral_contrast(S=stft, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y, hop_length=hop)[0]
    flux = np.sqrt(np.mean(np.diff(stft, axis=1).clip(min=0) ** 2, axis=0))
    h_energy = float((harmonic ** 2).sum())
    p_energy = float((percussive ** 2).sum())
    harmonic_ratio = h_energy / (h_energy + p_energy + 1e-9)
    low = freqs < 150
    bass_ratio = float(power[low].sum() / (power.sum() + 1e-9))

    # --------------------------------------------------------- loudness/energy
    rms = librosa.feature.rms(S=stft, frame_length=2048)[0]
    rms_db = 20 * np.log10(rms + 1e-9)
    loudness_db = float(20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-9))
    active = rms_db[rms_db > rms_db.max() - 60]
    dynamic_range = float(np.percentile(active, 95) - np.percentile(active, 10))
    # Energy over time, in 8 sections: shows build-ups and drops.
    sections = np.array_split(rms, 8)
    energy_curve = [float(s.mean()) for s in sections]
    peak_curve = max(energy_curve) + 1e-9
    energy_curve = [round(v / peak_curve, 3) for v in energy_curve]

    raw: dict[str, float] = {
        "tempo": tempo,
        "tempo_beat": tempo_beat,
        "beat_strength": beat_strength,
        "beat_regularity": beat_regularity,
        "pulse_clarity": pulse_clarity,
        "onset_rate": onset_rate,
        "meter": float(meter),
        "swing": swing,
        "key": float(key),
        "mode": float(mode),
        "key_confidence": key_conf,
        "tonal_entropy": tonal_entropy,
        "voiced_fraction": voiced_fraction,
        "voiced_prob_mean": float(np.nanmean(voiced_prob)) if voiced_prob is not None else 0.0,
        "pitch_median": pitch_median,
        "pitch_range": pitch_range,
        "pitch_steadiness": pitch_steadiness,
        "vocal_presence": vocal_presence,
        "centroid_mean": float(centroid.mean()),
        "centroid_std": float(centroid.std()),
        "bandwidth_mean": float(bandwidth.mean()),
        "rolloff_mean": float(rolloff.mean()),
        "flatness_mean": float(flatness.mean()),
        "flatness_std": float(flatness.std()),
        "zcr_mean": float(zcr.mean()),
        "zcr_std": float(zcr.std()),
        "flux_mean": float(flux.mean()),
        "flux_std": float(flux.std()),
        "harmonic_ratio": harmonic_ratio,
        "bass_ratio": bass_ratio,
        "loudness_db": loudness_db,
        "rms_mean": float(rms.mean()),
        "rms_std": float(rms.std()),
        "dynamic_range": dynamic_range,
        "duration": duration,
    }
    for i in range(13):
        raw[f"mfcc{i}_mean"] = float(mfcc[i].mean())
        raw[f"mfcc{i}_std"] = float(mfcc[i].std())
    for i in range(contrast.shape[0]):
        raw[f"contrast{i}"] = float(contrast[i].mean())
    for i in range(12):
        raw[f"chroma{i}"] = float(chroma_norm[i])

    report = {
        "rhythm": {
            "tempo_bpm": round(tempo, 1),
            "meter": f"{meter}/4",
            "beat_strength": round(beat_strength, 2),
            "beat_regularity": round(beat_regularity, 2),
            "pulse_clarity": round(pulse_clarity, 2),
            "onsets_per_second": round(onset_rate, 2),
            "swing": round(swing, 2),
        },
        "pitch": {
            "key": f"{NOTE_NAMES[key]} {'major' if mode else 'minor'}",
            "key_confidence": round(key_conf, 2),
            "melody_center": librosa.midi_to_note(pitch_median) if pitch_median else None,
            "melody_range_semitones": round(pitch_range, 1),
            "pitch_steadiness": round(pitch_steadiness, 2),
            "tonal_complexity": round(tonal_entropy, 2),
        },
        "voice": {
            "vocal_presence": round(vocal_presence, 2),
            "voiced_fraction": round(voiced_fraction, 2),
        },
        "tone": {
            "brightness_hz": round(float(centroid.mean())),
            "noisiness": round(float(flatness.mean()), 3),
            "harmonic_vs_percussive": round(harmonic_ratio, 2),
            "bass_weight": round(bass_ratio, 3),
        },
        "energy": {
            "loudness_dbfs": round(loudness_db, 1),
            "dynamic_range_db": round(dynamic_range, 1),
            "energy_curve": energy_curve,
        },
    }
    return AudioAnalysis(raw=raw, report=report)


def analyze_file(path: str, max_seconds: float = 120.0) -> AudioAnalysis:
    return analyze_signal(load_audio(path, max_seconds=max_seconds))
