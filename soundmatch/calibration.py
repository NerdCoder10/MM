"""Maps raw audio measurements (analyzer.py) onto the catalog's descriptors.

The catalog describes songs with perceptual descriptors (energy, valence,
danceability, ...). To compare an uploaded / previewed song with the
catalog, its raw measurements are translated into the same descriptors by
regression models trained on songs whose descriptors are known
(scripts/collect_calibration.py + scripts/train_calibration.py).

If no trained model exists, hand-written estimates are used instead.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import DATA_DIR

MODEL_PATH = DATA_DIR / "calibration_model.joblib"
REPORT_PATH = DATA_DIR / "calibration_report.json"
SAMPLES_PATH = DATA_DIR / "calibration_samples.csv"
TARGETS = ["danceability", "energy", "loudness", "speechiness", "acousticness",
           "instrumentalness", "liveness", "valence"]
_BOUNDS = {"loudness": (-40.0, 2.0)}

_model = None


def train(catalog: pd.DataFrame) -> dict:
    import joblib
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import cross_val_score, KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    samples = pd.read_csv(SAMPLES_PATH).drop_duplicates("track_id")
    data = samples.merge(catalog[["track_id", *TARGETS]], on="track_id")
    feat_cols = [c for c in samples.columns if c.startswith("a_") and c not in ("a_duration",)]
    X = data[feat_cols].fillna(0).to_numpy()

    candidates = {
        "ridge": lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20))),
        "extra_trees": lambda: ExtraTreesRegressor(n_estimators=150, min_samples_leaf=3, n_jobs=-1, random_state=0),
        "gradient_boosting": lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                                                   min_samples_leaf=10, random_state=0),
    }
    cv = KFold(5, shuffle=True, random_state=0)
    models, report = {}, {"n_samples": int(len(data)), "targets": {}}
    for t in TARGETS:
        y = data[t].to_numpy()
        scores = {name: float(np.mean(cross_val_score(make(), X, y, cv=cv, scoring="r2")))
                  for name, make in candidates.items()}
        best = max(scores, key=scores.get)
        models[t] = candidates[best]().fit(X, y)
        report["targets"][t] = {"best_model": best, "cv_r2": round(scores[best], 3),
                                "all_cv_r2": {k: round(v, 3) for k, v in scores.items()}}
    joblib.dump({"features": feat_cols, "models": models}, MODEL_PATH, compress=3)
    REPORT_PATH.write_text(json.dumps(report, indent=2))
    return report


def _load():
    global _model
    if _model is None and MODEL_PATH.exists():
        import joblib

        _model = joblib.load(MODEL_PATH)
        # One song at a time: starting worker processes costs far more
        # than predicting in this one.
        for m in _model["models"].values():
            _set_single_job(m)
    return _model


def _set_single_job(obj) -> None:
    """Set n_jobs=1 on a model and any models nested inside it."""
    if hasattr(obj, "n_jobs"):
        obj.n_jobs = 1
    for _, step in getattr(obj, "steps", []):  # Pipeline
        _set_single_job(step)


def heuristic(raw: dict) -> dict:
    """Rough fallback estimates when no trained model is available."""
    sig = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
    energy = sig((raw["loudness_db"] + 14) / 3 + (raw["centroid_mean"] - 2000) / 1500 + raw["onset_rate"] / 4 - 1)
    dance = sig(3 * raw["beat_regularity"] + 2 * raw["pulse_clarity"] - 2.5
                - abs(raw["tempo"] - 118) / 40)
    acoustic = sig(-(raw["flatness_mean"] * 40) - (raw["centroid_mean"] - 1800) / 700 + 0.5 - raw["bass_ratio"] * 2)
    instr = sig(-12 * (raw["vocal_presence"] - 0.15) - 3 * (raw["voiced_fraction"] - 0.4))
    speech = float(np.clip(raw["zcr_std"] * 4 * (1 - raw["pitch_steadiness"]), 0.02, 0.9))
    valence = sig(1.5 * (raw["mode"] - 0.5) + (raw["tempo"] - 110) / 60 + (energy - 0.5) * 1.5 - 0.2)
    return {
        "danceability": float(dance), "energy": float(energy), "loudness": float(raw["loudness_db"] + 3),
        "speechiness": speech, "acousticness": float(acoustic), "instrumentalness": float(instr),
        "liveness": 0.15, "valence": float(valence),
    }


def predict(raw: dict) -> tuple[dict, str]:
    """Return (catalog-style descriptors, method used)."""
    model = _load()
    if model is None:
        est, method = heuristic(raw), "heuristic"
    else:
        # The models were trained on the beat tracker's tempo (see analyzer.py).
        inputs = {**raw, "tempo": raw.get("tempo_beat", raw.get("tempo", 0.0))}
        x = np.array([[inputs.get(c[2:], 0.0) for c in model["features"]]])
        x = np.nan_to_num(x)
        est = {t: float(m.predict(x)[0]) for t, m in model["models"].items()}
        method = "calibrated"
    for t, v in est.items():
        lo, hi = _BOUNDS.get(t, (0.0, 1.0))
        est[t] = float(np.clip(v, lo, hi))
    return est, method


def report() -> dict | None:
    return json.loads(REPORT_PATH.read_text()) if REPORT_PATH.exists() else None


def features_from_analysis(raw: dict, duration_ms: float | None = None) -> tuple[dict, str]:
    est, method = predict(raw)
    est.update({
        "tempo": raw["tempo"],
        "key": int(raw["key"]) if raw.get("key_confidence", 0) > 0.15 else -1,
        "mode": int(raw["mode"]),
        "time_signature": int(raw["meter"]),
        "duration_ms": duration_ms or max(raw["duration"] * 1000, 200_000),
        "popularity": None,
        "genres": [],
    })
    return est, method
