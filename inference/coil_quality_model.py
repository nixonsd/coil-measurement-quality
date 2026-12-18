"""Standalone coil measurement quality module.

Predicts the share of a stone's signal a coil sees (MeasurePercentage = ConvValue / TargetValue,
TargetValue = the same stone at the coil centre) from the stone's position over the coil, and
corrects the largest measurement of a stone by it:

    init_model(model_path, base_dir=None) -> bool
    predictQuality(x0, x1, x2) -> float
    correctValue(convValue, x0, x1, x2) -> float or None

Arguments x0, x1, x2 in FEATURE_ORDER. The model file comes from
``notebooks/coil_quality.ipynb``: ``models/coil_quality.joblib`` (scikit-learn pipeline
StandardScaler + KNeighborsRegressor, ``joblib.dump``; needs scikit-learn 1.9.0).

Rules of the data author: only the largest measurement of a stone is corrected, measurements are
not averaged; below a predicted quality of THRESHOLD the measurement is not corrected.
"""

import os

import numpy as np

FEATURE_ORDER = ("CoilEffectivness", "UsedCoilArea", "UsedObjArea")
THRESHOLD = 0.35  # notebook THR
P_MIN, P_MAX = 0.02, 1.0  # notebook P_MIN, P_MAX: bounds of the predicted quality

_model = None


def init_model(model_path, base_dir=None):
    """Load the model file; True on success, False if missing or unreadable."""
    global _model
    try:
        full_path = os.path.join(base_dir, model_path) if base_dir else model_path
        if not os.path.isfile(full_path):
            return False
        import joblib
        _model = joblib.load(full_path)
        return True
    except Exception:
        return False


def predictQuality(x0, x1, x2):
    """Predicted share of the signal seen by the coil, in [P_MIN, 1] (CoilEffectivness, UsedCoilArea, UsedObjArea)."""
    if _model is None:
        raise RuntimeError("Model not initialized. Call init_model() first.")
    q = _model.predict(np.array([[x0, x1, x2]], dtype=np.float64))[0]
    return float(min(max(q, P_MIN), P_MAX))


def correctValue(convValue, x0, x1, x2):
    """Corrected signal of the largest measurement: convValue / predicted quality.

    Returns None if the predicted quality is below THRESHOLD (measurement not corrected).
    """
    q = predictQuality(x0, x1, x2)
    return convValue / q if q >= THRESHOLD else None


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    path = next((p for p in (os.path.join(here, "coil_quality.joblib"), os.path.join(here, "..", "models", "coil_quality.joblib"))
                 if os.path.isfile(p)), None)
    if path is None or not init_model(path):
        raise SystemExit("coil_quality.joblib not found next to this file or in ../models.")
    print("Loaded:", path)
    # objId 0 of CoilEffWorkFile.xlsx: TargetValue 23.70; the largest measurement is coil 5 (Quality 1.0)
    for conv, ce, uca, uoa in [(23.70, 0.610, 0.711, 0.923), (14.82, 0.558, 0.482, 0.626), (2.37, 0.325, 0.150, 0.195)]:
        print(f"ConvValue {conv:6.2f}  quality {predictQuality(ce, uca, uoa):.3f}  corrected {correctValue(conv, ce, uca, uoa)}")
