"""Check the coil quality model on new data.

    python check_new_data.py NEW_FILE.xlsx      (or .csv with ';')

The file has the columns of CoilEffWorkFile.xlsx: objId, SensorId, ConvValue, TargetValue,
UsedCoilArea, UsedObjArea and CoilEffectivness (or PhysicalDiff, its copy). One objId = one
placement; placements with the same TargetValue = one stone.

Prints: accuracy of the predicted quality, the author's rule (largest measurement corrected) against
the uncorrected largest measurement, with all coils (placements whose reference is not among the
measurements) and without the central coil, and the spread over repeated placements of one stone.
Writes the per-row predictions next to the input file.
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
# the module is in ../inference, the model in ../models (or both next to this script)
sys.path[:0] = [HERE, os.path.join(HERE, "..", "inference")]
import coil_quality_model as cq

Q_MIN = 0.3

path = sys.argv[1]
df = pd.read_csv(path, sep=";") if path.endswith(".csv") else pd.read_excel(path)
if "CoilEffectivness" not in df:
    df["CoilEffectivness"] = df["PhysicalDiff"]
model_file = next(os.path.join(d, "coil_quality.joblib") for d in (HERE, os.path.join(HERE, "..", "models"))
                  if os.path.isfile(os.path.join(d, "coil_quality.joblib")))
assert cq.init_model(model_file)

df["pred"] = [cq.predictQuality(*r) for r in df[list(cq.FEATURE_ORDER)].values]
df["Quality"] = df.ConvValue / df.TargetValue
out = os.path.splitext(path)[0] + "_coil_quality.csv"
df.to_csv(out, index=False)

w = df.Quality >= Q_MIN
e = np.log(df.Quality[w] / df.pred[w])
print(f"{len(df)} rows, {df.objId.nunique()} placements, {df.TargetValue.nunique()} stones")
print(f"Quality model, rows with Quality >= {Q_MIN} ({w.sum()}): RMSE of log(Quality/pred) {np.sqrt(np.mean(e ** 2)):.3f}, "
      f"median |log| {np.median(np.abs(e)):.3f};  all rows: RMSE {np.sqrt(np.mean((df.Quality - df.pred) ** 2)):.3f}")


def estimates(drop_central):
    rows = []
    for oid, s in df.groupby("objId"):
        if drop_central:
            s = s.drop(s.Quality.idxmax())
        elif np.isclose(s.ConvValue, s.TargetValue).any():
            continue  # the reference itself is among the measurements: "max" would match it by construction
        if len(s) == 0:
            continue
        i = s.ConvValue.idxmax()
        T = s.TargetValue.iloc[0]
        ok = s.pred[i] >= cq.THRESHOLD
        rows.append({"stone": T, "ok": ok, "max": np.log(s.ConvValue[i] / T),
                     "corrected": np.log(s.ConvValue[i] / s.pred[i] / T)})
    return pd.DataFrame(rows)


def within_sd(v, g):
    k = v.groupby(g).transform("mean")
    n = g.map(g.value_counts())
    m = n >= 2
    return np.sqrt(((v - k)[m] ** 2).sum() / (m.sum() - g[m].nunique())) if m.any() else np.nan


print(f"\nLargest measurement of a placement, log(estimate / TargetValue); threshold {cq.THRESHOLD}:")
for name, drop in [("all coils", False), ("without the central coil", True)]:
    r = estimates(drop)
    a = r[r.ok]
    print(f"  {name}: {len(r)} placements, corrected {len(a)}, not corrected (prediction < threshold) {len(r) - len(a)}")
    for col in ["max", "corrected"]:
        print(f"    {col:9s} RMSE {np.sqrt(np.mean(a[col] ** 2)):.3f}  median |log| {np.median(np.abs(a[col])):.3f}  "
              f"bias {a[col].mean():+.3f}  spread over placements of one stone {within_sd(a[col], a.stone):.3f}")
print(f"\nPredictions: {out}")
