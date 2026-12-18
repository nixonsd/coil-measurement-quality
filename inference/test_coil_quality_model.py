"""Predictions of the coil quality model for chosen placements of CoilEffWorkFile.xlsx.

    python test_coil_quality_model.py              # default placements
    python test_coil_quality_model.py 0 5 33 87    # chosen objId
    python test_coil_quality_model.py 0 5 --train  # the saved model as is

By default the saved model is refitted (same parameters) on all stones except the chosen ones, so
the predictions are for stones it has not seen. The saved kNN reproduces its training rows exactly,
so --train shows the true values and checks only that the model loads.

For every coil of a placement: real quality (ConvValue / TargetValue) and the prediction; for the
placement: the largest measurement corrected by the prediction of its coil (rule of the data author,
not corrected below THRESHOLD) against TargetValue, the same stone at the coil centre.

Run from inference/.
"""

import sys

import numpy as np
import pandas as pd
from sklearn.base import clone

import coil_quality_model as cq

DATA = "../data/CoilEffWorkFile.xlsx"
MODEL = "../models/coil_quality.joblib"
DEFAULT = [0, 1, 3, 4, 33, 87]  # single placements and repeated placements of one stone

args = [a for a in sys.argv[1:] if a != "--train"]
train_mode = "--train" in sys.argv
ids = [int(a) for a in args] or DEFAULT

df = pd.read_excel(DATA)
df["CoilEffectivness"] = df.PhysicalDiff  # PhysicalDiff is a copy of CoilEffectivness
df["Quality"] = df.ConvValue / df.TargetValue
assert cq.init_model(MODEL)

sel = df.objId.isin(ids)
X = df[list(cq.FEATURE_ORDER)].values
if train_mode:
    pred = cq._model.predict(X[sel])
    print("Saved model as is (these rows are its training data).\n")
else:
    stones = df.TargetValue[sel].unique()
    train = ~df.TargetValue.isin(stones)
    model = clone(cq._model).fit(X[train], df.Quality[train])
    pred = model.predict(X[sel])
    print(f"Model refitted without the chosen stones ({train.sum()} of {len(df)} rows).\n")

d = df[sel].assign(pred=np.clip(pred, cq.P_MIN, cq.P_MAX))
for oid, s in d.groupby("objId"):
    T = s.TargetValue.iloc[0]
    n = df[df.TargetValue == T].objId.nunique()
    print(f"objId {oid}: TargetValue {T:g} (stone placed {n} time(s))")
    print("  coil    CE    UCA    UOA   ConvValue  quality  pred")
    for _, r in s.iterrows():
        print(f"  {r.SensorId:4d} {r.CoilEffectivness:5.2f} {r.UsedCoilArea:6.3f} {r.UsedObjArea:6.3f}"
              f" {r.ConvValue:10.2f} {r.Quality:8.3f} {r.pred:5.3f}")
    i = s.ConvValue.idxmax()
    m = s.loc[i]
    line = f"  largest: coil {m.SensorId}, {m.ConvValue:.2f} ({m.ConvValue / T - 1:+.0%} to TargetValue)"
    if m.pred >= cq.THRESHOLD:
        c = m.ConvValue / m.pred
        line += f" -> corrected {c:.2f} ({c / T - 1:+.0%})"
    else:
        line += f" -> not corrected (pred {m.pred:.2f} < {cq.THRESHOLD})"
    print(line + "\n")
