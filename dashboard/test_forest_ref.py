"""test_forest.mjs 가 비교할 파이썬 모델 판정을 만든다 (test.csv 800행 + 리플레이 CSV + train.csv 일부)."""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

from src.config import FEATURE_COLUMNS, TEST_CSV, TRAIN_CSV  # noqa: E402
from src.model_rf import predict_frame  # noqa: E402

MODEL = REPO / "outputs" / "model_leaf1.joblib"
b = joblib.load(MODEL)
sets = {
    "test.csv": pd.read_csv(TEST_CSV),
    "리플레이 CSV": pd.read_csv(HERE / "replay_data" / "test_timeseries_score.csv"),
    "train.csv 2000행": pd.read_csv(TRAIN_CSV).sample(2000, random_state=0).reset_index(drop=True),
}
out = {}
for name, df in sets.items():
    p = predict_frame(b["fault_model"], b["severity_model"], df[FEATURE_COLUMNS])
    out[name] = {"rows": [
        {"x": [float(v) for v in df.loc[i, FEATURE_COLUMNS]], "label": str(p["label"][i]), "sl": int(p["sl"][i]),
         "fp": {c: float(p["fault_proba"][i, j]) for j, c in enumerate(p["fault_classes"])}}
        for i in range(len(df))]}
(HERE / "test_forest_ref.json").write_text(json.dumps(out), encoding="utf-8")
print("저장: test_forest_ref.json", {k: len(v["rows"]) for k, v in out.items()})
