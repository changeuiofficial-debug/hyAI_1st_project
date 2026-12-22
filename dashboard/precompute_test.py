"""리플레이 모드에 넣을 '모델 시험 800개' 데이터를 미리 계산해 test_replay.json으로 저장한다.

dataset/test/test.csv (고장마다 200행, 모두 800행)를 저장소의 랜덤포레스트로 진단하고,
행마다 정답·판정·확률·센서값을 담는다. 틀린 행을 설명할 수 있도록
학습 데이터(train.csv)의 정상 행으로 운전점(TEI·TCI)별 정상 중앙값도 함께 넣는다.

실행 (저장소 폴더에서):
  uv run python dashboard/precompute_test.py
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent if (HERE.parent / "src").is_dir() else HERE.parent / "hyAI_1st_project"
sys.path.insert(0, str(REPO))

from src.config import FEATURE_COLUMNS, FEATURE_KO, MODEL_PATH, SEED, TEST_CSV, TRAIN_CSV  # noqa: E402
from src.model_rf import predict_frame  # noqa: E402

# 리플레이에 쓰는 모델: min_samples_leaf=1로 학습한 outputs/model_leaf1.joblib (없으면 기본 model.joblib)
REPLAY_MODEL = REPO / "outputs" / "model_leaf1.joblib"
if not REPLAY_MODEL.exists():
    REPLAY_MODEL = MODEL_PATH

CLASSES = ["NORMAL", "CONDENSER_FLOW", "NON_CONDENSABLES", "REFRIGERANT_LEAK"]


def op_key(tei, tci):
    return f"{int(round(tei))}/{int(round(tci))}"


def main():
    test = pd.read_csv(TEST_CSV)
    train = pd.read_csv(TRAIN_CSV)
    bundle = joblib.load(REPLAY_MODEL)
    pred = predict_frame(bundle["fault_model"], bundle["severity_model"], test)
    cls_idx = [pred["fault_classes"].index(c) for c in CLASSES]

    # 운전점별 정상 중앙값과 센서별 정상 흔들림(표준편차) — 학습 데이터만 쓴다
    normal = train[train["Label"] == "NORMAL"].copy()
    normal["key"] = [op_key(a, b) for a, b in zip(normal["TEI"], normal["TCI"])]
    normals = {k: [round(float(v), 3) for v in g[FEATURE_COLUMNS].median()] for k, g in normal.groupby("key")}
    pts = {k: tuple(map(float, k.split("/"))) for k in normals}
    spread = [round(float(v), 4) for v in (normal[FEATURE_COLUMNS] - normal.groupby("key")[FEATURE_COLUMNS].transform("median")).std()]

    def nearest(tei, tci):
        return min(pts, key=lambda k: (pts[k][0] - tei) ** 2 + (pts[k][1] - tci) ** 2)

    # 재생 순서: 실제 운전처럼 섞어서 하나씩 들어오게 한다 (고정 시드)
    order = np.random.default_rng(SEED).permutation(len(test)).tolist()

    rows, loc_ok, sl_ok = [], 0, 0
    for i, r in test.iterrows():
        label, sl = str(pred["label"][i]), int(pred["sl"][i])
        t_label, t_sl = str(r["Label"]), int(r["SL"])
        ok_loc = label == t_label
        ok_sl = ok_loc and sl == t_sl
        loc_ok += ok_loc
        sl_ok += ok_sl
        rows.append({
            "id": int(r["row_id"]),
            "t": [CLASSES.index(t_label), t_sl],
            "p": [CLASSES.index(label), sl],
            "pr": [round(float(pred["fault_proba"][i, j]), 3) for j in cls_idx],
            "sp": [[int(s), round(float(p), 3)] for s, p in pred["severity_ranking"][i]],
            "s": [round(float(r[c]), 3) for c in FEATURE_COLUMNS],
            "kw": round(float(r["kW"]), 2),
            "cop": round(float(r["COP"]), 3),
            "op": nearest(r["TEI"], r["TCI"]),
        })

    imp = pd.read_csv(REPO / "outputs" / "feature_importance_by_fault.csv", index_col=0, encoding="utf-8-sig")
    out = {
        "source": "dataset/test/test.csv",
        "model": REPLAY_MODEL.name,
        "classes": CLASSES,
        "features": FEATURE_COLUMNS,
        "featureKo": [FEATURE_KO[c] for c in FEATURE_COLUMNS],
        "importance": {c: [round(float(imp.loc[f, c]), 4) for f in FEATURE_COLUMNS] for c in CLASSES},
        "normals": normals,
        "spread": spread,
        "order": order,
        "rows": rows,
        "trainRows": len(train),
        "locAcc": round(loc_ok / len(test), 5),
        "fullAcc": round(sl_ok / len(test), 5),
    }
    dst = HERE / "test_replay.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"저장: {dst} ({dst.stat().st_size / 1024:.0f} KB) · {len(test)}행")
    print("모델:", REPLAY_MODEL.name)
    print(f"고장 종류 맞음 {loc_ok}/{len(test)} · 종류+단계 맞음 {sl_ok}/{len(test)}")
    for r in rows:
        if r["t"] != r["p"]:
            print("  틀림:", r["id"], "정답", CLASSES[r["t"][0]], r["t"][1], "→ 모델", CLASSES[r["p"][0]], r["p"][1], r["pr"])


if __name__ == "__main__":
    main()
