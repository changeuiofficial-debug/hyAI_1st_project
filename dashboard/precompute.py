"""대시보드에 넣을 데이터를 미리 계산해 data.json으로 저장한다.

기준 운전점(TEI 10 °C, TCI 28 °C)의 FrostByte 행을 (고장, SL) 묶음으로 나누고,
묶음마다 센서 19개의 중앙값을 구한 뒤 저장소의 랜덤포레스트로 그 중앙값을 진단한다.
요금 계산에 쓰는 고장표·단가·시간대표는 저장소 src/cost.py 의 값을 그대로 가져온다.

실행 (저장소 폴더의 uv 환경에서):
  cd ../hyAI_1st_project
  uv run python ../dashboard/precompute.py
"""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

HERE = Path(__file__).resolve().parent
# hyAI_1st_project 안의 dashboard/ 에 있으면 바로 위가 저장소, 따로 있으면 옆 폴더가 저장소
REPO = HERE.parent if (HERE.parent / "src").is_dir() else HERE.parent / "hyAI_1st_project"
CSV = next((d / "FrostByte_2019.csv" for d in (HERE.parent, REPO, REPO.parent) if (d / "FrostByte_2019.csv").exists()), REPO.parent / "FrostByte_2019.csv")
sys.path.insert(0, str(REPO))

from src import cost  # noqa: E402
from src.config import FAULT_KO, FEATURE_COLUMNS, FEATURE_KO, MODEL_PATH  # noqa: E402
from src.model_rf import predict_frame  # noqa: E402

TEI_POINT, TCI_POINT = 10, 28
GROUPS = {
    "NORMAL": [0],
    "CONDENSER_FLOW": [1, 2, 3, 4],
    "NON_CONDENSABLES": [1, 2, 3, 4],
    "REFRIGERANT_LEAK": [1, 2],
}


def main():
    data = pd.read_csv(CSV, index_col=0)
    point = data[(data["TEI"].round() == TEI_POINT) & (data["TCI"].round() == TCI_POINT)]
    bundle = joblib.load(MODEL_PATH)
    fault_model, severity_model = bundle["fault_model"], bundle["severity_model"]

    groups = {}
    mismatches = []
    for label, stages in GROUPS.items():
        for sl in stages:
            rows = point[(point["Label"] == label) & (point["SL"] == sl)]
            if rows.empty:
                raise ValueError(f"{label} SL{sl} 행이 없습니다")
            median = rows[FEATURE_COLUMNS + ["kW", "COP"]].median()
            frame = pd.DataFrame([median[FEATURE_COLUMNS]])
            pred = predict_frame(fault_model, severity_model, frame)
            row_pred = predict_frame(fault_model, severity_model, rows.reset_index(drop=True))
            row_hit = float(
                ((row_pred["label"] == label) & (row_pred["sl"] == sl)).mean()
            )
            got_label = str(pred["label"][0])
            got_sl = int(pred["sl"][0])
            correct = got_label == label and got_sl == sl
            if not correct:
                mismatches.append(f"{label} SL{sl} → 모델: {got_label} SL{got_sl}")
            groups[f"{label}:{sl}"] = {
                "label": label,
                "sl": sl,
                "rows": int(len(rows)),
                "sensors": {k: round(float(median[k]), 3) for k in FEATURE_COLUMNS + ["kW", "COP"]},
                "diagnosis": {
                    "label": got_label,
                    "sl": got_sl,
                    "correct": correct,
                    "location": [
                        {"label": n, "p": round(float(p), 4)} for n, p in pred["fault_ranking"][0]
                    ],
                    "severity": [
                        {"sl": int(s), "p": round(float(p), 4)} for s, p in pred["severity_ranking"][0]
                    ],
                    "row_hit_rate": round(row_hit, 3),
                },
            }

    # 정상 묶음의 흔들림(표준편차). 센서가 정상에서 얼마나 벗어났는지 판단하는 눈금으로 쓴다.
    normal_rows = point[point["Label"] == "NORMAL"]
    normal_std = {
        k: round(float(normal_rows[k].std()), 4) for k in FEATURE_COLUMNS + ["kW", "COP"]
    }

    out = {
        "operating_point": {"TEI": TEI_POINT, "TCI": TCI_POINT},
        "normal_std": normal_std,
        "feature_columns": FEATURE_COLUMNS,
        "feature_ko": FEATURE_KO,
        "fault_ko": FAULT_KO,
        "groups": groups,
        "fault_table": {
            k: {str(sl): list(v) for sl, v in table.items()} for k, table in cost.FAULT_TABLE.items()
        },
        "high_load_normal_kw": cost.HIGH_LOAD_NORMAL_KW,
        "normal_kw": {"low": 10.2, "mid": 15.8, "high": 20.8},
        "price": cost.PRICE,
        "hours": cost.HOURS,
        "mismatches": mismatches,
    }
    path = HERE / "data.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"기준 운전점 행 수: {len(point)}")
    for key, g in groups.items():
        d = g["diagnosis"]
        mark = "OK " if d["correct"] else "틀림"
        print(
            f"{mark} {key:<20} 행 {g['rows']:>3}  TEO {g['sensors']['TEO']:.2f}  COP {g['sensors']['COP']:.2f}"
            f"  → {d['label']} SL{d['sl']} ({d['location'][0]['p']:.2f})  개별행 적중 {d['row_hit_rate']:.0%}"
        )
    print("틀린 묶음:", mismatches or "없음")
    print(f"저장: {path}")


if __name__ == "__main__":
    main()
