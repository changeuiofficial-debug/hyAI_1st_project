"""리플레이 모드에 넣을 시계열 데이터를 미리 계산해 replay.json으로 저장한다.

입력 CSV의 행마다 센서 19개(+kW, COP)를 읽고, 저장소의 랜덤포레스트로 고장 종류와 단계를 진단한다.
운전점(TEI, TCI)이 행마다 다르므로, FrostByte 정상 행에서 운전점별 정상 중앙값을 구해
'정상 대비' 비교(경고등, 3D 색)에 쓴다.

실행 (저장소 폴더의 uv 환경에서):
  cd ../hyAI_1st_project
  uv run python ../dashboard/precompute_replay.py ../dashboard/replay_data/test_timeseries_score.csv
"""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

HERE = Path(__file__).resolve().parent
# hyAI_1st_project 안의 dashboard/ 에 있으면 바로 위가 저장소, 따로 있으면 옆 폴더가 저장소
REPO = HERE.parent if (HERE.parent / "src").is_dir() else HERE.parent / "hyAI_1st_project"
sys.path.insert(0, str(REPO))

from src.config import DATA_PATH, FEATURE_COLUMNS, MODEL_PATH  # noqa: E402
from src.model_rf import predict_frame  # noqa: E402

# 리플레이에 쓰는 모델: min_samples_leaf=1로 학습한 outputs/model_leaf1.joblib (없으면 기본 model.joblib)
REPLAY_MODEL = REPO / "outputs" / "model_leaf1.joblib"
if not REPLAY_MODEL.exists():
    REPLAY_MODEL = MODEL_PATH

KEEP = FEATURE_COLUMNS + ["kW", "COP"]


def op_key(tei, tci):
    return f"{int(round(tei))}/{int(round(tci))}"


def main(csv_path: Path):
    rows = pd.read_csv(csv_path, encoding="utf-8-sig")
    rows = rows.sort_values("timestamp").reset_index(drop=True)

    # 운전점별 정상 중앙값
    fb = pd.read_csv(DATA_PATH, index_col=0)
    normal = fb[fb["Label"] == "NORMAL"].copy()
    normal["key"] = [op_key(a, b) for a, b in zip(normal["TEI"], normal["TCI"])]
    normals = {k: {c: round(float(v), 3) for c, v in g[KEEP].median().items()} for k, g in normal.groupby("key")}

    # 합성 고장 행은 TEI·TCI가 조금 벗어나 있으므로 가장 가까운 정상 운전점을 쓴다
    pts = {k: tuple(map(float, k.split("/"))) for k in normals}

    def nearest(tei, tci):
        return min(pts, key=lambda k: (pts[k][0] - tei) ** 2 + (pts[k][1] - tci) ** 2)

    keys = [nearest(a, b) for a, b in zip(rows["TEI"], rows["TCI"])]

    bundle = joblib.load(REPLAY_MODEL)
    pred = predict_frame(bundle["fault_model"], bundle["severity_model"], rows[FEATURE_COLUMNS])

    out_rows = []
    hit = 0
    for i, r in rows.iterrows():
        label, sl = str(pred["label"][i]), int(pred["sl"][i])
        top = pred["fault_ranking"][i][0]
        ok = label == r["Label"] and (label == "NORMAL" or sl == int(r["SL"]))
        hit += ok
        out_rows.append({
            "t": r["timestamp"],
            "op": keys[i],
            "s": [round(float(r[c]), 3) for c in KEEP],
            "truth": [r["Label"], int(r["SL"])],
            "phase": r["phase"],
            "syn": r["Source"] == "synthetic_fault",
            "score": round(float(r["anomaly_score"]), 2),
            "pred": [label, sl, round(float(top[1]), 3)],
            "ok": bool(ok),
        })

    out = {
        "source": csv_path.name,
        "columns": KEEP,
        "normals": {k: normals[k] for k in sorted(set(keys))},
        "rows": out_rows,
        "accuracy": round(hit / len(rows), 4),
        "model": REPLAY_MODEL.name,
    }
    dst = HERE / "replay.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"저장: {dst} · {len(rows)}행 · 운전점 {len(out['normals'])}개 · 모델 정답률 {hit}/{len(rows)}")
    wrong = [(r["t"], r["phase"], r["pred"][:2]) for r in out_rows if not r["ok"]]
    for w in wrong[:15]:
        print("  틀림:", w)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
