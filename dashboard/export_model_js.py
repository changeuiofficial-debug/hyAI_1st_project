"""리플레이에서 쓰는 랜덤 포레스트 두 개를 브라우저가 직접 돌릴 수 있는 꼴로 내보낸다.

대시보드에 CSV를 끌어다 놓으면 이 파일로 모델이 그 자리에서 판정한다 (서버·인터넷 없이).

실행 (프로젝트 폴더에서):  uv run python dashboard/export_model_js.py
결과: dashboard/model_forest.bin  (gzip, build.py 가 대시보드에 넣는다)

꼴 (리틀 엔디언):
  [uint32 머리말 길이][머리말 JSON][숫자 배열들]
  숲마다  roots Int32[나무 수] · feat Int8[노드] · thr Float32[노드] · right Int32[노드] · leaf Float64[잎 × 클래스]
  - 나무 노드는 깊이 우선 순서라 왼쪽 자식은 항상 바로 다음 노드다 (내보낼 때 확인함).
  - right < 0 이면 잎: 잎 번호 = -right - 1.
  - sklearn 은 입력을 float32 로 바꾼 뒤 x <= threshold(float64) 로 가른다.
    x 가 float32 이면 이것은 x <= (threshold 이하인 가장 큰 float32) 와 똑같으므로 그 값을 Float32 로 저장한다.
  - 잎 값은 그 잎의 클래스 비율 (sklearn 이 나무마다 정규화하는 것과 같게).
"""

import gzip
import json
import struct
import sys
from pathlib import Path

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

from src.config import ALLOWED_SL, FEATURE_COLUMNS, MODEL_PATH  # noqa: E402

MODEL = REPO / "outputs" / "model_leaf1.joblib"
if not MODEL.exists():
    MODEL = MODEL_PATH


def floor32(thr: np.ndarray) -> np.ndarray:
    t = thr.astype(np.float32)
    over = t.astype(np.float64) > thr
    t[over] = np.nextafter(t[over], np.float32(-np.inf))
    return t


def pack_forest(model):
    feats, thrs, rights, leaves, roots = [], [], [], [], []
    base, leaf_base = 0, 0
    for est in model.estimators_:
        t = est.tree_
        n = t.node_count
        left, right = t.children_left, t.children_right
        inner = left != -1
        assert (left[inner] == np.arange(n)[inner] + 1).all(), "왼쪽 자식이 바로 다음 노드가 아님"
        is_leaf = ~inner
        leaf_id = np.cumsum(is_leaf) - 1
        r = np.where(inner, right + base, -(leaf_id + leaf_base) - 1).astype(np.int32)
        v = t.value[is_leaf, 0, :].astype(np.float64)
        v = v / v.sum(axis=1, keepdims=True)
        roots.append(base)
        feats.append(np.where(inner, t.feature, -1).astype(np.int8))
        thrs.append(np.where(inner, floor32(t.threshold), 0).astype(np.float32))
        rights.append(r)
        leaves.append(v)
        base += n
        leaf_base += int(is_leaf.sum())
    return {
        "classes": [c.item() if hasattr(c, "item") else c for c in model.classes_],
        "arrays": {
            "roots": np.asarray(roots, dtype=np.int32),
            "feat": np.concatenate(feats),
            "thr": np.concatenate(thrs),
            "right": np.concatenate(rights),
            "leaf": np.concatenate(leaves).ravel(),
        },
        "nodes": base,
        "leaves": leaf_base,
    }


def main():
    bundle = joblib.load(MODEL)
    assert list(bundle["feature_columns"]) == FEATURE_COLUMNS
    head = {"model": MODEL.name, "features": FEATURE_COLUMNS, "allowedSl": {k: list(v) for k, v in ALLOWED_SL.items()}, "forests": {}}
    body = bytearray()
    for name in ["fault_model", "severity_model"]:
        f = pack_forest(bundle[name])
        info = {"classes": [str(c) if name == "fault_model" else int(c) for c in f["classes"]], "nodes": f["nodes"], "leaves": f["leaves"], "at": {}}
        for key, arr in f["arrays"].items():
            while len(body) % 8:
                body.append(0)
            info["at"][key] = [len(body), int(arr.size)]
            body += arr.tobytes()
        head["forests"][name] = info
    hj = json.dumps(head, ensure_ascii=False).encode("utf-8")
    hj += b" " * ((8 - (4 + len(hj)) % 8) % 8)  # 숫자 배열이 8바이트 경계에서 시작하게
    raw = struct.pack("<I", len(hj)) + hj + bytes(body)
    dst = HERE / "model_forest.bin"
    dst.write_bytes(gzip.compress(raw, 9, mtime=0))
    print(f"저장: {dst} · 원본 {len(raw) / 1e6:.1f} MB → gzip {dst.stat().st_size / 1e6:.2f} MB · 모델 {MODEL.name}")
    for k, v in head["forests"].items():
        print(f"  {k}: 노드 {v['nodes']:,} · 잎 {v['leaves']:,} · 클래스 {v['classes']}")


if __name__ == "__main__":
    main()
