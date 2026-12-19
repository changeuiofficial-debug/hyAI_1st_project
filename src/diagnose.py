"""학습한 모델을 불러 CSV의 센서 값으로 고장 유형과 심각도를 출력하는 파일입니다.

기본 입력은 평가용으로 빼 둔 dataset/test/test.csv입니다.
모델은 센서 19개만 보고, 행마다 정상인지, 어디 고장인지, 고장 단계가 무엇인지 출력합니다.
프로젝트 폴더에서 uv run python -m src.diagnose 로 실행합니다.
에디터에서 이 파일을 직접 실행해도 됩니다.
다른 CSV를 쓰려면 uv run python -m src.diagnose 파일경로 를 붙입니다.
"""

import sys
from pathlib import Path

import joblib
import pandas as pd

# 파일만 직접 실행하면 파이썬이 src 폴더만 보아서 프로젝트 폴더를 경로에 넣습니다.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import FEATURE_COLUMNS, MODEL_PATH, OUTPUT_DIR, TEST_CSV
from src.model_rf import diagnose


def load_input(path: Path) -> pd.DataFrame:
    """진단할 CSV를 읽고, 모델이 보는 센서 열이 있는지 확인한다."""
    if not path.exists():
        raise FileNotFoundError(f"CSV 파일이 없습니다: {path}")
    frame = pd.read_csv(path)
    missing = [column for column in FEATURE_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"필요한 센서 열이 없습니다: {missing}")
    return frame


def result_table(frame: pd.DataFrame, results: list[dict]) -> pd.DataFrame:
    """행마다 모델이 말한 고장 유형과 고장 심각도를 표로 만든다."""
    rows = []
    for index, result in enumerate(results):
        row_id = int(frame.loc[index, "row_id"]) if "row_id" in frame.columns else index
        rows.append(
            {
                "행 번호": row_id,
                "고장 유형": result["고장 유형"],
                "고장 심각도": result["고장 심각도"],
            }
        )
    return pd.DataFrame(rows)


def main():
    """저장된 모델과 CSV를 읽고, 행마다 진단 결과를 터미널에 보여 준다."""
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else TEST_CSV
    if not MODEL_PATH.exists():
        raise FileNotFoundError("모델 파일 outputs/model.joblib 이 없습니다. 저장소에 있는 모델 파일이 받아졌는지 확인하세요.")

    bundle = joblib.load(MODEL_PATH)
    frame = load_input(csv_path)
    results = diagnose(bundle["fault_model"], bundle["severity_model"], frame)
    table = result_table(frame, results)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "diagnose_results.csv"
    table.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"입력 파일: {csv_path}")
    print(f"입력 행 수: {len(table)}")
    print("모델 입력: 센서 19개")
    print()
    print(table.to_string(index=False))
    print()
    print("고장 유형별 행 수")
    print(table["고장 유형"].value_counts().to_string())
    print()
    print(f"결과 저장: {output_path}")


if __name__ == "__main__":
    main()
