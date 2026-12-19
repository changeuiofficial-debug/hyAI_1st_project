"""표 형태의 데이터를 읽어 오는 파일입니다.

원본 CSV를 열고, 증발기 유량 감소 행을 뺍니다.
이미 나눠 둔 학습용 CSV와 시험용 CSV를 다시 불러오기도 합니다.
"""

import pandas as pd

from src.config import DATA_PATH, EXCLUDED_LABEL, FEATURE_COLUMNS, TEST_CSV, TRAIN_CSV


def load_raw(path=DATA_PATH) -> pd.DataFrame:
    """FrostByte 원본을 읽고, 맨 앞의 번호 열을 row_id로 바꾼다."""
    frame = pd.read_csv(path)
    if "Unnamed: 0" in frame.columns:
        frame = frame.rename(columns={"Unnamed: 0": "row_id"})
    needed = FEATURE_COLUMNS + ["kW", "Label", "SL"]
    missing = [column for column in needed if column not in frame.columns]
    if missing:
        raise ValueError(f"필요한 열이 없습니다: {missing}")
    frame["SL"] = frame["SL"].astype(int)
    return frame


def keep_labels(frame: pd.DataFrame) -> pd.DataFrame:
    """증발기 유량 감소 행을 제거한다."""
    return frame.loc[frame["Label"] != EXCLUDED_LABEL].reset_index(drop=True)


def load_splits():
    """src.split_dataset이 저장한 학습 CSV와 시험 CSV를 읽는다."""
    if not TRAIN_CSV.exists() or not TEST_CSV.exists():
        raise FileNotFoundError("dataset/train/train.csv 또는 dataset/test/test.csv 가 없습니다. python -m src.split_dataset 을 먼저 실행하세요.")
    train = pd.read_csv(TRAIN_CSV)
    test = pd.read_csv(TEST_CSV)
    train["SL"] = train["SL"].astype(int)
    test["SL"] = test["SL"].astype(int)
    return train, test


def load_kept():
    """원본이 있으면 증발기를 뺀 기록을, 없으면 나눠 둔 학습·시험 CSV를 합쳐 읽는다."""
    if DATA_PATH.exists():
        return keep_labels(load_raw())
    train, test = load_splits()
    return pd.concat([train, test], ignore_index=True)
