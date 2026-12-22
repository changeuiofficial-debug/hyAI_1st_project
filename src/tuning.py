"""랜덤 포레스트 하이퍼파라미터를 바꿔 가며 점수를 비교하는 파일입니다.

화면(app.py)의 "하이퍼파라미터 비교" 탭이 이 파일을 씁니다.
비교 방식은 두 가지입니다.
- 버전 비교: PRESETS 에 적어 둔 몇 가지 설정(n_estimators, min_samples_leaf 조합)을 나란히 비교합니다.
  값은 이 파일의 PRESETS 를 고치거나, 화면의 표에서 바로 고칠 수 있습니다.
- 하나씩 바꾸기: 하이퍼파라미터 하나만 여러 값으로 바꾸고, 나머지는 고정합니다.
설정마다 유형 모델과 심각도 모델을 train.py 와 같은 방법으로 학습하고 아래처럼 채점합니다.

- 교차검증: 버전 비교에서만 합니다. 학습 CSV만 K겹으로 나눠 채점하고, 설정을 고를 때는 이 점수를 봅니다.
- 시험 CSV: 두 방식 모두 계산하는 참고용 점수입니다. 시험 점수를 보고 설정을 고르면 시험 점수가 실제보다 좋게 나올 수 있습니다.

저장된 outputs/model.joblib 은 바꾸지 않습니다.
"""

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

from src.config import FEATURE_COLUMNS, SEED
from src.evaluate_rf import score_predictions, stage_keys
from src.model_rf import predict_frame

# 지금 model_rf._forest 에 들어 있는 설정. 비교의 기준값이다.
BASE_PARAMS = {
    "n_estimators": 400,
    "max_depth": None,
    "min_samples_leaf": 2,
    "max_features": "sqrt",
}

# 화면에서 고를 수 있는 하이퍼파라미터와 기본 후보 값.
PARAM_CHOICES = {
    "n_estimators": {
        "name": "나무 개수 (n_estimators)",
        "values": [50, 100, 200, 400, 800],
    },
    "max_depth": {
        "name": "나무 최대 깊이 (max_depth)",
        "values": [3, 5, 10, 20, None],
    },
    "min_samples_leaf": {
        "name": "잎의 최소 행 수 (min_samples_leaf)",
        "values": [1, 2, 5, 10, 20],
    },
    "max_features": {
        "name": "나눌 때 보는 센서 수 (max_features)",
        "values": ["sqrt", "log2", 0.5, 1.0],
    },
}

# 버전 비교의 기본 후보. 첫 줄은 지금 모델과 같은 기준선이다. 값을 바꾸려면 여기를 고친다.
PRESETS = [
    {"버전": "기본", "n_estimators": 400, "min_samples_leaf": 2},
    {"버전": "A", "n_estimators": 100, "min_samples_leaf": 2},
    {"버전": "B", "n_estimators": 400, "min_samples_leaf": 1},
    {"버전": "C", "n_estimators": 400, "min_samples_leaf": 10},
]

SCORE_NAMES = ["유형 정확도", "유형 매크로 F1", "유형+심각도 정확도", "유형+심각도 매크로 F1"]


def value_text(value) -> str:
    """표와 그래프 x축에 쓸 값 이름. None 은 '제한 없음'으로 적는다."""
    return "제한 없음" if value is None else str(value)


def make_forest(**overrides) -> RandomForestClassifier:
    """model_rf._forest 와 같은 설정에서 고른 하이퍼파라미터만 바꾼 랜덤 포레스트."""
    params = {**BASE_PARAMS, **overrides}
    return RandomForestClassifier(
        **params,
        class_weight="balanced_subsample",
        random_state=SEED,
        n_jobs=-1,
    )


def train_pair(train: pd.DataFrame, overrides: dict):
    """model_rf.train_models 와 같은 방식으로 유형 모델과 심각도 모델을 학습한다."""
    fault_model = make_forest(**overrides)
    fault_model.fit(train[FEATURE_COLUMNS], train["Label"])
    faulty = train[train["Label"] != "NORMAL"]
    severity_model = make_forest(**overrides)
    severity_model.fit(faulty[FEATURE_COLUMNS], faulty["SL"].astype(int))
    return fault_model, severity_model


def _scores(train: pd.DataFrame, valid: pd.DataFrame, overrides: dict) -> dict:
    fault_model, severity_model = train_pair(train, overrides)
    predicted = predict_frame(fault_model, severity_model, valid)
    return score_predictions(valid["Label"], valid["SL"], predicted)["overall"]


def run_settings(
    train: pd.DataFrame,
    test: pd.DataFrame,
    settings: list[tuple[str, dict]],
    n_folds: int = 3,
    progress=None,
) -> pd.DataFrame:
    """(이름, 바꿀 하이퍼파라미터) 목록을 받아 설정마다 교차검증 점수(평균·표준편차)와 시험 점수를 계산한다.

    n_folds 가 0이면 교차검증을 하지 않고 시험 점수만 계산한다.
    모든 설정이 같은 겹 나누기를 쓰므로 점수 차이는 설정 차이에서만 나온다.
    progress(완료 비율, 설명) 를 주면 진행 상황을 알려 준다.
    """
    train = train.reset_index(drop=True)
    train["SL"] = train["SL"].astype(int)
    splits = []
    if n_folds:
        strata = stage_keys(train["Label"], train["SL"])
        splits = list(StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED).split(train, strata))

    total = len(settings) * (n_folds + 1)
    done = 0
    rows = []
    for name, overrides in settings:
        started = time.perf_counter()
        fold_scores = []
        for train_index, valid_index in splits:
            fold_scores.append(_scores(train.iloc[train_index], train.iloc[valid_index], overrides))
            done += 1
            if progress:
                progress(done / total, f"{name} 교차검증 {len(fold_scores)}/{n_folds}")
        test_scores = _scores(train, test, overrides)
        done += 1
        if progress:
            progress(done / total, f"{name} 시험 CSV")

        row = {"이름": name, "설정": ", ".join(f"{key}={value_text(value)}" for key, value in overrides.items())}
        for score in SCORE_NAMES if fold_scores else []:
            by_fold = np.array([scores[score] for scores in fold_scores])
            row[f"CV {score} 평균"] = float(by_fold.mean())
            row[f"CV {score} 표준편차"] = float(by_fold.std(ddof=1)) if n_folds > 1 else 0.0
        for score in SCORE_NAMES:
            row[f"시험 {score}"] = float(test_scores[score])
        row["걸린 시간(초)"] = round(time.perf_counter() - started, 1)
        row["현재 설정"] = "◀ 현재" if {**BASE_PARAMS, **overrides} == BASE_PARAMS else ""
        rows.append(row)
    return pd.DataFrame(rows)


def run_presets(train: pd.DataFrame, test: pd.DataFrame, presets: list[dict], n_folds: int = 3, progress=None) -> pd.DataFrame:
    """PRESETS 모양의 목록(버전, n_estimators, min_samples_leaf)을 나란히 비교한다."""
    settings = []
    for preset in presets:
        overrides = {
            "n_estimators": int(preset["n_estimators"]),
            "min_samples_leaf": int(preset["min_samples_leaf"]),
        }
        settings.append((str(preset["버전"]), overrides))
    return run_settings(train, test, settings, n_folds=n_folds, progress=progress)


def run_sweep(
    train: pd.DataFrame,
    test: pd.DataFrame,
    param: str,
    values: list,
    fixed: dict | None = None,
    progress=None,
) -> pd.DataFrame:
    """param 하나를 values 로 바꿔 가며 시험 CSV 점수를 비교한다(교차검증 없음). fixed 에는 고정할 다른 하이퍼파라미터를 넣는다."""
    fixed = dict(fixed or {})
    settings = [(value_text(value), {**fixed, param: value}) for value in values]
    table = run_settings(train, test, settings, n_folds=0, progress=progress)
    return table.rename(columns={"이름": "값"})
