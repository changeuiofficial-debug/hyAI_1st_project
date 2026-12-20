"""랜덤 포레스트 진단(고장 유형 + 심각도)을 고장 유형별로 평가하는 파일입니다.

평가는 두 단계로 나눠 봅니다.
- 고장 유형 평가: 위치 모델이 정상, 응축기 유량 감소, 불응축 가스, 냉매 누설 중 무엇을 골랐는지 채점합니다.
- 전체 흐름 평가(유형 + 심각도): 실제 진단처럼 유형을 먼저 고르고, 그 유형에 있는 심각도(SL)만 남겨
  심각도를 고른 결과를 "유형 + 심각도" 한 쌍(예: 냉매 누설 SL2)으로 채점합니다.
  유형이 틀리면 심각도도 틀린 것으로 셉니다.

1. 시험 CSV 결과
   - 저장된 outputs/model.joblib 으로 dataset/test/test.csv 를 예측합니다.
   - 고장 유형별 정밀도·재현율·F1·심각도 정확도, 유형+심각도별 정밀도·재현율·F1을 저장합니다.
   - 시험 데이터 혼동행렬은 train.py 가 만드는 outputs/confusion_matrix.png 를 봅니다.
2. 교차검증 결과
   - 학습 CSV만 써서 층화 K-겹 교차검증을 합니다. 시험 CSV는 쓰지 않습니다.
   - 겹마다 유형 모델과 심각도 모델을 train.py 와 같은 방법(model_rf.train_models)으로 새로 학습합니다.
   - 겹은 "유형 + 심각도" 조합 기준으로 층화해, 겹마다 심각도 비율도 비슷하게 맞춥니다.
   - 고장 유형별·유형+심각도별 점수의 평균과 표준편차, 겹별 점수, 겹을 합친 혼동행렬을 저장합니다.

결과는 터미널에 표로 출력하고, outputs/rf_eval 폴더에도 저장합니다.
프로젝트 폴더에서 uv run python -m src.evaluate_rf 로 실행합니다.
겹 수를 바꾸려면 uv run python -m src.evaluate_rf --folds 10 처럼 씁니다.
"""

import argparse
import sys
from pathlib import Path

# 파일만 직접 실행해도 src 묶음을 찾을 수 있게 프로젝트 폴더를 경로에 넣는다.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold

from src.config import ALLOWED_SL, FAULT_KO, FAULT_ORDER, FEATURE_COLUMNS, MODEL_PATH, OUTPUT_DIR, SEED
from src.data import load_splits
from src.model_rf import predict_frame, train_models

EVAL_DIR = OUTPUT_DIR / "rf_eval"
LABELS = list(FAULT_ORDER)
LABEL_NAMES = [FAULT_KO[label] for label in LABELS]

# 전체 흐름 평가에 쓰는 "유형 + 심각도" 조합. 데이터에 실제로 있는 심각도만 쓴다.
STAGE_LABELS = [f"{label}_SL{sl}" for label in LABELS for sl in ALLOWED_SL[label]]
STAGE_NAMES = [f"{FAULT_KO[label]} SL{sl}" for label in LABELS for sl in ALLOWED_SL[label]]

# 유형별 표에 들어가는 점수 이름.
TYPE_METRICS = ["정밀도", "재현율", "F1", "심각도 정확도", "유형+심각도 정확도"]
STAGE_METRICS = ["정밀도", "재현율", "F1"]
OVERALL_METRICS = ["유형 정확도", "유형 매크로 F1", "유형+심각도 정확도", "유형+심각도 매크로 F1"]


def _font():
    """한글 글꼴을 고른다. 윈도우는 맑은 고딕, 맥은 애플고딕, 그 외는 나눔고딕을 찾는다."""
    installed = {font.name for font in font_manager.fontManager.ttflist}
    for name in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR"):
        if name in installed:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


def _load_models(train: pd.DataFrame):
    """저장된 모델이 있으면 쓰고, 없으면 학습 CSV로 새로 학습한다."""
    if MODEL_PATH.exists():
        bundle = joblib.load(MODEL_PATH)
        return bundle["fault_model"], bundle["severity_model"], "저장된 모델"
    fault_model, severity_model = train_models(train)
    return fault_model, severity_model, "새로 학습한 모델"


def stage_keys(labels, sls) -> np.ndarray:
    """유형과 심각도를 "LABEL_SLn" 한 문자열로 묶는다."""
    return np.asarray([f"{label}_SL{int(sl)}" for label, sl in zip(labels, sls)])


def score_predictions(true_label, true_sl, predicted) -> dict:
    """한 번의 예측 결과로 고장 유형별 표, 유형+심각도별 표, 전체 지표를 계산한다."""
    true_label = np.asarray(true_label)
    true_sl = np.asarray(true_sl, dtype=int)
    pred_label = np.asarray(predicted["label"])
    pred_sl = np.asarray(predicted["sl"], dtype=int)
    true_stage = stage_keys(true_label, true_sl)
    pred_stage = stage_keys(pred_label, pred_sl)

    # 고장 유형별: 정밀도·재현율·F1 + 심각도 정확도 + 유형과 심각도가 모두 맞은 비율
    precision, recall, f1, support = precision_recall_fscore_support(
        true_label, pred_label, labels=LABELS, average=None, zero_division=0
    )
    type_rows = []
    for index, label in enumerate(LABELS):
        rows = true_label == label
        located = rows & (pred_label == label)
        type_rows.append(
            {
                "고장 유형": FAULT_KO[label],
                "label": label,
                "정밀도": float(precision[index]),
                "재현율": float(recall[index]),
                "F1": float(f1[index]),
                # 유형을 맞힌 행 가운데 심각도까지 맞힌 비율. 심각도 모델 자체의 실력에 가깝다.
                "심각도 정확도": float((pred_sl[located] == true_sl[located]).mean()) if located.any() else float("nan"),
                # 그 유형의 모든 행 가운데 유형과 심각도를 모두 맞힌 비율. 실제 진단 결과 그대로의 점수다.
                "유형+심각도 정확도": float((true_stage[rows] == pred_stage[rows]).mean()) if rows.any() else float("nan"),
                "행 수": int(support[index]),
            }
        )

    # 유형+심각도별: 정밀도·재현율·F1
    precision, recall, f1, support = precision_recall_fscore_support(
        true_stage, pred_stage, labels=STAGE_LABELS, average=None, zero_division=0
    )
    stage_table = pd.DataFrame(
        {
            "유형·심각도": STAGE_NAMES,
            "label": STAGE_LABELS,
            "정밀도": precision,
            "재현율": recall,
            "F1": f1,
            "행 수": support.astype(int),
        }
    )

    overall = {
        "유형 정확도": float(accuracy_score(true_label, pred_label)),
        "유형 매크로 F1": float(f1_score(true_label, pred_label, labels=LABELS, average="macro")),
        "유형+심각도 정확도": float(accuracy_score(true_stage, pred_stage)),
        "유형+심각도 매크로 F1": float(
            f1_score(true_stage, pred_stage, labels=STAGE_LABELS, average="macro", zero_division=0)
        ),
    }
    return {
        "type_table": pd.DataFrame(type_rows),
        "stage_table": stage_table,
        "overall": overall,
        "type_matrix": confusion_matrix(true_label, pred_label, labels=LABELS),
        "stage_matrix": confusion_matrix(true_stage, pred_stage, labels=STAGE_LABELS),
    }


def save_confusion_pair(matrix: np.ndarray, title: str, path: Path, names=LABEL_NAMES):
    """혼동행렬을 행 수(왼쪽)와 정답 행 기준 비율(오른쪽)로 나란히 그린다."""
    _font()
    row_sum = matrix.sum(axis=1, keepdims=True)
    ratio = np.divide(matrix, row_sum, out=np.zeros_like(matrix, dtype=float), where=row_sum > 0)

    big = len(names) > 6
    fig, axes = plt.subplots(1, 2, figsize=(22, 9.5) if big else (13, 5.6))
    text_size = 8 if big else 10
    panels = [
        (axes[0], matrix, "행 수", lambda value: f"{int(value)}"),
        (
            axes[1],
            ratio,
            "비율 (정답 행 기준, 대각선 = 재현율)",
            lambda value: f"{value:.0%}" if big else f"{value:.1%}",
        ),
    ]
    for ax, values, subtitle, fmt in panels:
        image = ax.imshow(values, cmap="Blues", vmin=0)
        ax.set_xticks(range(len(names)), names, rotation=35 if big else 20, ha="right")
        ax.set_yticks(range(len(names)), names)
        ax.set_xlabel("예측")
        ax.set_ylabel("정답")
        ax.set_title(subtitle)
        largest = float(np.max(values)) or 1.0
        for row in range(len(names)):
            for col in range(len(names)):
                value = values[row, col]
                if big and value == 0:
                    continue
                color = "white" if value > largest * 0.55 else "black"
                ax.text(col, row, fmt(value), ha="center", va="center", color=color, fontsize=text_size)
        fig.colorbar(image, ax=ax, fraction=0.046)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def evaluate_test(fault_model, severity_model, test: pd.DataFrame) -> dict:
    """시험 CSV로 유형·심각도를 진단하고 채점한다."""
    predicted = predict_frame(fault_model, severity_model, test)
    return score_predictions(test["Label"], test["SL"], predicted)


def _fold_columns(table: pd.DataFrame, metrics, fold: int) -> dict:
    """클래스별 표 하나를 겹별 표의 한 줄(열 이름 "LABEL 점수")로 펼친다."""
    row = {"겹": fold}
    for _, item in table.iterrows():
        for metric in metrics:
            row[f"{item['label']} {metric}"] = item[metric]
    return row


def _mean_std_table(folds: pd.DataFrame, labels, names, name_column, metrics) -> pd.DataFrame:
    """겹별 표에서 클래스마다 점수의 평균과 표준편차를 모은다."""
    rows = []
    for label, name in zip(labels, names):
        row = {name_column: name, "label": label}
        for metric in metrics:
            values = folds[f"{label} {metric}"]
            row[f"{metric} 평균"] = values.mean()
            row[f"{metric} 표준편차"] = values.std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


def cross_validate(train: pd.DataFrame, n_folds: int = 5, seed: int = SEED) -> dict:
    """학습 CSV로 층화 K-겹 교차검증을 한다. 겹마다 유형·심각도 모델을 새로 학습해 전체 흐름을 채점한다."""
    frame = train.reset_index(drop=True)
    frame["SL"] = frame["SL"].astype(int)
    strata = stage_keys(frame["Label"], frame["SL"])
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    type_rows, stage_rows, overall_rows = [], [], []
    type_matrix = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    stage_matrix = np.zeros((len(STAGE_LABELS), len(STAGE_LABELS)), dtype=int)
    for fold, (train_index, valid_index) in enumerate(splitter.split(frame[FEATURE_COLUMNS], strata), start=1):
        fold_valid = frame.iloc[valid_index]
        fault_model, severity_model = train_models(frame.iloc[train_index])
        predicted = predict_frame(fault_model, severity_model, fold_valid)
        scores = score_predictions(fold_valid["Label"], fold_valid["SL"], predicted)

        type_matrix += scores["type_matrix"]
        stage_matrix += scores["stage_matrix"]
        type_rows.append(_fold_columns(scores["type_table"], TYPE_METRICS, fold))
        stage_rows.append(_fold_columns(scores["stage_table"], STAGE_METRICS, fold))
        overall_rows.append({"겹": fold, **scores["overall"]})
        print(
            f"  겹 {fold}/{n_folds}: 유형 정확도 {scores['overall']['유형 정확도']:.4f}, "
            f"유형+심각도 정확도 {scores['overall']['유형+심각도 정확도']:.4f}"
        )

    type_folds = pd.DataFrame(type_rows)
    stage_folds = pd.DataFrame(stage_rows)
    overall_folds = pd.DataFrame(overall_rows)
    overall = pd.DataFrame(
        [
            {"지표": name, "평균": overall_folds[name].mean(), "표준편차": overall_folds[name].std(ddof=1)}
            for name in OVERALL_METRICS
        ]
    )
    return {
        "type_folds": type_folds,
        "stage_folds": stage_folds,
        "overall_folds": overall_folds,
        "overall": overall,
        "type_summary": _mean_std_table(type_folds, LABELS, LABEL_NAMES, "고장 유형", TYPE_METRICS),
        "stage_summary": _mean_std_table(stage_folds, STAGE_LABELS, STAGE_NAMES, "유형·심각도", STAGE_METRICS),
        "type_matrix": type_matrix,
        "stage_matrix": stage_matrix,
    }


def _save_csv(table: pd.DataFrame, name: str, index: bool = False):
    table.to_csv(EVAL_DIR / name, index=index, encoding="utf-8-sig")


def _show(title: str, table: pd.DataFrame):
    print(f"\n{title}")
    print(table.drop(columns="label", errors="ignore").round(4).to_string(index=False))


def _mean_std_text(summary: pd.DataFrame, name_column: str, metrics) -> pd.DataFrame:
    """평균·표준편차 표를 "0.9800 ± 0.0081" 모양으로 줄여 터미널에서 읽기 쉽게 만든다."""
    shown = pd.DataFrame({name_column: summary[name_column]})
    for metric in metrics:
        shown[metric] = [
            f"{mean:.4f} ± {std:.4f}"
            for mean, std in zip(summary[f"{metric} 평균"], summary[f"{metric} 표준편차"])
        ]
    return shown


def main(argv=None):
    """시험 CSV 평가와 학습 CSV 교차검증을 하고, 표를 출력하고 outputs/rf_eval 에 저장한다."""
    parser = argparse.ArgumentParser(description="랜덤 포레스트 고장 유형·심각도 평가와 교차검증")
    parser.add_argument("--folds", type=int, default=5, help="교차검증 겹 수 (기본 5)")
    args = parser.parse_args(argv)

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    train, test = load_splits()

    # 1. 시험 CSV
    fault_model, severity_model, source = _load_models(train)
    print(f"[시험 CSV] {source}, 시험 {len(test)}행")
    result = evaluate_test(fault_model, severity_model, test)
    _save_csv(result["type_table"], "test_per_class.csv")
    _save_csv(result["stage_table"], "test_per_severity.csv")
    _save_csv(pd.DataFrame([{"지표": key, "값": value} for key, value in result["overall"].items()]), "test_overall.csv")
    # 시험 데이터 혼동행렬은 train.py 가 만드는 outputs/confusion_matrix.png 에 이미 있으므로 여기서는 만들지 않는다.
    _show("고장 유형별 점수", result["type_table"])
    _show("유형+심각도별 점수", result["stage_table"])

    # 2. 교차검증
    print(f"\n[교차검증] 학습 CSV {len(train)}행, 유형+심각도 기준 층화 {args.folds}겹")
    cv = cross_validate(train, n_folds=args.folds)
    _save_csv(cv["type_summary"], "cv_summary.csv")
    _save_csv(cv["stage_summary"], "cv_severity_summary.csv")
    _save_csv(cv["overall"], "cv_overall.csv")
    _save_csv(cv["type_folds"], "cv_folds.csv")
    _save_csv(cv["stage_folds"], "cv_severity_folds.csv")
    save_confusion_pair(
        cv["type_matrix"],
        f"{args.folds}겹 교차검증 혼동행렬 (고장 유형, 겹 합계)",
        EVAL_DIR / "cv_confusion_matrix.png",
    )
    save_confusion_pair(
        cv["stage_matrix"],
        f"{args.folds}겹 교차검증 혼동행렬 (고장 유형 + 심각도, 겹 합계)",
        EVAL_DIR / "cv_severity_confusion_matrix.png",
        names=STAGE_NAMES,
    )
    _show("고장 유형별 교차검증 점수 (평균 ± 표준편차)", _mean_std_text(cv["type_summary"], "고장 유형", TYPE_METRICS))
    _show(
        "유형+심각도별 교차검증 점수 (평균 ± 표준편차)",
        _mean_std_text(cv["stage_summary"], "유형·심각도", STAGE_METRICS),
    )
    _show("전체 교차검증 점수", cv["overall"])
    print(f"\n결과 저장: {EVAL_DIR}")


if __name__ == "__main__":
    main()
