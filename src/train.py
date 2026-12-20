"""모델을 한 번 학습시키고 성적을 저장하는 파일입니다.

학습용 CSV로 고장 위치와 고장 단계를 맞히는 모델을 만들고,
시험용 CSV로 얼마나 맞았는지 채점합니다.
같은 데이터로 다른 모델도 채점해 비교표와 슬라이드를 만듭니다.
채점 결과와 그림은 outputs 폴더에 저장됩니다.
이 파일을 실행할 때만 학습이 일어나고, 화면을 켜 둔다고 계속 학습하지는 않습니다.
프로젝트 폴더에서 uv run python -m src.train 으로 실행합니다.
"""

import json

import joblib
import pandas as pd

from src.compare_models import compare_location_models, comparison_conclusion
from src.config import DATA_PATH, EXCLUDED_LABEL, FAULT_KO, FEATURE_COLUMNS, MODEL_PATH, OUTPUT_DIR
from src.data import load_kept, load_raw, load_splits
from src.importance import fault_importance_table
from src.model_rf import evaluate, train_models
from src.plotting import (
    save_class_counts,
    save_confusion,
    save_importance,
    save_importance_by_fault,
    save_model_comparison,
)
from src.signatures import save_signatures
from src.slide import save_why_forest_slide


def _ready(value):
    """numpy 숫자를 JSON에 저장할 수 있는 기본 타입으로 바꾼다."""
    if isinstance(value, dict):
        return {str(key): _ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_ready(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def main():
    """저장해 둔 학습 CSV로 모델을 만들고, 시험 CSV 점수와 그림을 outputs에 쓴다."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train, test = load_splits()
    kept = load_kept()
    if DATA_PATH.exists():
        raw = load_raw()
        raw_counts = raw["Label"].value_counts().to_dict()
        raw_rows = int(len(raw))
        excluded_rows = int((raw["Label"] == EXCLUDED_LABEL).sum())
    else:
        kept_counts_now = kept["Label"].value_counts().to_dict()
        excluded_rows = 1000
        raw_counts = {**kept_counts_now, EXCLUDED_LABEL: excluded_rows}
        raw_rows = int(len(kept) + excluded_rows)
    fault_model, severity_model = train_models(train)
    metrics = evaluate(fault_model, severity_model, test)
    comparison = compare_location_models(train, test)
    conclusion = comparison_conclusion(comparison)
    by_fault = fault_importance_table(train)

    kept_counts = kept["Label"].value_counts().to_dict()
    save_class_counts(
        raw_counts,
        train["Label"].value_counts().to_dict(),
        test["Label"].value_counts().to_dict(),
        OUTPUT_DIR / "class_counts.png",
    )
    save_confusion(metrics["confusion_matrix"], metrics["labels"], OUTPUT_DIR / "confusion_matrix.png")
    save_importance(fault_model, OUTPUT_DIR / "feature_importance.png")
    save_importance(
        severity_model,
        OUTPUT_DIR / "feature_importance_severity.png",
        title="고장 단계 모델의 센서 중요도",
    )
    save_importance_by_fault(by_fault, OUTPUT_DIR / "feature_importance_by_fault.png")
    save_model_comparison(comparison, OUTPUT_DIR / "model_comparison.png")
    save_why_forest_slide(
        OUTPUT_DIR / "model_comparison.png",
        conclusion,
        OUTPUT_DIR / "why_random_forest.pptx",
        location_importance_path=OUTPUT_DIR / "feature_importance.png",
        by_fault_importance_path=OUTPUT_DIR / "feature_importance_by_fault.png",
        severity_importance_path=OUTPUT_DIR / "feature_importance_severity.png",
    )
    save_signatures(kept)

    comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False, encoding="utf-8-sig")
    by_fault.to_csv(OUTPUT_DIR / "feature_importance_by_fault.csv", encoding="utf-8-sig")

    split_rows = []
    for label in kept["Label"].drop_duplicates():
        split_rows.append(
            {
                "label": label,
                "name": FAULT_KO[label],
                "all": int((kept["Label"] == label).sum()),
                "train": int((train["Label"] == label).sum()),
                "test": int((test["Label"] == label).sum()),
            }
        )
    pd.DataFrame(split_rows).to_csv(OUTPUT_DIR / "split_counts.csv", index=False)

    sl_table = (
        kept.groupby(["Label", "SL"]).size().rename("rows").reset_index()
    )
    sl_table["name"] = sl_table["Label"].map(FAULT_KO)
    sl_table.to_csv(OUTPUT_DIR / "severity_counts.csv", index=False)

    joblib.dump(
        {
            "fault_model": fault_model,
            "severity_model": severity_model,
            "feature_columns": FEATURE_COLUMNS,
            "excluded_label": EXCLUDED_LABEL,
        },
        MODEL_PATH,
    )

    report = {
        "python_note": "이 프로젝트 가상환경은 Python 3.13이다.",
        "raw_rows": raw_rows,
        "excluded_label": EXCLUDED_LABEL,
        "excluded_rows": excluded_rows,
        "kept_rows": int(len(kept)),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "missing_cells": int(kept[FEATURE_COLUMNS + ["Label", "SL"]].isna().sum().sum()),
        "raw_counts": raw_counts,
        "kept_counts": kept_counts,
        "features": FEATURE_COLUMNS,
        "excluded_from_model": ["kW", "COP", "Label", "SL", EXCLUDED_LABEL],
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "severity_accuracy_on_faults": metrics["severity_accuracy_on_faults"],
        "labels": metrics["labels"],
        "confusion_matrix": metrics["confusion_matrix"],
        "per_class": metrics["per_class"],
        "fault_names_ko": FAULT_KO,
        "model_comparison": comparison.to_dict(orient="records"),
        "why_random_forest": conclusion,
    }
    (OUTPUT_DIR / "metrics.json").write_text(
        json.dumps(_ready(report), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"kept {len(kept)} train {len(train)} test {len(test)}")
    print(f"accuracy {metrics['accuracy']:.4f} macro_f1 {metrics['macro_f1']:.4f}")
    print(f"severity_acc {metrics['severity_accuracy_on_faults']:.4f}")
    print(comparison.to_string(index=False))
    print(conclusion)


if __name__ == "__main__":
    main()
