
"""센서 숫자로 고장 위치와 고장 단계를 맞히는 파일입니다.

첫 모델은 정상, 응축기 유량 감소, 불응축 가스, 냉매 누설 중 어디인지 고릅니다.
두 번째 모델은 고장으로 본 행만 단계(SL)를 고릅니다. 정상이면 단계는 0입니다.
냉매 누설은 기록에 SL1과 SL2만 있어서 그 두 단계만 고릅니다.
시험 데이터로 얼마나 맞았는지도 여기서 계산합니다.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src.config import ALLOWED_SL, FEATURE_COLUMNS, SEED


def _forest() -> RandomForestClassifier:
    """위치 모델과 강도 모델이 같이 쓰는 랜덤 포레스트 설정."""
    return RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=SEED,
        n_jobs=-1,
    )


def train_models(train: pd.DataFrame):
    """고장 위치는 전체 학습 행으로, 강도는 고장 행만으로 학습한다."""
    features = train[FEATURE_COLUMNS]
    fault_model = _forest()
    fault_model.fit(features, train["Label"])
    faulty = train[train["Label"] != "NORMAL"]
    severity_model = _forest()
    severity_model.fit(faulty[FEATURE_COLUMNS], faulty["SL"].astype(int))
    return fault_model, severity_model


def predict_frame(fault_model, severity_model, frame: pd.DataFrame):
    """위치를 먼저 정한다. 정상이면 강도는 0이고, 고장이면 그 클래스에 있는 강도만 고른다."""
    features = frame[FEATURE_COLUMNS]
    labels = fault_model.predict(features)
    fault_proba = fault_model.predict_proba(features)
    fault_classes = list(fault_model.classes_)
    severity_proba = severity_model.predict_proba(features)
    severity_classes = [int(value) for value in severity_model.classes_]

    chosen_sl = []
    sl_confidence = []
    fault_confidence = []
    for index, label in enumerate(labels):
        fault_confidence.append(float(fault_proba[index, fault_classes.index(label)]))
        if label == "NORMAL":
            chosen_sl.append(0)
            sl_confidence.append(1.0)
            continue
        allowed = ALLOWED_SL[label]
        scores = []
        for sl in allowed:
            if sl in severity_classes:
                scores.append(float(severity_proba[index, severity_classes.index(sl)]))
            else:
                scores.append(0.0)
        total = sum(scores) or 1.0
        best = max(range(len(allowed)), key=lambda item: scores[item])
        chosen_sl.append(int(allowed[best]))
        sl_confidence.append(scores[best] / total)

    return {
        "label": np.asarray(labels),
        "sl": np.asarray(chosen_sl, dtype=int),
        "fault_confidence": np.asarray(fault_confidence),
        "sl_confidence": np.asarray(sl_confidence),
        "fault_proba": fault_proba,
        "fault_classes": fault_classes,
    }


def evaluate(fault_model, severity_model, test: pd.DataFrame) -> dict:
    """시험 CSV만으로 위치 점수와, 고장 행에 한정한 강도 정확도를 계산한다."""
    predicted = predict_frame(fault_model, severity_model, test)
    y_true = test["Label"].to_numpy()
    y_pred = predicted["label"]
    labels = [label for label in fault_model.classes_]
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    fault_mask = y_true != "NORMAL"
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "per_class": classification_report(y_true, y_pred, output_dict=True, zero_division=0),
        "labels": labels,
        "confusion_matrix": matrix.tolist(),
        "severity_accuracy_on_faults": float(
            accuracy_score(test.loc[fault_mask, "SL"], predicted["sl"][fault_mask])
        ),
        "predictions": predicted,
    }
