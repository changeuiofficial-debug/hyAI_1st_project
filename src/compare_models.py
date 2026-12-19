"""같은 학습·시험 CSV로 여러 모델의 고장 위치 점수를 비교하는 파일입니다.

입력 센서와 데이터 분할은 랜덤 포레스트와 같습니다.
스케일이 다른 모델은 표준화를 넣고, 트리 모델은 원값을 씁니다.
점수는 시험 CSV만 사용합니다.
"""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import FEATURE_COLUMNS, SEED
from src.model_rf import _forest

MODEL_ORDER = ["로지스틱 회귀", "kNN", "결정트리", "SVM", "랜덤포레스트"]


def _candidates():
    """비교에 쓰는 모델. 랜덤 포레스트는 실제 위치 모델과 같은 설정이다."""
    return {
        "로지스틱 회귀": Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=SEED,
                    ),
                ),
            ]
        ),
        "kNN": Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", KNeighborsClassifier()),
            ]
        ),
        "결정트리": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=SEED,
        ),
        "SVM": Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    SVC(
                        kernel="rbf",
                        class_weight="balanced",
                        random_state=SEED,
                    ),
                ),
            ]
        ),
        "랜덤포레스트": _forest(),
    }


def compare_location_models(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """모델마다 시험 정확도와 매크로 F1을 계산한다."""
    features_train = train[FEATURE_COLUMNS]
    features_test = test[FEATURE_COLUMNS]
    y_train = train["Label"]
    y_test = test["Label"]
    rows = []
    models = _candidates()
    for name in MODEL_ORDER:
        model = models[name]
        model.fit(features_train, y_train)
        predicted = model.predict(features_test)
        rows.append(
            {
                "모델": name,
                "정확도": float(accuracy_score(y_test, predicted)),
                "매크로 F1": float(f1_score(y_test, predicted, average="macro")),
            }
        )
    table = pd.DataFrame(rows)
    table["순위"] = table["매크로 F1"].rank(ascending=False, method="min").astype(int)
    return table.sort_values(["순위", "모델"], kind="mergesort").reset_index(drop=True)


def comparison_conclusion(table: pd.DataFrame) -> str:
    """점수표에서 한 줄 결론을 만든다."""
    ranked = table.sort_values(["매크로 F1", "정확도"], ascending=False, kind="mergesort")
    best = ranked.iloc[0]
    second = ranked.iloc[1]
    forest = table.loc[table["모델"] == "랜덤포레스트"].iloc[0]
    gap = float(best["매크로 F1"] - second["매크로 F1"])
    if best["모델"] == "랜덤포레스트" and gap < 0.005:
        return (
            "같은 시험 데이터에서 점수가 비슷하므로, "
            "센서 중요도를 바로 볼 수 있는 랜덤포레스트를 선택했다."
        )
    if best["모델"] == "랜덤포레스트":
        return (
            f"같은 시험 데이터에서 랜덤포레스트의 매크로 F1이 {forest['매크로 F1']:.3f}로 "
            f"가장 높아 이 모델을 선택했다."
        )
    return (
        f"같은 시험 데이터에서 {best['모델']}의 매크로 F1이 {best['매크로 F1']:.3f}로 가장 높고, "
        f"랜덤포레스트는 {forest['매크로 F1']:.3f}이다."
    )
