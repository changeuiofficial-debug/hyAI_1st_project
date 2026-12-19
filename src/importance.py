"""고장 위치마다 어떤 센서가 중요한지 표를 만드는 파일입니다.

전체 위치 모델의 중요도와 별도로, 고장 하나만 가려내는 모델을 학습해
그 고장에서 많이 쓴 센서를 계산합니다. 실제 진단은 네 클래스를 한 번에 고르는
위치 모델이 하고, 이 표는 고장별 차이를 보여 주기 위한 값입니다.
"""

import pandas as pd

from src.config import FAULT_ORDER, FEATURE_COLUMNS
from src.model_rf import _forest


def fault_importance_table(train: pd.DataFrame) -> pd.DataFrame:
    """클래스마다 그 클래스인지 아닌지를 가르는 센서 중요도를 계산한다."""
    features = train[FEATURE_COLUMNS]
    columns = {}
    for label in FAULT_ORDER:
        model = _forest()
        model.fit(features, (train["Label"] == label).astype(int))
        columns[label] = model.feature_importances_
    table = pd.DataFrame(columns, index=FEATURE_COLUMNS)
    table.index.name = "feature"
    return table
