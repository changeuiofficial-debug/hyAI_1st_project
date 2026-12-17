"""고장마다 센서 값이 정상과 어떻게 다른지 그림을 만드는 파일입니다.

응축기 유량 감소, 불응축 가스, 냉매 누설의 가운데 값을 정상 가운데 값과 비교합니다.
같은 냉각량과 같은 설정 온도를 맞춰 실험한 차이는 아니고, 기록된 행을 모아 비교한 것입니다.
그림은 outputs 폴더에 저장됩니다.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FAULT_KO, FEATURE_COLUMNS, FEATURE_KO, OUTPUT_DIR
from src.data import keep_labels, load_raw

COMPARE_COLUMNS = FEATURE_COLUMNS + ["kW"]
COMPARE_KO = {**FEATURE_KO, "kW": "압축기 전력 (kW)"}
FAULTS = ["CONDENSER_FLOW", "NON_CONDENSABLES", "REFRIGERANT_LEAK"]
# 막대와 색은 이 값을 넘으면 같은 길이로 둔다. 칸 안 숫자는 자르지 않는다.
VISUAL_CLIP = 3

FAULT_FILE = {
    "CONDENSER_FLOW": "sensor_shift_condenser.png",
    "NON_CONDENSABLES": "sensor_shift_gas.png",
    "REFRIGERANT_LEAK": "sensor_shift_leak.png",
}


def _font():
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False


def median_table(frame: pd.DataFrame) -> pd.DataFrame:
    """클래스별 센서 중앙값. 행은 센서, 열은 고장 클래스."""
    labels = ["NORMAL", *FAULTS]
    medians = frame.groupby("Label")[COMPARE_COLUMNS].median().T
    return medians[labels]


def shift_table(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """정상 중앙값과의 차이, 그리고 그 차이를 정상 표준편차로 나눈 값."""
    medians = median_table(frame)
    normal = frame.loc[frame["Label"] == "NORMAL", COMPARE_COLUMNS]
    scale = normal.std().replace(0, np.nan)
    delta = medians[FAULTS].subtract(medians["NORMAL"], axis=0)
    standardized = delta.div(scale, axis=0)
    return delta, standardized


def save_heatmap(standardized: pd.DataFrame, delta: pd.DataFrame, path):
    """세 고장을 한 그림에서 비교한다. 색은 정상에서 벗어난 정도, 숫자는 중앙값 차이."""
    _font()
    values = np.clip(standardized[FAULTS].to_numpy(dtype=float), -VISUAL_CLIP, VISUAL_CLIP)
    names = [COMPARE_KO[column] for column in standardized.index]
    fault_names = [FAULT_KO[label] for label in FAULTS]
    fig, ax = plt.subplots(figsize=(8.2, 9.2))
    image = ax.imshow(values, cmap="coolwarm", vmin=-VISUAL_CLIP, vmax=VISUAL_CLIP, aspect="auto")
    ax.set_xticks(range(len(fault_names)), fault_names)
    ax.set_yticks(range(len(names)), names)
    ax.set_title("정상 중앙값과의 차이")
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            gap = delta.iloc[row, col]
            text = f"{gap:.1f}"
            color = "white" if abs(values[row, col]) > VISUAL_CLIP * 0.55 else "black"
            ax.text(col, row, text, ha="center", va="center", color=color, fontsize=8)
    fig.colorbar(image, ax=ax, fraction=0.046, label="정상 표준편차 기준, 3에서 자름")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_fault_bars(delta: pd.DataFrame, standardized: pd.DataFrame, medians: pd.DataFrame, label: str, path):
    """한 고장에서 센서가 정상 중앙값에서 어느 쪽으로 움직였는지 그린다."""
    _font()
    order = standardized[label].abs().sort_values().index
    shift = standardized.loc[order, label].clip(-VISUAL_CLIP, VISUAL_CLIP)
    names = [COMPARE_KO[column] for column in order]
    colors = ["#3d6f99" if value >= 0 else "#b26a4a" for value in shift]
    fig, ax = plt.subplots(figsize=(10.5, 8.2))
    ax.barh(names, shift, color=colors)
    ax.axvline(0, color="#666666", linewidth=0.8)
    ax.set_xlabel("정상 표준편차 기준")
    ax.set_title(f"{FAULT_KO[label]}일 때 센서 중앙값")
    span = max(float(np.nanmax(np.abs(shift.to_numpy()))), 0.1)
    ax.set_xlim(-span * 1.55, span * 1.55)
    for index, column in enumerate(order):
        value = float(shift.loc[column])
        normal = medians.loc[column, "NORMAL"]
        fault = medians.loc[column, label]
        caption = f"{normal:.1f} → {fault:.1f}"
        x = value + (span * 0.04 if value >= 0 else -span * 0.04)
        align = "left" if value >= 0 else "right"
        ax.text(x, index, caption, va="center", ha=align, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_signatures(frame: pd.DataFrame, output_dir=OUTPUT_DIR):
    """비교표와 그림을 outputs에 저장한다."""
    output_dir.mkdir(parents=True, exist_ok=True)
    medians = median_table(frame)
    delta, standardized = shift_table(frame)
    medians.to_csv(output_dir / "sensor_medians.csv", encoding="utf-8-sig")
    save_heatmap(standardized, delta, output_dir / "sensor_shift_heatmap.png")
    for label in FAULTS:
        save_fault_bars(delta, standardized, medians, label, output_dir / FAULT_FILE[label])
    return medians


def severity_shift_table(frame: pd.DataFrame, label: str, sl: int) -> tuple[pd.DataFrame, int]:
    """한 고장 단계의 센서 중앙값을 정상 중앙값과 나란히 만든다."""
    normal = frame.loc[frame["Label"] == "NORMAL", COMPARE_COLUMNS]
    chosen = frame.loc[(frame["Label"] == label) & (frame["SL"] == sl), COMPARE_COLUMNS]
    normal_median = normal.median()
    chosen_median = chosen.median()
    scale = normal.std().replace(0, np.nan)
    table = pd.DataFrame(
        {
            "센서": [COMPARE_KO[column] for column in COMPARE_COLUMNS],
            "정상": [round(float(normal_median[column]), 1) for column in COMPARE_COLUMNS],
            "이 단계": [round(float(chosen_median[column]), 1) for column in COMPARE_COLUMNS],
            "차이": [round(float(chosen_median[column] - normal_median[column]), 1) for column in COMPARE_COLUMNS],
        }
    )
    strength = ((chosen_median - normal_median).abs() / scale).fillna(0)
    table = table.assign(_strength=strength.to_numpy()).sort_values("_strength", ascending=False)
    return table.drop(columns="_strength"), int(len(chosen))


def main():
    save_signatures(keep_labels(load_raw()))
    print("sensor signature images saved")


if __name__ == "__main__":
    main()
