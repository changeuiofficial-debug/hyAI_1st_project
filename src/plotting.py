"""성적과 데이터 구성을 그림 파일로 저장하는 파일입니다.

클래스별 행 수, 시험 결과가 어디서 맞거나 틀렸는지 보여주는 표,
고장 위치를 나눌 때 어떤 센서가 많이 쓰였는지 그림을 outputs 폴더에 저장합니다.
화면 없이 파일만 만듭니다.
"""

import matplotlib

# 화면 없이 그림 파일만 만든다.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import EXCLUDED_LABEL, FAULT_KO, FAULT_ORDER


def _font():
    """그래프의 한글이 깨지지 않게 맑은 고딕을 쓴다."""
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False


def save_class_counts(raw_counts: dict, train_counts: dict, test_counts: dict, path):
    """학습·시험에 실제로 들어간 행 수를 클래스별로 그린다.

    학습·시험에서 뺀 증발기 유량 감소는 막대 없이 그래프 아래에 작은 글씨로 원본 행 수만 적는다.
    """
    _font()
    labels = [label for label in FAULT_ORDER if train_counts.get(label, 0) or test_counts.get(label, 0)]
    names = [FAULT_KO[label] for label in labels]
    x = np.arange(len(labels))
    width = 0.36
    series = [
        ("학습", [int(train_counts.get(label, 0)) for label in labels], "#3d6f99"),
        ("시험", [int(test_counts.get(label, 0)) for label in labels], "#e08a3c"),
    ]
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for offset, (name, values, color) in zip((-width / 2, width / 2), series):
        bars = ax.bar(x + offset, values, width=width, label=name, color=color)
        ax.bar_label(bars, padding=2, fontsize=9)
    largest = max(max(values) for _, values, _ in series)
    ax.set_xticks(x, names, rotation=15, ha="right")
    ax.set_ylabel("행 수")
    ax.set_ylim(0, largest * 1.15)
    ax.set_title("고장 클래스별 학습·시험 행 수")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    excluded = int(raw_counts.get(EXCLUDED_LABEL, 0))
    if excluded:
        # 그래프 아래 왼쪽에 작은 글씨로 제외한 클래스를 적는다.
        fig.subplots_adjust(bottom=fig.subplotpars.bottom + 0.05)
        fig.text(
            0.01,
            0.015,
            f"※ {FAULT_KO[EXCLUDED_LABEL]} {excluded:,}행은 학습·시험에서 제외했습니다.",
            fontsize=8,
            color="#666666",
            ha="left",
            va="bottom",
        )
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_confusion(matrix, labels, path):
    """시험 데이터에서 정답 클래스와 예측 클래스가 어떻게 어긋났는지 그린다."""
    _font()
    names = [FAULT_KO[label] for label in labels]
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(names)), names, rotation=20, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("예측")
    ax.set_ylabel("정답")
    ax.set_title("시험 데이터 혼동행렬")
    largest = max(int(np.max(matrix)), 1)
    for row in range(len(names)):
        for col in range(len(names)):
            value = int(matrix[row][col])
            color = "white" if value > largest * 0.55 else "black"
            ax.text(col, row, str(value), ha="center", va="center", color=color)
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_importance(model, path, title="고장 위치 모델의 센서 중요도"):
    """위치를 나눌 때, 또는 단계를 나눌 때 어떤 센서가 많이 쓰였는지 그린다."""
    _font()
    from src.config import FEATURE_COLUMNS, FEATURE_KO

    pairs = sorted(zip(FEATURE_COLUMNS, model.feature_importances_), key=lambda item: item[1])
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([FEATURE_KO[name] for name, _ in pairs], [value for _, value in pairs], color="#3d6f99")
    ax.set_xlabel("중요도")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_model_comparison(table, path):
    """모델별 시험 매크로 F1을 막대로 비교한다. 랜덤 포레스트 막대만 다른 색이다."""
    _font()
    names = table["모델"].tolist()
    scores = table["매크로 F1"].tolist()
    colors = ["#c45c26" if name == "랜덤포레스트" else "#3d6f99" for name in names]
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    bars = ax.bar(names, scores, color=colors)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("시험 매크로 F1")
    ax.set_title("왜 랜덤포레스트인가")
    for bar, score in zip(bars, scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            score + 0.02,
            f"{score:.3f}",
            ha="center",
            va="bottom",
        )
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_importance_by_fault(table, path):
    """고장 위치마다 센서 중요도가 어떻게 다른지 한 그림으로 그린다."""
    _font()
    from src.config import FAULT_KO, FAULT_ORDER, FEATURE_KO

    order = table.max(axis=1).sort_values(ascending=False).index
    values = table.loc[order, FAULT_ORDER].to_numpy(dtype=float)
    names = [FEATURE_KO[column] for column in order]
    fault_names = [FAULT_KO[label] for label in FAULT_ORDER]
    fig, ax = plt.subplots(figsize=(9.2, 9.0))
    image = ax.imshow(values, cmap="Blues", vmin=0, vmax=max(float(values.max()), 0.01), aspect="auto")
    ax.set_xticks(range(len(fault_names)), fault_names)
    ax.set_yticks(range(len(names)), names)
    ax.set_title("고장 위치별 센서 중요도")
    largest = max(float(values.max()), 0.01)
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            value = values[row, col]
            color = "white" if value > largest * 0.55 else "black"
            ax.text(col, row, f"{value:.2f}", ha="center", va="center", color=color, fontsize=8)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("해당 고장 위치 판단 시 참고 정도", labelpad=10)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    """원본 CSV 없이 class_counts.png 만 다시 그린다. 원본 행 수는 metrics.json, 학습·시험 행 수는 나눠 둔 CSV에서 읽는다."""
    import json

    from src.config import OUTPUT_DIR
    from src.data import load_splits

    metrics = json.loads((OUTPUT_DIR / "metrics.json").read_text(encoding="utf-8"))
    train, test = load_splits()
    save_class_counts(
        metrics["raw_counts"],
        train["Label"].value_counts().to_dict(),
        test["Label"].value_counts().to_dict(),
        OUTPUT_DIR / "class_counts.png",
    )
    print(f"저장: {OUTPUT_DIR / 'class_counts.png'}")


if __name__ == "__main__":
    main()
