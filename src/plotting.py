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

from src.config import FAULT_KO


def _font():
    """그래프의 한글이 깨지지 않게 맑은 고딕을 쓴다."""
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False


def save_class_counts(raw_counts: dict, kept_counts: dict, path):
    """원본 행 수와, 증발기를 뺀 뒤 남은 행 수를 클래스별로 그린다."""
    _font()
    labels = list(raw_counts)
    names = [FAULT_KO[label] for label in labels]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    ax.bar(x - 0.18, [raw_counts[label] for label in labels], width=0.36, label="원본")
    ax.bar(x + 0.18, [kept_counts.get(label, 0) for label in labels], width=0.36, label="학습에 사용")
    ax.set_xticks(x, names, rotation=15, ha="right")
    ax.set_ylabel("행 수")
    ax.set_title("고장 클래스별 행 수")
    ax.legend(frameon=False)
    fig.tight_layout()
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


def save_importance(model, path):
    """고장 위치를 나눌 때 어떤 센서가 많이 쓰였는지 그린다."""
    _font()
    from src.config import FEATURE_COLUMNS, FEATURE_KO

    pairs = sorted(zip(FEATURE_COLUMNS, model.feature_importances_), key=lambda item: item[1])
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([FEATURE_KO[name] for name, _ in pairs], [value for _, value in pairs], color="#3d6f99")
    ax.set_xlabel("중요도")
    ax.set_title("고장 위치 모델의 센서 중요도")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
