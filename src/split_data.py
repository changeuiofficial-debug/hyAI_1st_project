"""학습용과 시험용으로 행을 나누는 계산이 들어 있는 파일입니다.

고장 종류마다 시험은 200행입니다.
그 200행 안에서 고장 단계 개수는 원래 기록 비율에 맞추고, 합이 정확히 200이 되게 나눕니다.
20%가 딱 떨어지지 않으면 소수점 아래가 큰 단계부터 1행씩 더합니다.
나눠진 표는 dataset 폴더의 CSV로 저장됩니다.
"""

import numpy as np
import pandas as pd

from src.config import (
    FAULT_ORDER,
    SEED,
    TEST_CSV,
    TEST_PER_CLASS,
    TRAIN_CSV,
)
def proportional_counts(sizes: dict[int, int], n_draw: int) -> dict[int, int]:
    """강도별 원래 행 수 비율로 n_draw개를 나눈다. 합은 정확히 n_draw다.

    20%가 정수가 아니면 소수 부분이 큰 강도부터 1행씩 더한다.
    """
    total = sum(sizes.values())
    if n_draw > total:
        raise ValueError(f"뽑을 행 {n_draw}이 전체 {total}보다 많습니다.")
    raw = {sl: sizes[sl] * n_draw / total for sl in sizes}
    counts = {sl: int(raw[sl]) for sl in sizes}
    leftover = n_draw - sum(counts.values())
    ranked = sorted(sizes, key=lambda sl: (-(raw[sl] - counts[sl]), sl))
    for sl in ranked[:leftover]:
        counts[sl] += 1
    return counts


def build_split(frame: pd.DataFrame, n_test: int = TEST_PER_CLASS, seed: int = SEED):
    """클래스마다 시험 n_test행을 뽑고, 같은 행은 학습에 넣지 않는다."""
    rng = np.random.default_rng(seed)
    test_parts = []
    train_parts = []
    plan_rows = []
    for label in FAULT_ORDER:
        group = frame.loc[frame["Label"] == label]
        sizes = {int(sl): int(count) for sl, count in group["SL"].value_counts().items()}
        draws = proportional_counts(sizes, n_test)
        for sl, n_draw in draws.items():
            rows = group.loc[group["SL"] == sl]
            chosen = rng.choice(rows.index.to_numpy(), size=n_draw, replace=False)
            chosen = set(chosen.tolist())
            test_parts.append(rows.loc[rows.index.isin(chosen)])
            train_parts.append(rows.loc[~rows.index.isin(chosen)])
            plan_rows.append(
                {
                    "label": label,
                    "SL": sl,
                    "source": int(len(rows)),
                    "test": int(n_draw),
                    "train": int(len(rows) - n_draw),
                }
            )
    test = pd.concat(test_parts, ignore_index=True)
    train = pd.concat(train_parts, ignore_index=True)
    plan = pd.DataFrame(plan_rows)
    return train, test, plan


def write_split(train: pd.DataFrame, test: pd.DataFrame, plan: pd.DataFrame):
    """학습 CSV, 시험 CSV, 강도별 배분표(allocation.csv)를 저장한다."""
    TRAIN_CSV.parent.mkdir(parents=True, exist_ok=True)
    TEST_CSV.parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN_CSV, index=False)
    test.to_csv(TEST_CSV, index=False)
    plan.to_csv(TRAIN_CSV.parent.parent / "allocation.csv", index=False)
