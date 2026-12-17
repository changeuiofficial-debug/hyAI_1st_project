"""원본 기록을 학습용과 시험용 두 파일로 나누는 실행 파일입니다.

증발기 유량 감소는 빼고, 나머지 고장마다 시험 200행을 빼 둡니다.
그 200행 안에는 고장 단계가 원래 개수 비율과 비슷하게 들어갑니다.
결과는 dataset/train/train.csv 와 dataset/test/test.csv 입니다.
같은 행이 학습과 시험에 동시에 들어가지 않는지도 확인합니다.
"""

from src.data import keep_labels, load_raw
from src.split_data import build_split, write_split


def main():
    """원본에서 증발기를 뺀 뒤 학습·시험 CSV를 만들고, 행이 겹치지 않는지 확인한다."""
    kept = keep_labels(load_raw())
    train, test, plan = build_split(kept)
    overlap = set(train["row_id"]).intersection(test["row_id"])
    if overlap:
        raise RuntimeError(f"학습과 시험이 {len(overlap)}행 겹칩니다.")
    if len(train) + len(test) != len(kept):
        raise RuntimeError("나눈 행 수가 원본과 다릅니다.")
    counts = test["Label"].value_counts()
    if not (counts == 200).all():
        raise RuntimeError(f"시험 클래스 개수가 200이 아닙니다: {counts.to_dict()}")
    write_split(train, test, plan)
    print(f"train {len(train)} -> dataset/train/train.csv")
    print(f"test {len(test)} -> dataset/test/test.csv")
    print(plan.to_string(index=False))


if __name__ == "__main__":
    main()
