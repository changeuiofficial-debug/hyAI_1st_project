## Flow Chart
```mermaid
flowchart LR
  A[FrostByte_2019.csv<br/>원본데이터] --> B[split_dataset.py<br/>전처리·분할]
  B --> C[train.py<br/>Random Forest 학습]
  C --> M[(model.joblib<br/>학습이 끝난 모델 저장해둔 파일)]
  M --> D[evaluate_rf.py<br/>성능 평가]
  M --> E[diagnose.py<br/>고장 진단]
  E --> F[cost.py<br/>추가 요금]
  D --> G[app.py<br/>결과화면]
  F --> G
```

## 폴더 구성

```
hyAI_1st_project/
├── app.py            # 브라우저 화면 (탭 3개)
├── src/              # 소스 코드
│   ├── split_dataset.py   # 원본 → 학습/시험 CSV 나누기
│   ├── train.py           # 학습하고 점수·그림 저장
│   ├── diagnose.py        # 저장된 모델로 CSV 진단
│   ├── evaluate_rf.py     # 상세 평가 + 교차검증
│   ├── tuning.py          # 하이퍼파라미터 비교
│   ├── cost.py            # 고장별 추가 전기요금 계산
│   └── ...                # 설정, 모델, 그림 (상세설명 7장)
├── notebooks/        # 추가 전기요금 계산 notebook파일 (cost.py의 바탕)
├── dataset/          # raw/FrostByte_2019.csv 원본 5,000행,
│                     # train/train.csv 3,200행, test/test.csv 800행,
│                     # allocation.csv (유형·심각도별로 학습/시험에 몇 행씩 갔는지)
├── outputs/          # 모델 파일, 점수, 그림, rf_eval/ 상세 평가 결과
├── html/             # 별도 HTML 페이지
└── docs/상세설명.md   # 자세한 설명
```

## 빠른 시작

**준비물**: Windows PowerShell, [uv](https://docs.astral.sh/uv/) (파이썬 3.13은 uv가 자동으로 받습니다)

```powershell
cd hyAI_1st_project                  # 프로젝트 폴더로 이동 (예: cd "C:\...\hyAI_1st_project")
uv sync                              # 가상환경 만들기 (처음 한 번)
uv run python -m src.diagnose        # 시험 데이터 800행 진단
uv run python -m src.evaluate_rf     # 유형별·심각도별 점수와 교차검증
uv run python -m src.cost            # 진단 결과로 추가 전기요금 계산
uv run streamlit run app.py --server.address 127.0.0.1 --server.port 8766   # 화면 열기
```

- 진단 결과는 터미널과 `outputs/diagnose_results.csv`에 나옵니다. 다른 CSV는 `uv run python -m src.diagnose 파일경로`로 진단합니다.
- `src.cost`는 `outputs/diagnose_results.csv`의 고장 유형·심각도를 읽고, 2026년 전체 날짜로 구한 한 달 추가 요금의 최소~최대를 `outputs/cost_results.csv`에 저장합니다. 날짜를 정하려면 `--date 2026-07-15`를 붙입니다.
- 화면은 브라우저 http://127.0.0.1:8766 에서 열리고, 터미널에서 `Ctrl+C`로 끕니다.
- 저장된 모델(`outputs/model.joblib`)을 쓰므로 학습은 다시 하지 않습니다. 다시 학습하는 방법은 [상세설명 8장](docs/상세설명.md#8-명령어-모음)을 보세요.

# 냉동기(칠러) 고장 진단 – 랜덤 포레스트

냉동기 센서 숫자 19개만 보고 **고장이 났는지, 어디가 고장인지, 얼마나 심한지**를 맞히는 프로그램입니다.
자세한 설명(용어, 데이터, 파일별 역할, 설정, 문제 해결)은 [docs/상세설명.md](docs/상세설명.md)에 있습니다.

## 결과 요약

| 항목 | 값 | 출처 |
|---|---|---|
| 데이터 | `FrostByte_2019.csv` 5,000행 중 4,000행 사용 (학습 3,200 · 시험 800) | `outputs/metrics.json` |
| 평가에서 뺀 고장 | 증발기 유량 감소 1,000행 | `outputs/metrics.json` |
| 맞히는 것 | 고장 유형 4가지(정상, 응축기 유량 감소, 불응축 가스, 냉매 누설) + 심각도(SL) | `src/model_rf.py` |
| 시험 정확도 (유형) | 0.994 (800행 중 795행) | `outputs/rf_eval/test_overall.csv` |
| 시험 정확도 (유형+심각도) | 0.983 | `outputs/rf_eval/test_overall.csv` |
| 5겹 교차검증 (유형) | 0.988 ± 0.004 | `outputs/rf_eval/cv_overall.csv` |

증발기 유량 감소는 전력 사용량 증가에 따른 전기 요금 영향이 크지 않다고 판단해 평가에서 제외했습니다.

## 화면 탭

예측 확인 · 모델 성능 · **하이퍼파라미터 비교**

- **모델 성능** 탭 아래쪽에 `src/evaluate_rf.py`의 상세 평가(시험 CSV, 교차검증)가 나옵니다.
- **하이퍼파라미터 비교** 탭(`src/tuning.py`)에서 나무 개수 등을 바꿔 교차검증·시험 점수를 비교합니다. 저장된 모델은 바뀌지 않습니다.

## 더 보기

- [용어 설명](docs/상세설명.md#3-핵심-개념) · [데이터](docs/상세설명.md#4-데이터) · [결과 상세](docs/상세설명.md#6-결과)
- [파일별 역할](docs/상세설명.md#7-폴더-구성과-파일-역할) · [설정값](docs/상세설명.md#9-설정값) · [문제 해결](docs/상세설명.md#11-문제-해결)
- [한계와 시연용 사본](docs/상세설명.md#12-한계와-시연용-사본) · [변경 이력](docs/상세설명.md#13-변경-이력)
