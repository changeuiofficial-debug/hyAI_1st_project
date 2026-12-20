# 증발기 유량 감소를 뺀 고장 위치 평가

원본 5,000행에서 증발기 유량 감소 1,000행을 빼고, 남은 4개 클래스로 고장 위치와 강도를 학습합니다. 결과 그림은 화면과 `outputs` 폴더에서 볼 수 있습니다.

증발기 유량 감소는 전력 사용량 증가에 따른 전기 요금 영향이 크지 않다고 판단해 평가 대상에서 제외했습니다.

확인할 때는 이미 저장된 모델과 시험 CSV를 씁니다. 프로젝트 폴더에서 아래만 실행합니다.

```powershell
uv sync
uv run python -m src.diagnose
uv run streamlit run app.py --server.address 127.0.0.1 --server.port 8766
```

`uv sync`가 `.python-version`의 파이썬 3.13과 `uv.lock`에 적힌 패키지 버전으로 가상환경을 만듭니다. 그 버전이 없는 컴퓨터에서는 `uv`가 파이썬 3.13을 받아서 설치합니다.

`src.diagnose`는 저장된 `outputs/model.joblib`을 불러 `dataset/test/test.csv`의 센서 값만 넣고, 행마다 정상인지, 어디 고장인지, 고장 단계가 무엇인지 터미널에 출력합니다. 결과는 `outputs/diagnose_results.csv`에도 저장합니다. 에디터에서 `src/diagnose.py`를 직접 실행해도 되고, 다른 CSV를 쓰려면 `uv run python -m src.diagnose 파일경로`를 실행합니다.

추가 전기요금은 `uv run python -m src.cost`로 계산합니다. 이 명령은 `outputs/diagnose_results.csv`의 고장 유형과 고장 심각도를 읽고, 2026년 전체 날짜에서 구한 한 달 추가 요금의 최소~최대를 출력합니다. 결과는 `outputs/cost_results.csv`에 저장합니다. 계산식은 `칠러_추가요금_계산기.ipynb`와 같습니다. 날짜를 지정해 시간당, 하루, 한 달 요금을 보려면 `uv run python -m src.cost --date 2026-07-15`를 실행합니다.

학습을 다시 할 때만 아래를 실행합니다.

```powershell
uv run python -m src.split_dataset
uv run python -m src.train
```

`src.split_dataset`이 원본 CSV를 `dataset/train/train.csv`와 `dataset/test/test.csv`로 나눕니다. 시험은 클래스마다 200행이고, 강도 개수는 원래 비율입니다.

데이터는 `dataset/raw/FrostByte_2019.csv`를 읽습니다.

## 랜덤 포레스트 상세 평가 (고장 유형별·심각도별 점수, 교차검증)

```powershell
uv run python -m src.evaluate_rf
```

실제 진단 흐름(고장 유형을 먼저 고르고, 그 유형에 있는 심각도만 남겨 심각도를 고름)대로 채점합니다. 저장된 `outputs/model.joblib`으로 시험 CSV를 평가하고, 학습 CSV로 층화 5겹 교차검증을 합니다. 교차검증은 겹마다 유형 모델과 심각도 모델을 새로 학습하고, 시험 CSV는 쓰지 않습니다. 겹 수는 `--folds 10`처럼 바꿀 수 있습니다. 결과는 터미널에 표로 나오고, `outputs/rf_eval` 폴더와 화면의 **모델 성능** 탭 아래쪽에도 나옵니다.

- 심각도 정확도: 유형을 맞힌 행 가운데 심각도까지 맞힌 비율
- 유형+심각도 정확도: 그 유형의 모든 행 가운데 유형과 심각도를 모두 맞힌 비율

시험 CSV 결과

- `test_per_class.csv`: 고장 유형별 정밀도, 재현율, F1, 심각도 정확도, 유형+심각도 정확도
- `test_per_severity.csv`: 유형+심각도(예: 냉매 누설 SL2)별 정밀도, 재현율, F1
- `test_overall.csv`: 전체 유형 정확도, 유형+심각도 정확도
- 시험 데이터 혼동행렬은 기존 `confusion_matrix.png`를 봅니다.

교차검증 결과

- `cv_summary.csv`: 고장 유형별 점수의 겹 평균과 표준편차
- `cv_severity_summary.csv`: 유형+심각도별 점수의 겹 평균과 표준편차
- `cv_overall.csv`: 전체 지표의 겹 평균과 표준편차
- `cv_folds.csv`, `cv_severity_folds.csv`: 겹별 점수
- `cv_confusion_matrix.png`, `cv_severity_confusion_matrix.png`: 겹을 합친 혼동행렬

## 시각화해서 보기

저장된 모델과 `outputs` 결과가 있으면, 프로젝트 폴더에서 아래 명령을 실행합니다.

```powershell
uv run streamlit run app.py --server.address 127.0.0.1 --server.port 8766
```

브라우저에서 http://127.0.0.1:8766 이 열립니다. 자동으로 안 열리면 그 주소를 직접 입력합니다. 화면을 끝낼 때는 이 명령을 실행한 터미널에서 Ctrl+C 를 누릅니다.

화면 탭은 다섯 개입니다.

- **설비 그림**: 정상, 뜨거운 쪽 판, 높은 압력 쪽, 차가운 쪽 판이나 압축기를 고릅니다. 그림 위 센서 숫자가 그 상태의 중앙값으로 움직입니다. 정상은 SL0입니다.
- **예측 확인**: `dataset/test/test.csv` 800행을 모델에 넣었을 때, 행마다 모델이 말한 고장 위치와 단계, 위치·단계 1·2순위와 확률. 정답과 다른 행만 보려면 **위치 다름** 또는 **단계 다름**을 고릅니다. 행 번호를 고르면 그 행의 전체 순위를 봅니다.
- **데이터 구성**: 원본에서 증발기 유량 감소를 뺀 행 수, 클래스마다 학습 800행·시험 200행, 시험 200행이 강도별로 어떻게 나뉘었는지.
- **센서 변화**: 응축기 유량 감소, 불응축 가스, 냉매 누설에서 센서 중앙값이 정상과 어떻게 다른지. 색과 막대는 정상 표준편차 3배에서 잘랐고, 적힌 숫자는 실제 중앙값입니다.
- **모델 성능**: 시험 정확도, 모델별 비교표, 혼동행렬, 클래스별 점수, 센서 중요도, 고장 위치별 센서 중요도.

브라우저 없이 그림 파일만 보려면 `outputs` 폴더를 엽니다.

- `class_counts.png`: 클래스별 행 수
- `sensor_shift_heatmap.png`: 세 고장의 센서 차이를 한 그림으로
- `sensor_shift_condenser.png`, `sensor_shift_gas.png`, `sensor_shift_leak.png`: 고장별 센서 중앙값
- `confusion_matrix.png`: 시험 데이터 혼동행렬
- `model_comparison.csv`, `model_comparison.png`: 같은 시험 데이터로 본 모델별 위치 점수
- `why_random_forest.pptx`: 비교 그래프와 한 줄 결론, 위치·위치별·단계 센서 중요도, 코드 실행과 로컬 서버로 확인하는 방법
- `feature_importance.png`: 고장 위치 모델의 센서 중요도
- `feature_importance_by_fault.png`: 고장 위치별 센서 중요도
- `feature_importance_severity.png`: 고장 단계 모델의 센서 중요도
