# 증발기 유량 감소를 뺀 고장 위치 평가

원본 5,000행에서 증발기 유량 감소 1,000행을 빼고, 남은 4개 클래스로 고장 위치와 강도를 학습합니다. 결과 그림은 화면과 `outputs` 폴더에서 볼 수 있습니다.

증발기 유량 감소는 전력 사용량 증가에 따른 전기 요금 영향이 크지 않다고 판단해 평가 대상에서 제외했습니다.

```powershell
cd C:\Users\user\Desktop\project_2\frostbyte_no_evap
uv sync
uv run python -m src.split_dataset
uv run python -m src.train
uv run streamlit run app.py --server.address 127.0.0.1 --server.port 8766
```

`uv sync`가 `.python-version`의 파이썬 3.13과 `uv.lock`에 적힌 패키지 버전으로 가상환경을 만듭니다. 그 버전이 없는 컴퓨터에서는 `uv`가 파이썬 3.13을 받아서 설치합니다.

`src.split_dataset`이 원본 CSV를 `dataset/train/train.csv`와 `dataset/test/test.csv`로 나눕니다. 시험은 클래스마다 200행이고, 강도 개수는 원래 비율입니다.

데이터는 `dataset/raw/FrostByte_2019.csv`를 읽습니다.

## 시각화해서 보기

학습까지 끝난 뒤, 프로젝트 폴더에서 아래 명령을 실행합니다.

```powershell
cd C:\Users\user\Desktop\project_2\frostbyte_no_evap
uv run streamlit run app.py --server.address 127.0.0.1 --server.port 8766
```

브라우저에서 http://127.0.0.1:8766 이 열립니다. 자동으로 안 열리면 그 주소를 직접 입력합니다. 화면을 끝낼 때는 이 명령을 실행한 터미널에서 Ctrl+C 를 누릅니다.

화면 탭은 다섯 개입니다.

- **설비 그림**: 정상, 뜨거운 쪽 판, 높은 압력 쪽, 차가운 쪽 판이나 압축기를 고릅니다. 그림 위 센서 숫자가 그 상태의 중앙값으로 움직입니다. 정상은 SL0입니다.
- **예측 확인**: `dataset/test/test.csv` 800행을 모델에 넣었을 때, 행마다 모델이 말한 고장 위치와 단계. 정답과 다른 행만 보려면 **위치 다름** 또는 **단계 다름**을 고릅니다.
- **데이터 구성**: 원본에서 증발기 유량 감소를 뺀 행 수, 클래스마다 학습 800행·시험 200행, 시험 200행이 강도별로 어떻게 나뉘었는지.
- **센서 변화**: 응축기 유량 감소, 불응축 가스, 냉매 누설에서 센서 중앙값이 정상과 어떻게 다른지. 색과 막대는 정상 표준편차 3배에서 잘랐고, 적힌 숫자는 실제 중앙값입니다.
- **모델 성능**: 시험 정확도, 혼동행렬, 클래스별 점수, 센서 중요도.

브라우저 없이 그림 파일만 보려면 `outputs` 폴더를 엽니다.

- `class_counts.png`: 클래스별 행 수
- `sensor_shift_heatmap.png`: 세 고장의 센서 차이를 한 그림으로
- `sensor_shift_condenser.png`, `sensor_shift_gas.png`, `sensor_shift_leak.png`: 고장별 센서 중앙값
- `confusion_matrix.png`: 시험 데이터 혼동행렬
- `feature_importance.png`: 고장 위치 모델의 센서 중요도
