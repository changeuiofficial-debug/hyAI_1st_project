# 칠러 이상 진단 · 추가요금 대시보드

칠러 회로에 고장을 넣으면 **센서 → COP → 추가 전력 → 추가 요금**이 한 줄로 이어지고, 경고등과 모델 진단이 함께 바뀌는 3D 대시보드입니다.

## 바로 보기

`chiller_dashboard.html`을 내려받아 브라우저로 여세요. 파일 하나에 three.js, 데이터, 글꼴(Pretendard)이 모두 들어 있어 인터넷 없이 열립니다.

## 쓰는 법

| 조작 | 동작 |
|---|---|
| 위쪽 레이어 버튼 (키 1~4) | 전체 / 응축기 물 / 증발기 물 / 암모니아 냉매 회로만 보기 |
| 왼쪽 고장 카드 누르기 | 그 고장이 SL1부터 3초마다 한 단계씩 진행, 다시 누르면 멈춤 (Space도 같음) |
| [−] [+] | 고장 단계를 한 단계씩 내리고 올림 |
| 기준 날짜 | 요금 계산에 쓰는 계절·요일 |
| 계산 근거 | 24시간 운용 가정, 요금표, 계산식 |
| 3D 화면 끌기 | 시점 돌리기 (좌우 = 회전, 위아래 = 높이) · 더블클릭하면 원래 각도 |
| 마우스 휠 | 3D 확대·축소 (더블클릭·초기화로 원래대로) |
| 초기화 | 정상으로 되돌림 (각도도 원래대로) |

### 리플레이 모드 · 모델 시험 800개

오른쪽 위 **[리플레이]** 를 누르면 3D 없이, 모델을 시험한 **`dataset/test/test.csv` 800개**(정상·응축기 유량 감소·불응축 가스·냉매 누설 각 200개)를 무작위 순서로 하나씩 모델에 넣어 보여 줍니다. 학습 3,200개와 겹치지 않는 데이터입니다.

처음 열면 **단순 화면**입니다: 큰 문장 하나(800문제 중 몇 문제를 맞혔는지), 왼쪽은 고장 종류마다 점 200개(초록 = 맞힘, 빨강 = 틀림)와 틀린 이유 몇 줄, 시험이 끝나면 **[실제 데이터 사용 →]** 으로 시간 순서 **타임라인**(실제 상태·모델 판정 두 줄, ▼ = 틀린 때, 누적 추가 전기요금)으로 넘어갑니다. 아래 표의 '자세히 보기' 화면은 들어가는 버튼을 없애서 지금은 보이지 않습니다.

| 칸 | 내용 |
|---|---|
| 왼쪽 | 진행(n / 800)과 재생 막대(빨강·노랑 눈금 = 틀린 샘플 위치), 맞음·종류 틀림·단계만 틀림 개수, 정확도, **혼동 행렬** |
| 가운데 | **800칸 격자** — 한 칸 = 샘플 하나, 정답 종류·단계(SL)별로 묶음. 맞으면 정답 종류 색, **종류 틀림은 빨강 ✕**, **단계만 틀림은 노랑 테두리**. 줄 끝에 그 단계에서 틀린 개수 |
| 오른쪽 | 고른 샘플 자세히(정답 vs 모델, 왜 틀렸는지 한 줄 설명, 종류·단계 확률, 정상 운전과 가장 다른 센서 6개)와 **틀린 샘플 목록** |

리플레이는 **`outputs/model_leaf1.joblib`**(min_samples_leaf=1로 학습한 랜덤포레스트)로 풉니다. 파일이 없으면 `outputs/model.joblib`을 씁니다.

결과: 고장 종류 **795/800 (99.38%)**, 종류+단계 **789/800 (98.63%)**. 틀린 11개는 모두 응축기 유량 쪽입니다 — SL1을 정상으로 놓친 4개, 정상을 응축기 SL1로 본 1개, 단계를 한 칸 옆으로 본 6개. (기본 모델 `model.joblib`은 786/800, 단계 틀림 9개)

| 조작 | 동작 |
|---|---|
| ▶ / Space | 재생 · 일시정지 (×1 = 1초에 8개, ×4, ×20) |
| 끝까지 | 800개를 한 번에 채움 |
| 틀린 샘플이 나오면 잠깐 멈춤 | 켜 두면 틀린 샘플에서 잠시 멈추고 그 샘플을 보여 줌 |
| 재생 막대 누르기·끌기 / ← → | 그 개수까지 이동 · 하나씩 이동 |
| 격자 칸 · 틀린 샘플 목록 누르기 | 그 샘플 자세히 |
| 혼동 행렬 칸 누르기 / 틀린 것만 격자에 표시 | 해당 샘플만 격자에서 밝게 |
| 초기화 | 처음부터 다시 |

- '정상 운전과 다른 센서'는 학습 데이터 정상 행에서 운전점(TEI·TCI)별 중앙값을 구해 비교합니다. 막대 길이는 차이가 평소 정상 흔들림(표준편차)의 몇 배인지입니다.
- 타임라인 데이터는 `replay_data/test_timeseries_score.csv` → `precompute_replay.py` → `replay.json`으로 만듭니다.

#### 쉬운 화면은 두 단계

1. **시험 800개**가 화면 전체에 먼저 나옵니다. 다 풀면 아래에 **[실제 데이터 사용 →]** 버튼이 나옵니다.
2. 버튼을 누르면 **판정하는 모델 이름(min_samples_leaf=1 모델)**, 큰 **CSV 넣는 칸**, 그 밑에 엑셀 아이콘 **'칠러 센서 시계열 데이터(가상)'** 이 나옵니다. 아이콘을 칸에 끌어다 놓으면 가상 데이터가 들어갑니다.
   데이터가 들어가면 공장 관제 화면처럼 바뀌어 10분 간격 기록이 한 줄씩 재생됩니다: 위에 지표 6개(시각·모델 판정·실제 상태·지금까지 정확도·추가 전기요금·진행), 가운데 물 온도·응축기/증발기 용량 추이와 모델이 본 확률, 아래 실제 상태·모델 판정 타임라인과 실시간 기록 표. **[← 시험 800개로 돌아가기]** 로 1단계로 돌아갑니다.

점선 칸에 **내 CSV 파일이나 가상 데이터 아이콘을 끌어다 놓으면**(칸을 눌러 파일을 골라도 됨), 브라우저 안에서 모델이 기록을 하나씩 판정하고 시간 순서 타임라인으로 재생합니다. 서버나 인터넷은 필요 없습니다. 가상 데이터는 `replay_data/test_timeseries_score.csv`('test_timeseries_score 최종')이며, `build.py`가 CSV 원문 그대로 대시보드에 넣습니다.

- 꼭 있어야 하는 열: 센서 19개 (`TEI, TEO, TCI, TCO, TEA, TCA, PRC, PRE, TR_dis, T_suc, Tsh_dis, Tsh_suc, TWCD, TWED, TRE, TRC, TO_feed, Cond_Capacity, Evap_Capacity`).
- 있으면 쓰는 열: `timestamp`(없으면 10분 간격으로 채움), `Label`·`SL`(있으면 맞혔는지와 고장별 장면, 없으면 모델 판정만 '전체 기록' 한 장면으로).
- 글자 인코딩은 UTF-8과 엑셀 CSV(CP949) 둘 다 읽습니다. 엑셀 파일(.xlsx)은 'CSV UTF-8'로 저장해서 넣습니다. 한 번에 20,000행까지.
- 브라우저용 모델은 `export_model_js.py`가 `outputs/model_leaf1.joblib`에서 만든 `model_forest.bin`(gzip, 약 1.1 MB)과 `forest.js`입니다. 파이썬과 판정이 같은지는 `test_forest_ref.py` + `test_forest.mjs`로 확인합니다 (test.csv 800 · 리플레이 349 · train 2,000행 모두 같음).

설비와 배관 색은 정상 대비 온도를 따릅니다. 오르면 노랑을 거쳐 빨강, 내리면 하늘색이 됩니다.

## 데이터와 계산

- **센서 값:** FrostByte 2019 데이터에서 기준 운전점(증발기 입구 10 °C, 응축기 입구 28 °C)의 (고장, 단계) 묶음별 실측 중앙값입니다.
- **진단:** [hyAI_1st_project](https://github.com/changeuiofficial-debug/hyAI_1st_project)의 랜덤포레스트로 묶음마다 미리 계산했습니다. 11개 묶음을 모두 맞혔습니다.
- **추가 전력·요금:** 같은 저장소 `src/cost.py`의 고장표, 단가, 시간대표를 그대로 씁니다. 현재 COP = 정상 COP ÷ (1 + r)입니다.
- **요금 기준:** 산업용(을) 고압A 선택II, 2025-04-01 요금표입니다. 압축기 전력량 요금만 계산하고 기본요금·세금은 빼며, 24시간 365일 운전을 가정합니다. 시간대표를 한전 표와 대조하지 않아 하루·한 달 요금은 잠정입니다.
- **진단 범위:** 증발기 물 유량 감소는 모델이 학습에서 제외해 진단하지 않습니다.

## 다시 만들기

```
dashboard/
├─ template.html        화면 원본 (고칠 때는 이 파일)
├─ precompute.py        data.json 생성 (센서 중앙값 · 모델 판정 · 요금표)
├─ data.json            precompute.py 결과
├─ precompute_test.py   test_replay.json 생성 (시험 800개의 모델 판정 · 확률 · 센서 · 운전점별 정상값)
├─ test_replay.json     precompute_test.py 결과 (리플레이 화면 데이터)
├─ export_model_js.py   model_leaf1.joblib → model_forest.bin (브라우저에서 CSV를 판정할 모델)
├─ forest.js            브라우저에서 랜덤 포레스트를 돌리는 코드 (build.py 가 넣음)
├─ test_forest_ref.py · test_forest.mjs  브라우저용 모델이 파이썬과 같은 답을 내는지 확인
├─ build.py             template + three.js + data.json + 모델 → chiller_dashboard.html
├─ vendor/three.min.js  three.js r159 (MIT)
├─ vendor/Pretendard-*.subset.woff2  Pretendard 1.3.9 SemiBold·Bold·ExtraBold, 한글 2,350자 서브셋 (SIL OFL 1.1, vendor/Pretendard-LICENSE.txt)
└─ chiller_dashboard.html  완성본
```

1. `data.json`을 다시 만들 때만 필요합니다. `FrostByte_2019.csv`가 필요합니다(저장소의 `dataset/raw/`에 둡니다).

   **hyAI_1st_project 저장소 안의 `dashboard/` 에서 쓸 때** (저장소 폴더에서 실행):
   ```
   uv sync
   uv run python dashboard/precompute.py
   uv run python dashboard/precompute_test.py
   ```
   **이 폴더를 `hyAI_1st_project` 옆에 따로 둘 때:**
   ```
   cd ../hyAI_1st_project
   uv sync
   uv run python ../dashboard/precompute.py
   ```
   리플레이 데이터(`replay.json`)는 이렇게 다시 만듭니다.
   ```
   uv run python ../dashboard/precompute_replay.py ../dashboard/replay_data/test_timeseries_score.csv
   ```
   모델을 바꿨다면 브라우저용 모델도 다시 만들고 확인합니다 (저장소 폴더에서).
   ```
   uv run python dashboard/export_model_js.py
   uv run python dashboard/test_forest_ref.py && node dashboard/test_forest.mjs
   ```
2. 화면만 고쳤다면 이것만 실행합니다.
   ```
   python build.py
   ```
