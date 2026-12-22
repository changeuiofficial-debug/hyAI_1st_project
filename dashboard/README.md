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

### 리플레이 모드

오른쪽 위 **[리플레이]** 를 누르면 `replay_data/test_timeseries_score.csv` (349행, 2026-01-05 ~ 01-07, 10분 간격)를 **0.5초에 한 행**씩 재생합니다.

데이터는 고장별 **시나리오 3개**로 나뉘어 있고, 리플레이 칸 위쪽 버튼으로 고릅니다. 각 시나리오는 정상 2시간(12행)으로 시작해 **고장의 마지막 행에서 끝납니다.**

| 시나리오 | 구간 | 행 |
|---|---|---|
| 응축기 유량 | 1/5 19:20 ~ 1/6 05:20 (SL4로 끝) | 61 |
| 불응축 가스 | 1/6 13:30 ~ 23:40 (SL4로 끝) | 62 |
| 냉매 누설 | 1/7 07:50 ~ 18:00 (SL2로 끝) | 62 |

누적 추가 요금과 고장 시간은 시나리오마다 0에서 다시 셉니다.

| 조작 | 동작 |
|---|---|
| ▶ / Space | 재생 · 일시정지 |
| ×1 ×2 ×4 | 재생 속도 |
| 타임라인 누르기·끌기 / ← → | 그 시점으로 이동 · 한 행씩 이동 |
| 초기화 | 처음부터 다시 |

- 행마다 센서 → 모델 진단 → 추가 요금 → 경고등 → 3D 색이 바뀝니다. 정상 기준은 그 행의 운전점(TEI·TCI)에 가장 가까운 FrostByte 정상 중앙값입니다.
- 3D 아래 **타임라인**: 위 두 줄은 정답·모델 판정(초기·진행·심각 색), ▼는 **모델이 틀린 행**(빨강 = 고장 종류 틀림, 주황 = 단계(SL)만 틀림), 아래 그래프는 누적 추가 요금(선 = 중간값, 띠 = 최소~최대)입니다. 이 데이터에서 모델은 349행 중 334행을 맞혔고, 틀린 행은 주로 응축기 유량 SL1·SL2입니다.
- 누적 추가 요금은 모델 판정 기준으로 행 간격(10분) × 그 시각 단가를 더한 값입니다.
- `Source = synthetic_fault` 행에는 '합성 데이터' 배지가 붙습니다.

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
├─ precompute_replay.py replay.json 생성 (행마다 모델 판정 · 운전점별 정상값)
├─ replay.json          precompute_replay.py 결과
├─ replay_data/         리플레이 원본 CSV
├─ build.py             template + three.js + data.json → chiller_dashboard.html
├─ vendor/three.min.js  three.js r159 (MIT)
├─ vendor/Pretendard-*.subset.woff2  Pretendard 1.3.9 SemiBold·Bold·ExtraBold, 한글 2,350자 서브셋 (SIL OFL 1.1, vendor/Pretendard-LICENSE.txt)
└─ chiller_dashboard.html  완성본
```

1. `data.json`을 다시 만들 때만 필요합니다. `FrostByte_2019.csv`가 필요합니다(저장소 폴더 또는 그 바로 위 폴더에 둡니다).

   **hyAI_1st_project 저장소 안의 `dashboard/` 에서 쓸 때** (저장소 폴더에서 실행):
   ```
   uv sync
   uv run python dashboard/precompute.py
   uv run python dashboard/precompute_replay.py dashboard/replay_data/test_timeseries_score.csv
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
2. 화면만 고쳤다면 이것만 실행합니다.
   ```
   python build.py
   ```
