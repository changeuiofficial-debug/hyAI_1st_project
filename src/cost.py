"""칠러 고장의 추가 전기요금을 계산하는 파일입니다.

칠러_추가요금_계산기.ipynb의 고장별 추가 전력량, 요금표, 시간대 계산을 그대로 사용합니다.
고장 종류, 고장 심각도, 날짜를 넣으면 시간당, 하루, 한 달 추가 요금의 최소~최대를 계산합니다.
날짜가 없는 진단 결과에는 2026년 전체 날짜에서 구한 한 달 추가 요금의 최소~최대를 붙입니다.

프로젝트 폴더에서 uv run python -m src.cost 로 실행합니다.
기본 입력은 outputs/diagnose_results.csv 입니다.
다른 CSV를 쓰려면 uv run python -m src.cost 파일경로 를 붙입니다.
날짜를 지정하려면 uv run python -m src.cost --date 2026-07-15 를 붙입니다.
에디터에서 이 파일을 직접 실행해도 됩니다.
"""

import calendar
import csv
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

# 파일만 직접 실행하면 파이썬이 src 폴더만 보아서 프로젝트 폴더를 경로에 넣습니다.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import FAULT_KO, OUTPUT_DIR

# 고장별 추가 전력량 표 (FrostByte_2019.csv 로 계산한 값)
#   (추가 비율 %, 부하 낮을 때 kWh/시간 = 최소, 부하 높을 때 kWh/시간 = 최대)
# 0 은 "정상 운전의 흔들림(약 2%)보다 작아서 구분이 안 됨"이라는 뜻이다.
FAULT_TABLE = {
    "CONDENSER_FLOW": {1: (0.0, 0.0, 0.0), 2: (0.0, 0.0, 0.0), 3: (4.9, 0.41, 1.10), 4: (4.7, 0.32, 1.21)},
    "EVAPORATOR_FLOW": {1: (0.0, 0.0, 0.0), 2: (0.0, 0.0, 0.0), 3: (2.8, 0.16, 0.76), 4: (5.1, 0.41, 1.29)},
    "NON_CONDENSABLES": {1: (6.7, 0.72, 1.31), 2: (18.6, 2.11, 3.26), 3: (21.2, 2.23, 3.92), 4: (30.3, 3.16, 5.46)},
    "REFRIGERANT_LEAK": {
        1: (14.0, 1.10, 3.43),
        2: (54.6, 5.47, None),  # SL2는 낮은 부하만 측정됨 -> 최대는 추정. SL3, SL4는 데이터에 없다
    },
    "NORMAL": {0: (0.0, 0.0, 0.0)},  # 모델이 "NORMAL"이라고 답한 경우 (추가 요금 0원)
}
HIGH_LOAD_NORMAL_KW = 20.8  # 부하 높을 때 정상 전기(kW). 측정 없는 칸의 최대값 추정에 쓴다

# 전력량 요금(원/kWh): 산업용(을) 고압A 선택II, 2025-04-01 기준. 2026년 개편 요금은 반영되지 않았다.
PRICE = {
    "여름": {"경부하": 110.9, "중간부하": 163.8, "최대부하": 245.9},  # 6~8월
    "봄가을": {"경부하": 110.9, "중간부하": 133.4, "최대부하": 164.1},  # 3~5월, 9~10월
    "겨울": {"경부하": 117.9, "중간부하": 164.0, "최대부하": 221.5},  # 11~2월
}

# 시간대표 (0시~23시, 한 글자가 한 시간)  L=경부하  M=중간부하  P=최대부하
# [미확인] 개편 전 표를 기억에 의존해 적었다. 한전 요금표와 꼭 대조할 것.
HOURS = {
    "여름": "LLLLLLLLLMMPMPPPPPMMMMML",
    "봄가을": "LLLLLLLLLMMPMPPPPPMMMMML",
    "겨울": "LLLLLLLLLMPPMMMMMPPPMMPL",
}
BAND_NAME = {"L": "경부하", "M": "중간부하", "P": "최대부하"}

# 진단 결과의 한글 고장 이름도 계산에 넣을 수 있게 한다.
FAULT_ALIAS = {korean: english for english, korean in FAULT_KO.items()}
FAULT_ALIAS.update(
    {
        "응축기 물 유량 감소": "CONDENSER_FLOW",
        "증발기 물 유량 감소": "EVAPORATOR_FLOW",
        "비응축성 가스(질소) 유입": "NON_CONDENSABLES",
        "냉매 누출": "REFRIGERANT_LEAK",
    }
)

RANGE_YEAR = 2026
DEFAULT_INPUT = OUTPUT_DIR / "diagnose_results.csv"
OUTPUT_PATH = OUTPUT_DIR / "cost_results.csv"

COST_COLUMNS = [
    "시간당 요금 최소(원)",
    "시간당 요금 최대(원)",
    "하루 요금 최소(원)",
    "하루 요금 최대(원)",
    "한 달 요금 최소(원)",
    "한 달 요금 최대(원)",
]


def get_season(month):
    """월(1~12) -> 계절 이름"""
    if month in (6, 7, 8):
        return "여름"
    if month in (11, 12, 1, 2):
        return "겨울"
    return "봄가을"


def hour_bands(day):
    """그 날짜의 0~23시가 각각 경부하(L)/중간(M)/최대(P) 중 무엇인지 목록으로 돌려준다."""
    bands = list(HOURS[get_season(day.month)])
    weekday = day.weekday()  # 월=0 ... 토=5, 일=6
    if weekday == 6:  # 일요일: 하루 종일 경부하
        return ["L"] * 24
    if weekday == 5:  # 토요일: 최대부하를 중간부하로
        return ["M" if band == "P" else band for band in bands]
    return bands  # 공휴일은 구분하지 않는다


def find_fault(fault):
    """입력한 고장 이름이 표에 있는지 확인한다. 한글 이름과 영문 이름을 모두 받는다."""
    text = str(fault).strip()
    name = FAULT_ALIAS.get(text, text.upper())
    if name not in FAULT_TABLE:
        known = " / ".join(list(FAULT_TABLE) + list(FAULT_KO.values()))
        raise ValueError("모르는 고장 이름: '%s' (%s)" % (fault, known))
    return name


def to_sl(value):
    """'2', 2, 'SL2' -> 2. 비어 있으면 0."""
    text = str(value).strip().upper().replace("SL", "")
    if text.lower() in ("", "nan", "none"):
        return 0
    return int(float(text))


def parse_date(text):
    """'2026-07-15', '2026/7/15', '2026.7.15' 모두 읽는다."""
    text = str(text).strip().replace("/", "-").replace(".", "-")
    return datetime.strptime(text, "%Y-%m-%d").date()


def calculate(fault, sl, day):
    """고장, SL, 날짜(date) -> 최소/최대 요금이 담긴 dict"""
    name = find_fault(fault)
    sl = to_sl(sl)
    if name == "NORMAL":
        sl = 0
    if sl not in FAULT_TABLE[name]:
        raise ValueError(
            "%s 는 SL %s 값이 데이터에 없다 (있는 SL: %s)"
            % (name, sl, ", ".join(str(s) for s in FAULT_TABLE[name]))
        )
    pct, kwh_min, kwh_max = FAULT_TABLE[name][sl]

    notes = []
    if kwh_max is None:  # 높은 부하는 측정이 없어서 비율로 추정
        kwh_max = round(pct * HIGH_LOAD_NORMAL_KW / 100, 2)
        notes.append("최대는 측정이 없어 추정한 값")

    season = get_season(day.month)
    price = PRICE[season]
    bands = hour_bands(day)
    avg_price = sum(price.values()) / 3  # 세 단가의 평균
    days_in_month = calendar.monthrange(day.year, day.month)[1]

    def cost(kwh):
        per_hour = kwh * avg_price  # 시간당
        per_day = sum(kwh * price[BAND_NAME[band]] for band in bands)  # 하루: 24시간 전부
        per_month = per_day * days_in_month  # 한 달: 하루 x 일수
        return round(per_hour), round(per_day), round(per_month)

    hour_lo, day_lo, month_lo = cost(kwh_min)  # 최소 = 부하 낮을 때
    hour_hi, day_hi, month_hi = cost(kwh_max)  # 최대 = 부하 높을 때

    if pct == 0 and name != "NORMAL":
        notes.append("측정 오차 범위라 0으로 처리")
    if (name, sl) == ("REFRIGERANT_LEAK", 2):
        notes.append("가장 낮은 부하만 측정 - 실제보다 클 수 있음")
    if day.weekday() == 6:
        notes.append("일요일: 전 시간 경부하")
    elif day.weekday() == 5:
        notes.append("토요일: 최대부하를 중간부하로")
    notes.append("시간대표 미확인")

    return {
        "고장": name,
        "고장 유형": FAULT_KO.get(name, name),
        "SL": sl,
        "날짜": day.isoformat(),
        "계절": season,
        "추가비율(%)": pct,
        "시간당 요금 최소(원)": hour_lo,
        "시간당 요금 최대(원)": hour_hi,
        "하루 요금 최소(원)": day_lo,
        "하루 요금 최대(원)": day_hi,
        "그 달 일수": days_in_month,
        "한 달 요금 최소(원)": month_lo,
        "한 달 요금 최대(원)": month_hi,
        "시간당 전력량 최소(kWh)": kwh_min,
        "시간당 전력량 최대(kWh)": kwh_max,
        "비고": " / ".join(notes),
    }


def compare(first, second):
    """1순위(예측)와 2순위(정답이라고 가정)의 calculate 결과를 받아 예측 오차를 구한다.
    오차 = 1순위 요금 - 2순위 요금. 같은 부하(최소끼리, 최대끼리)로 비교한다."""
    out = {"2순위 고장": second["고장"], "2순위 SL": second["SL"]}
    for col in COST_COLUMNS:
        out["2순위 " + col] = second[col]
    for name in ("시간당", "하루", "한 달"):
        for kind in ("최소", "최대"):
            out["%s 오차 %s(원)" % (name, kind)] = (
                first["%s 요금 %s(원)" % (name, kind)] - second["%s 요금 %s(원)" % (name, kind)]
            )
    for kind in ("최소", "최대"):
        base = second["하루 요금 %s(원)" % kind]
        diff = out["하루 오차 %s(원)" % kind]
        out["오차율 %s(%%)" % kind] = round(diff / base * 100, 1) if base else None
    extra = [
        note
        for note in second["비고"].split(" / ")
        if note != "시간대표 미확인" and not note.startswith(("토요일", "일요일"))
    ]
    out["2순위 비고"] = " / ".join(extra)
    return out


def days_of_year(year):
    """그 해의 1월 1일부터 12월 31일까지 날짜를 돌려준다."""
    day = date(year, 1, 1)
    end = date(year, 12, 31)
    while day <= end:
        yield day
        day += timedelta(days=1)


def monthly_range(fault, sl, year=RANGE_YEAR):
    """그 해의 모든 날짜로 계산한 한 달 추가 요금 중 가장 작은 값과 가장 큰 값을 돌려준다."""
    lows = []
    highs = []
    name = find_fault(fault)
    stage = 0 if name == "NORMAL" else to_sl(sl)
    for day in days_of_year(year):
        result = calculate(name, stage, day)
        lows.append(result["한 달 요금 최소(원)"])
        highs.append(result["한 달 요금 최대(원)"])
    return min(lows), max(highs)


def read_csv_rows(path):
    """진단 결과 CSV와 노트북 입력 CSV를 읽는다.

    진단 결과의 열은 행 번호, 고장 유형, 고장 심각도이다.
    노트북 입력의 열은 고장, SL, 날짜, 고장2, SL2이다.
    """
    raw = Path(path).read_bytes()
    text = None
    for encoding in ("utf-8-sig", "cp949"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            text = None
    if text is None:
        raise ValueError("CSV 글자 인코딩을 알 수 없다. utf-8 로 저장해 주세요.")

    reader = csv.DictReader(text.splitlines())
    fields = reader.fieldnames or []
    rows = []
    if "고장 유형" in fields:
        for row in reader:
            rows.append(
                {
                    "행 번호": row.get("행 번호", ""),
                    "고장": row.get("고장 유형", ""),
                    "SL": row.get("고장 심각도", ""),
                    "날짜": row.get("날짜", ""),
                    "고장2": "",
                    "SL2": "",
                }
            )
        return rows, "진단 결과"

    if "고장" not in fields:
        raise ValueError("CSV에 '고장 유형' 또는 '고장' 열이 없습니다.")
    for row in reader:
        rows.append(
            {
                "행 번호": row.get("행 번호", ""),
                "고장": row.get("고장", ""),
                "SL": row.get("SL", ""),
                "날짜": row.get("날짜", ""),
                "고장2": row.get("고장2") or "",
                "SL2": row.get("SL2") or "",
            }
        )
    return rows, "요금 입력"


def calculate_rows(rows, fixed_day=None):
    """입력 행마다 추가 요금을 계산한다. 날짜가 없으면 한 해 전체의 한 달 요금 범위를 구한다."""
    results = []
    for number, row in enumerate(rows, start=1):
        result = {"행 번호": row["행 번호"]} if str(row["행 번호"]).strip() else {}
        try:
            date_text = str(row["날짜"]).strip()
            day = fixed_day or (parse_date(date_text) if date_text else None)
            stage = to_sl(row["SL"])
            if day is None:
                low, high = monthly_range(row["고장"], stage)
                name = find_fault(row["고장"])
                if name == "NORMAL":
                    stage = 0
                result.update(
                    {
                        "고장": name,
                        "고장 유형": FAULT_KO.get(name, name),
                        "SL": stage,
                        "기간": f"{RANGE_YEAR}년 전체",
                        "한 달 요금 최소(원)": low,
                        "한 달 요금 최대(원)": high,
                    }
                )
                if name != "NORMAL" and low == 0 and high == 0:
                    result["비고"] = "측정 오차 범위라 0으로 처리"
                elif (name, stage) == ("REFRIGERANT_LEAK", 2):
                    result["비고"] = "최대는 측정이 없어 추정한 값 / 가장 낮은 부하만 측정 - 실제보다 클 수 있음"
                else:
                    result["비고"] = "시간대표 미확인"
            else:
                first = calculate(row["고장"], stage, day)
                if str(row["고장2"]).strip():
                    second = calculate(row["고장2"], to_sl(row["SL2"]), day)
                    first.update(compare(first, second))
                result.update(first)
        except Exception as error:
            result.update(
                {
                    "고장": row["고장"],
                    "고장 유형": row["고장"],
                    "SL": row["SL"],
                    "비고": "오류: %s" % error,
                }
            )
            print("  ! %d번째 줄 오류: %s" % (number, error))
        results.append(result)
    return results


def money_range(row, name):
    low = row.get(name + " 최소(원)")
    high = row.get(name + " 최대(원)")
    if low is None or high is None or low == "":
        return ""
    return "{:,} ~ {:,}".format(int(low), int(high))


def save_results(results, path):
    """계산 결과를 CSV로 저장한다."""
    columns = []
    for row in results:
        for key in row:
            if key not in columns:
                columns.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)


def parse_args(argv):
    """입력 CSV 경로와 지정 날짜를 읽는다."""
    csv_path = None
    fixed_day = None
    index = 0
    while index < len(argv):
        argument = argv[index]
        if argument == "--date":
            if index + 1 >= len(argv):
                raise ValueError("--date 뒤에 날짜를 적어 주세요. 예: --date 2026-07-15")
            fixed_day = parse_date(argv[index + 1])
            index += 2
            continue
        if argument.startswith("--date="):
            fixed_day = parse_date(argument.split("=", 1)[1])
            index += 1
            continue
        if csv_path is None:
            csv_path = Path(argument)
            index += 1
            continue
        raise ValueError("알 수 없는 입력: %s" % argument)
    return csv_path or DEFAULT_INPUT, fixed_day


def print_results(results, dated):
    """터미널에 고장별 추가 요금을 보여 준다."""
    if dated:
        header = f"{'행 번호':>8}  {'고장 유형':<12} {'심각도':<6} {'날짜':<10} {'시간당(원)':>18} {'하루(원)':>20} {'한 달(원)':>22}"
        print(header)
        for row in results:
            stage = row.get("SL", "")
            stage_text = f"SL{stage}" if str(stage).isdigit() else str(stage)
            print(
                f"{str(row.get('행 번호', '')):>8}  {str(row.get('고장 유형', '')):<12} {stage_text:<6} "
                f"{str(row.get('날짜', '')):<10} {money_range(row, '시간당 요금'):>18} "
                f"{money_range(row, '하루 요금'):>20} {money_range(row, '한 달 요금'):>22}"
            )
        return

    print(f"{'행 번호':>8}  {'고장 유형':<12} {'심각도':<6} {'한 달 추가 요금(원)':>24}")
    for row in results:
        stage = row.get("SL", "")
        stage_text = f"SL{stage}" if str(stage).isdigit() else str(stage)
        print(
            f"{str(row.get('행 번호', '')):>8}  {str(row.get('고장 유형', '')):<12} {stage_text:<6} "
            f"{money_range(row, '한 달 요금'):>24}"
        )


def print_summary(results):
    """고장 유형과 심각도별로 한 달 추가 요금을 한 번씩 보여 준다."""
    seen = {}
    for row in results:
        if "한 달 요금 최소(원)" not in row:
            continue
        key = (row.get("고장 유형", ""), row.get("SL", ""))
        seen.setdefault(key, row)
    print("고장 유형과 심각도별 한 달 추가 요금")
    print(f"{'고장 유형':<12} {'심각도':<6} {'한 달 추가 요금(원)':>24}")
    for (name, stage), row in seen.items():
        stage_text = f"SL{stage}" if str(stage).isdigit() else str(stage)
        print(f"{str(name):<12} {stage_text:<6} {money_range(row, '한 달 요금'):>24}")


def main():
    """CSV의 고장 유형과 심각도로 추가 전기요금을 계산해 터미널과 파일에 남긴다."""
    csv_path, fixed_day = parse_args(sys.argv[1:])
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV 파일이 없습니다: {csv_path}")

    rows, kind = read_csv_rows(csv_path)
    results = calculate_rows(rows, fixed_day)
    dated = fixed_day is not None or any(str(row["날짜"]).strip() for row in rows)

    save_results(results, OUTPUT_PATH)

    print(f"입력 파일: {csv_path}")
    print(f"입력 형식: {kind}")
    print(f"입력 행 수: {len(results)}")
    print("계산 기준: 칠러_추가요금_계산기.ipynb 와 같은 추가 전력량, 요금표, 시간대")
    if dated:
        if fixed_day is not None:
            print(f"계산 날짜: {fixed_day.isoformat()}")
    else:
        print(f"계산 기간: {RANGE_YEAR}년 전체 날짜의 한 달 추가 요금 최소~최대")
    print()
    print_results(results, dated)
    print()
    print_summary(results)
    print()
    print(f"결과 저장: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
