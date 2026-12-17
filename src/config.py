"""프로젝트 전체에서 같이 쓰는 설정을 적어 둔 파일입니다.

원본 파일 위치, 시험은 고장마다 200행, 빼는 고장은 증발기 유량 감소,
모델이 보는 센서 이름과 화면용 한글 이름이 여기 있습니다.
숫자를 바꾸면 학습과 화면이 그 설정을 따라갑니다.
"""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent
WORKSPACE_DIR = PROJECT_DIR.parent

# 원본 CSV는 이 프로젝트 폴더의 한 단계 위에 있다.
DATA_PATH = WORKSPACE_DIR / "FrostByte_2019.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs"
MODEL_PATH = OUTPUT_DIR / "model.joblib"
DATASET_DIR = PROJECT_DIR / "dataset"
TRAIN_CSV = DATASET_DIR / "train" / "train.csv"
TEST_CSV = DATASET_DIR / "test" / "test.csv"

SEED = 42
# 시험 CSV는 고장 클래스마다 이 행 수로 고정한다.
TEST_PER_CLASS = 200
# 증발기 유량 감소 행은 학습과 시험에서 뺀다. 증발기 온도 센서 열은 남긴다.
EXCLUDED_LABEL = "EVAPORATOR_FLOW"

FAULT_ORDER = [
    "NORMAL",
    "CONDENSER_FLOW",
    "NON_CONDENSABLES",
    "REFRIGERANT_LEAK",
]

FAULT_KO = {
    "NORMAL": "정상",
    "CONDENSER_FLOW": "응축기 유량 감소",
    "EVAPORATOR_FLOW": "증발기 유량 감소",
    "NON_CONDENSABLES": "불응축 가스",
    "REFRIGERANT_LEAK": "냉매 누설",
}

# 데이터에 실제로 있는 강도만 예측에 쓴다. 냉매 누설은 SL3, SL4 기록이 없다.
ALLOWED_SL = {
    "NORMAL": (0,),
    "CONDENSER_FLOW": (1, 2, 3, 4),
    "NON_CONDENSABLES": (1, 2, 3, 4),
    "REFRIGERANT_LEAK": (1, 2),
}

# 모델 입력. kW와 COP는 빼 둔다. COP는 증발 열량을 kW로 나눈 값이라 전력을 그대로 알 수 있다.
FEATURE_COLUMNS = [
    "TEI",
    "TEO",
    "TCI",
    "TCO",
    "TEA",
    "TCA",
    "PRC",
    "PRE",
    "TR_dis",
    "T_suc",
    "Tsh_dis",
    "Tsh_suc",
    "TWCD",
    "TWED",
    "TRE",
    "TRC",
    "TO_feed",
    "Cond_Capacity",
    "Evap_Capacity",
]

FEATURE_KO = {
    "TEI": "증발기 입구 물 온도 (°C)",
    "TEO": "증발기 출구 물 온도 (°C)",
    "TCI": "응축기 입구 물 온도 (°C)",
    "TCO": "응축기 출구 물 온도 (°C)",
    "TEA": "증발기 접근온도 (K)",
    "TCA": "응축기 접근온도 (K)",
    "PRC": "응축압력 (bar)",
    "PRE": "저압측 압력 (bar)",
    "TR_dis": "토출온도 (°C)",
    "T_suc": "흡입온도 (°C)",
    "Tsh_dis": "토출 과열도 (K)",
    "Tsh_suc": "흡입 과열도 (K)",
    "TWCD": "응축기 물 온도차 (K)",
    "TWED": "증발기 물 온도차 (K)",
    "TRE": "증발온도 (°C)",
    "TRC": "응축온도 (°C)",
    "TO_feed": "급유온도 (°C)",
    "Cond_Capacity": "응축 열량 (kW)",
    "Evap_Capacity": "증발 열량 (kW)",
}
