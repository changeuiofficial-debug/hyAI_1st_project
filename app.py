"""브라우저에서 결과를 보여주는 화면 파일입니다.

시험 데이터 800행을 모델에 넣었을 때 모델이 고장 위치와 단계를 뭐라고 말했는지,
데이터가 학습용과 시험용으로 어떻게 나뉘었는지, 고장마다 센서 값이 정상과 어떻게 다른지,
시험 성적이 어느 정도인지를 탭으로 보여 줍니다.
설비 그림 탭에서는 냉동기 그림을 누르면, 센서 숫자가 정상값에서 그 고장 값으로 움직입니다.
직접 실행하는 명령은 README에 있습니다.
"""

import json

import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.config import FAULT_KO, MODEL_PATH, OUTPUT_DIR, TEST_CSV, TRAIN_CSV
from src.data import load_kept
from src.diagram import interactive_board
from src.model_rf import diagnose, predict_frame


@st.cache_data(show_spinner=False)
def test_model_output(model_mtime: float) -> pd.DataFrame:
    """시험 CSV 800행을 모델에 넣고, 행마다 모델이 말한 위치와 단계를 표로 만든다."""
    del model_mtime
    bundle = joblib.load(MODEL_PATH)
    test = pd.read_csv(TEST_CSV)
    test["SL"] = test["SL"].astype(int)
    predicted = predict_frame(bundle["fault_model"], bundle["severity_model"], test)
    output = pd.DataFrame(
        {
            "행 번호": test["row_id"].astype(int),
            "정답 위치": test["Label"].map(FAULT_KO),
            "정답 단계": [f"SL{value}" for value in test["SL"]],
            "모델 위치": [FAULT_KO[label] for label in predicted["label"]],
            "모델 단계": [f"SL{int(value)}" for value in predicted["sl"]],
            "위치 1순위": [FAULT_KO[rank[0][0]] for rank in predicted["fault_ranking"]],
            "위치 1순위 확률": [round(float(rank[0][1]), 3) for rank in predicted["fault_ranking"]],
            "위치 2순위": [FAULT_KO[rank[1][0]] for rank in predicted["fault_ranking"]],
            "위치 2순위 확률": [round(float(rank[1][1]), 3) for rank in predicted["fault_ranking"]],
            "위치 1·2순위 차이": [round(float(value), 3) for value in predicted["fault_gap"]],
            "단계 1순위": [
                f"SL{int(rank[0][0])}" for rank in predicted["severity_ranking"]
            ],
            "단계 1순위 확률": [round(float(rank[0][1]), 3) for rank in predicted["severity_ranking"]],
            "단계 2순위": [
                f"SL{int(rank[1][0])}" if len(rank) > 1 else "-"
                for rank in predicted["severity_ranking"]
            ],
            "단계 2순위 확률": [
                round(float(rank[1][1]), 3) if len(rank) > 1 else None
                for rank in predicted["severity_ranking"]
            ],
        }
    )
    output["위치 결과"] = ["맞음" if left == right else "다름" for left, right in zip(output["정답 위치"], output["모델 위치"])]
    output["단계 결과"] = ["맞음" if left == right else "다름" for left, right in zip(output["정답 단계"], output["모델 단계"])]
    return output


@st.cache_data(show_spinner=False)
def test_diagnoses(model_mtime: float) -> list:
    """시험 행마다 반환 함수가 돌려준 위치, 단계, 순위, 확률."""
    del model_mtime
    bundle = joblib.load(MODEL_PATH)
    test = pd.read_csv(TEST_CSV)
    return diagnose(bundle["fault_model"], bundle["severity_model"], test)


# train.py가 만든 outputs 파일과 dataset/allocation.csv를 읽어서 화면에 보여 준다.
st.set_page_config(page_title="증발기 제외 고장 위치 평가", layout="wide")

metrics_path = OUTPUT_DIR / "metrics.json"
if not metrics_path.exists():
    st.error("결과 파일 outputs/metrics.json 이 없습니다. 저장소에 있는 결과 파일이 받아졌는지 확인하세요.")
    st.stop()

metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
split_counts = pd.read_csv(OUTPUT_DIR / "split_counts.csv")
allocation = pd.read_csv(TRAIN_CSV.parent.parent / "allocation.csv")

st.title("데이터 구성과 모델 성능")
st.write(
    "증발기 유량 감소 1,000행은 빼고, 정상·응축기 유량 감소·불응축 가스·냉매 누설만 학습했습니다. "
    "증발기 온도 센서는 다른 고장을 구분하는 측정값이라 입력에 남겨 두었습니다."
)

tab_machine, tab_predict, tab_data, tab_sensor, tab_score = st.tabs(
    ["설비 그림", "예측 확인", "데이터 구성", "센서 변화", "모델 성능"]
)

@st.cache_data(show_spinner=False)
def kept_records() -> pd.DataFrame:
    """증발기 유량 감소를 뺀 원본 기록을 읽어 온다."""
    return load_kept()


# 그림의 자리를 누르면 그 위에 얹힌 센서 숫자가 정상값에서 고장값으로 움직인다.
with tab_machine:
    components.html(interactive_board(kept_records()), height=640, scrolling=False)
    st.caption("정상, 뜨거운 쪽 판, 오른쪽 위 높은 압력, 차가운 쪽 판이나 압축기를 누르면 센서 숫자가 그 값으로 움직입니다.")

# dataset/test/test.csv 전체를 모델에 넣고, 행마다 모델이 출력한 위치와 단계를 보여 준다.
with tab_predict:
    if not MODEL_PATH.exists():
        st.error("모델 파일 outputs/model.joblib 이 없습니다. 저장소에 있는 모델 파일이 받아졌는지 확인하세요.")
    else:
        output = test_model_output(MODEL_PATH.stat().st_mtime)
        diagnoses = test_diagnoses(MODEL_PATH.stat().st_mtime)
        location_hit = int((output["위치 결과"] == "맞음").sum())
        severity_hit = int((output["단계 결과"] == "맞음").sum())
        total = len(output)
        hit_location, hit_severity, total_count = st.columns(3)
        hit_location.metric("위치 맞음", f"{location_hit} / {total}")
        hit_severity.metric("단계 맞음", f"{severity_hit} / {total}")
        total_count.metric("시험 행", f"{total}")
        st.caption("dataset/test/test.csv의 센서만 모델에 넣었습니다. 정답 열은 비교용이고 모델 입력은 아닙니다.")
        view = st.radio("보기", ["전체", "위치 다름", "단계 다름"], horizontal=True)
        shown = output
        if view == "위치 다름":
            shown = output.loc[output["위치 결과"] == "다름"]
        elif view == "단계 다름":
            shown = output.loc[output["단계 결과"] == "다름"]
        st.dataframe(shown, width="stretch", hide_index=True, height=520)
        row_ids = shown["행 번호"].tolist()
        if row_ids:
            chosen_id = st.selectbox("행 번호로 위치·단계 순위 보기", row_ids)
            chosen_index = int(output.index[output["행 번호"] == chosen_id][0])
            chosen = diagnoses[chosen_index]
            st.write(
                f"고장 유형 **{chosen['고장 유형']}**, 고장 심각도 **{chosen['고장 심각도']}**. "
                f"위치 1·2순위 차이 {chosen['위치 1·2순위 차이']:.3f}, "
                f"단계 1·2순위 차이 {chosen['단계 1·2순위 차이']:.3f}."
            )
            left_rank, right_rank = st.columns(2)
            with left_rank:
                st.subheader("위치 순위")
                st.dataframe(pd.DataFrame(chosen["위치 순위"]), width="stretch", hide_index=True)
            with right_rank:
                st.subheader("단계 순위")
                st.dataframe(pd.DataFrame(chosen["단계 순위"]), width="stretch", hide_index=True)
            st.caption("확률은 랜덤 포레스트 나무의 투표 비율입니다. 단계는 앞에서 고른 위치에 있는 단계만 남긴 뒤의 비율입니다.")

# 데이터가 몇 행이고, 시험 200행이 강도별로 어떻게 나뉘었는지 보여 준다.
with tab_data:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("원본", f"{metrics['raw_rows']}행")
    c2.metric("제외", f"{metrics['excluded_rows']}행")
    c3.metric("사용", f"{metrics['kept_rows']}행")
    c4.metric("결측", f"{metrics['missing_cells']}")
    st.image(str(OUTPUT_DIR / "class_counts.png"))
    st.subheader("클래스마다 시험 200행")
    shown = split_counts.rename(
        columns={"name": "클래스", "all": "전체", "train": "학습", "test": "시험"}
    )[["클래스", "전체", "학습", "시험"]]
    st.dataframe(shown, width="stretch", hide_index=True)
    st.subheader("강도별 시험 행 수")
    test_severity = allocation.pivot(index="label", columns="SL", values="test").fillna(0).astype(int)
    test_severity.index = [FAULT_KO[label] for label in test_severity.index]
    test_severity.columns = [f"SL{int(column)}" for column in test_severity.columns]
    st.dataframe(test_severity, width="stretch")
    st.caption("시험 200행은 그 클래스의 원래 강도 개수 비율로 나눴고, 나머지는 학습 CSV에 있습니다.")
    st.caption(
        f"모델 입력 센서는 {len(metrics['features'])}개입니다. "
        "kW, COP, Label, SL과 증발기 유량 감소 클래스는 입력에서 뺐습니다."
    )

# 고장 클래스 중앙값이 정상 중앙값에서 어느 쪽으로 움직였는지 보여 준다.
with tab_sensor:
    st.write(
        "숫자는 그 클래스에 기록된 행의 중앙값입니다. "
        "같은 냉각량과 같은 설정 온도를 맞춰 비교한 값은 아니라서, 운전 조건이 섞인 차이가 함께 들어 있습니다."
    )
    st.image(str(OUTPUT_DIR / "sensor_shift_heatmap.png"))
    st.caption("색과 막대 길이는 정상 표준편차 3배에서 잘랐습니다. 칸 안 숫자와 막대 옆 숫자는 실제 중앙값 차이입니다.")
    st.image(str(OUTPUT_DIR / "sensor_shift_condenser.png"))
    st.image(str(OUTPUT_DIR / "sensor_shift_gas.png"))
    st.image(str(OUTPUT_DIR / "sensor_shift_leak.png"))
    st.caption("막대 오른쪽 숫자는 정상 중앙값에서 그 고장 중앙값으로 바뀐 값입니다. 파랑은 증가, 갈색은 감소입니다.")

# 시험 CSV에서 나온 위치 점수, 혼동행렬, 클래스별 점수, 센서 중요도를 보여 준다.
with tab_score:
    s1, s2, s3 = st.columns(3)
    s1.metric("위치 정확도", f"{metrics['accuracy']:.3f}")
    s2.metric("매크로 F1", f"{metrics['macro_f1']:.3f}")
    s3.metric("고장 행 강도 정확도", f"{metrics['severity_accuracy_on_faults']:.3f}")
    st.caption(f"학습 {metrics['n_train']}행, 시험 {metrics['n_test']}행. 점수는 시험 데이터만 사용했습니다.")
    if "model_comparison" in metrics:
        st.subheader("모델별 성능 비교")
        comparison = pd.DataFrame(metrics["model_comparison"])
        comparison["정확도"] = comparison["정확도"].map(lambda value: round(float(value), 3))
        comparison["매크로 F1"] = comparison["매크로 F1"].map(lambda value: round(float(value), 3))
        st.dataframe(comparison[["순위", "모델", "정확도", "매크로 F1"]], width="stretch", hide_index=True)
        comparison_image = OUTPUT_DIR / "model_comparison.png"
        if comparison_image.exists():
            st.image(str(comparison_image))
        if metrics.get("why_random_forest"):
            st.write(metrics["why_random_forest"])
        st.caption("같은 학습 CSV와 시험 CSV, 같은 센서 19개로 고장 위치만 채점했습니다. 로지스틱 회귀, kNN, SVM은 표준화를 넣었습니다.")
    left, right = st.columns(2)
    with left:
        st.image(str(OUTPUT_DIR / "confusion_matrix.png"))
    with right:
        rows = []
        for label in metrics["labels"]:
            stats = metrics["per_class"][label]
            rows.append(
                {
                    "클래스": FAULT_KO[label],
                    "정밀도": round(stats["precision"], 3),
                    "재현율": round(stats["recall"], 3),
                    "F1": round(stats["f1-score"], 3),
                    "시험 행": int(stats["support"]),
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.image(str(OUTPUT_DIR / "feature_importance.png"))
    st.caption("네 위치를 한 모델이 나눌 때 전체적으로 많이 쓴 센서입니다.")
    by_fault_image = OUTPUT_DIR / "feature_importance_by_fault.png"
    if by_fault_image.exists():
        st.image(str(by_fault_image))
        st.caption("열마다 해당 고장 위치인지 판단할 때 센서를 얼마나 참고했는지입니다. 실제 진단은 네 위치를 한 번에 고르는 모델을 씁니다.")
    severity_image = OUTPUT_DIR / "feature_importance_severity.png"
    if severity_image.exists():
        st.image(str(severity_image))
        st.caption("고장 단계를 나눌 때 많이 쓴 센서입니다.")
