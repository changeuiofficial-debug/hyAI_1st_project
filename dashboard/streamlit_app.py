"""우리 고장 진단 모델이 '지금 판정하는 모습'을 보여 주는 Streamlit 화면입니다.

저장된 모델(outputs/*.joblib)을 불러서, 화면에서 값을 바꿀 때마다 그 자리에서 모델에 넣고 판정을 받습니다.
미리 계산한 결과를 읽어 오는 것이 아니라 매번 모델이 직접 풉니다.

탭 세 개:
1. 고장을 키워 보기 — 운전 조건과 고장을 고르고 고장 정도(SL)를 올리면, 센서 값이 바뀌고 모델 판정이 따라 바뀝니다.
   센서 값을 표에서 직접 고쳐 넣어 볼 수도 있습니다.
2. 시간 순서로 돌려 보기 — replay_data/test_timeseries_score.csv를 10분 간격 기록처럼 한 줄씩 모델에 넣습니다.
3. 시험 800개 채점 — dataset/test/test.csv 800행을 지금 고른 모델로 다시 풀고 채점합니다.

실행 (프로젝트 폴더에서):
    uv run streamlit run dashboard/streamlit_app.py
"""

import sys
import time
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

from src.config import ALLOWED_SL, FAULT_KO, FEATURE_COLUMNS, FEATURE_KO, TEST_CSV, TRAIN_CSV  # noqa: E402
from src.model_rf import predict_frame  # noqa: E402

REPLAY_CSV = HERE / "replay_data" / "test_timeseries_score.csv"
MODELS = {
    "min_samples_leaf=1 모델 (model_leaf1.joblib)": REPO / "outputs" / "model_leaf1.joblib",
    "기본 모델 (model.joblib)": REPO / "outputs" / "model.joblib",
}
CLASSES = ["NORMAL", "CONDENSER_FLOW", "NON_CONDENSABLES", "REFRIGERANT_LEAK"]
FAULTS = CLASSES[1:]
COLOR = {"NORMAL": "#3fb27f", "CONDENSER_FLOW": "#f08a4b", "NON_CONDENSABLES": "#8a7cf0", "REFRIGERANT_LEAK": "#4b9bf0"}
TEI_POINTS = [5, 10, 15]
TCI_POINTS = [23, 28, 33]

st.set_page_config(page_title="칠러 고장 진단 모델 · 실시간 판정", page_icon="❄️", layout="wide")
st.markdown(
    """
<style>
.verdict{border-radius:14px;padding:16px 20px;margin:4px 0 10px;border:1px solid rgba(128,128,128,.25)}
.verdict .k{font-size:13px;opacity:.7;margin-bottom:2px}
.verdict .v{font-size:30px;font-weight:800;line-height:1.2}
.verdict .s{font-size:14px;opacity:.85;margin-top:4px}
.ok{color:#3fb27f;font-weight:700}.ng{color:#e5534b;font-weight:700}.warn{color:#e0a030;font-weight:700}
</style>
""",
    unsafe_allow_html=True,
)


# ── 데이터와 모델 ──────────────────────────────────────────────


@st.cache_resource(show_spinner="모델을 불러오는 중…")
def load_model(path: str):
    bundle = joblib.load(path)
    return bundle["fault_model"], bundle["severity_model"]


def op_key(tei: float, tci: float) -> tuple[int, int]:
    """기록의 입구 물 온도를 가장 가까운 운전점(5/10/15, 23/28/33)으로 묶는다."""
    return (min(TEI_POINTS, key=lambda v: abs(v - tei)), min(TCI_POINTS, key=lambda v: abs(v - tci)))


@st.cache_data(show_spinner=False)
def sensor_tables():
    """학습 데이터만으로 운전점·고장·단계별 센서 중앙값과, 정상 기록이 평소 흔들리는 폭(σ)을 만든다.

    대표 상태는 '그 운전점에서 실제로 그 고장이 났던 학습 기록들의 중앙값'이다. 학습 데이터 9개 운전점 × 11개 상태 전부에 기록이 있다.
    """
    train = pd.read_csv(TRAIN_CSV)
    keys = [op_key(a, b) for a, b in zip(train["TEI"], train["TCI"])]
    train["op"] = keys
    normal = train[train["Label"] == "NORMAL"]
    normal_med = normal.groupby("op")[FEATURE_COLUMNS].median()
    dev = train[FEATURE_COLUMNS] - normal_med.loc[train["op"]].to_numpy()
    dev["Label"], dev["SL"] = train["Label"].to_numpy(), train["SL"].astype(int).to_numpy()
    shift = dev.groupby(["Label", "SL"])[FEATURE_COLUMNS].median()  # 그 운전점에 기록이 없을 때만 쓰는 예비값
    spread = dev[dev["Label"] == "NORMAL"][FEATURE_COLUMNS].std()
    state_med = train.groupby(["op", "Label", "SL"])[FEATURE_COLUMNS].median()
    return normal_med, shift, spread, state_med


@st.cache_data(show_spinner=False)
def load_test():
    test = pd.read_csv(TEST_CSV)
    test["SL"] = test["SL"].astype(int)
    return test


@st.cache_data(show_spinner=False)
def load_replay():
    df = pd.read_csv(REPLAY_CSV)
    df["SL"] = df["SL"].astype(int)
    return df


def judge(models, frame: pd.DataFrame) -> dict:
    """한 행 이상을 모델에 넣고, 화면에 쓰기 좋은 모양으로 돌려준다."""
    fm, sm = models
    p = predict_frame(fm, sm, frame)
    order = [p["fault_classes"].index(c) for c in CLASSES]
    return {
        "label": [str(v) for v in p["label"]],
        "sl": [int(v) for v in p["sl"]],
        "proba": p["fault_proba"][:, order],
        "sl_rank": p["severity_ranking"],
    }


def name(label: str, sl: int) -> str:
    return "정상" if label == "NORMAL" else f"{FAULT_KO[label]} SL{sl}"


def verdict_box(title: str, label: str, sl: int, conf: float | None, note: str = ""):
    sub = (f"확신 {conf * 100:.0f}% " if conf is not None else "") + note
    st.markdown(
        f"""<div class="verdict" style="border-left:6px solid {COLOR[label]}">
<div class="k">{title}</div><div class="v" style="color:{COLOR[label]}">{name(label, sl)}</div>
<div class="s">{sub}</div></div>""",
        unsafe_allow_html=True,
    )


def proba_chart(proba: np.ndarray, height: int = 170):
    data = pd.DataFrame({"고장": [FAULT_KO[c] for c in CLASSES], "확률": proba, "key": CLASSES})
    bars = (
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            y=alt.Y("고장:N", sort=None, title=None),
            x=alt.X("확률:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title=None),
            color=alt.Color("key:N", scale=alt.Scale(domain=CLASSES, range=[COLOR[c] for c in CLASSES]), legend=None),
            tooltip=["고장", alt.Tooltip("확률:Q", format=".1%")],
        )
    )
    text = bars.mark_text(align="left", dx=4).encode(text=alt.Text("확률:Q", format=".0%"), color=alt.value("#888"))
    st.altair_chart((bars + text).properties(height=height), width="stretch")


def sensor_table(values: pd.Series, normal: pd.Series, spread: pd.Series) -> pd.DataFrame:
    z = (values - normal) / spread.replace(0, np.nan)
    out = pd.DataFrame(
        {
            "센서": [FEATURE_KO[c] for c in FEATURE_COLUMNS],
            "값": values.round(2).to_numpy(),
            "정상": normal.round(2).to_numpy(),
            "정상과 차이(σ)": z.round(1).to_numpy(),
        },
        index=FEATURE_COLUMNS,
    )
    return out


# ── 화면 ──────────────────────────────────────────────────────

with st.sidebar:
    st.header("모델")
    choices = [k for k, v in MODELS.items() if v.exists()]
    if not choices:
        st.error("outputs 폴더에 모델 파일(.joblib)이 없습니다.")
        st.stop()
    model_name = st.radio("어떤 모델로 판정할까요?", choices)
    models = load_model(str(MODELS[model_name]))
    st.caption(
        "랜덤 포레스트 두 개를 씁니다. 먼저 **어떤 고장인지**(정상·응축기 유량·불응축 가스·냉매 누설) 고르고, "
        "고장이면 **얼마나 심한지**(SL)를 고릅니다. 입력은 센서 19개뿐이고, kW·COP·정답은 넣지 않습니다."
    )

st.title("칠러 고장 진단 모델 · 실시간 판정")
st.write("값을 바꿀 때마다 저장된 모델에 그 자리에서 넣고 판정을 받습니다. 미리 계산해 둔 결과가 아닙니다.")

normal_med, shift, spread, state_med = sensor_tables()
tab_grow, tab_time, tab_test = st.tabs(["① 고장을 키워 보기", "② 시간 순서로 돌려 보기", "③ 시험 800개 채점"])

# ① 고장을 키워 보기 ──────────────────────────────────────────
with tab_grow:
    c1, c2, c3 = st.columns([1, 1, 1.4])
    tei = c1.select_slider("증발기 입구 물 온도 (°C)", TEI_POINTS, value=10)
    tci = c2.select_slider("응축기 입구 물 온도 (°C)", TCI_POINTS, value=28)
    fault = c3.radio("넣어 볼 고장", FAULTS, format_func=lambda c: FAULT_KO[c], horizontal=True)
    max_sl = max(ALLOWED_SL[fault])
    level = st.slider(
        f"고장 정도 — 0은 정상, {max_sl}는 가장 심함 (SL 사이 값은 두 단계의 중간)",
        0.0, float(max_sl), 0.0, 0.25,
    )

    # 고장 정도 → 센서 값: 이 운전점에서 그 고장·단계였던 학습 기록의 중앙값. 단계 사이(예: 1.5)는 두 단계를 섞는다.
    base = normal_med.loc[[(tei, tci)]].iloc[0]

    def state_at(sl: int) -> pd.Series:
        key = ((tei, tci), "NORMAL" if sl == 0 else fault, sl)
        if key in state_med.index:
            return state_med.loc[key]
        return base + shift.loc[(key[1], sl)]

    def blend(s: float) -> pd.Series:
        lo, hi = int(np.floor(s)), int(np.ceil(s))
        return (1 - (s - lo)) * state_at(lo) + (s - lo) * state_at(hi)

    values = blend(level)

    with st.expander("센서 값 직접 고쳐 넣어 보기", expanded=False):
        st.caption("표의 '값' 칸을 고치면 그 값으로 다시 판정합니다. 위 슬라이더를 움직이면 다시 처음 값으로 돌아갑니다.")
        edit_key = f"edit-{tei}-{tci}-{fault}-{level}"
        edited = st.data_editor(
            pd.DataFrame({"센서": [FEATURE_KO[c] for c in FEATURE_COLUMNS], "값": values.round(3).to_numpy()}, index=FEATURE_COLUMNS),
            disabled=["센서"], key=edit_key, width="stretch", height=420,
        )
        values = pd.Series(edited["값"].astype(float).to_numpy(), index=FEATURE_COLUMNS)

    res = judge(models, values.to_frame().T)
    label, sl, proba = res["label"][0], res["sl"][0], res["proba"][0]
    truth_label, truth_sl = ("NORMAL", 0) if level == 0 else (fault, int(round(level)))

    left, right = st.columns([1, 1.25])
    with left:
        hit = label == truth_label and sl == truth_sl
        mark = '<span class="ok">넣은 상태와 같음</span>' if hit else (
            '<span class="warn">고장은 맞고 단계만 다름</span>' if label == truth_label else '<span class="ng">넣은 상태와 다름</span>')
        verdict_box("모델 판정", label, sl, float(proba.max()), "· " + mark)
        st.caption(f"넣은 상태: **{name(truth_label, truth_sl)}**" + (" (가장 가까운 단계)" if level % 1 else ""))
        st.markdown("**어떤 고장일까 — 모델이 준 확률**")
        proba_chart(proba)
        if label != "NORMAL":
            st.markdown("**얼마나 심할까 — 단계 확률**")
            sl_df = pd.DataFrame(res["sl_rank"][0], columns=["단계", "확률"]).sort_values("단계")
            sl_df["단계"] = "SL" + sl_df["단계"].astype(str)
            st.altair_chart(
                alt.Chart(sl_df).mark_bar(color=COLOR[label], cornerRadiusEnd=4)
                .encode(x=alt.X("단계:N", title=None), y=alt.Y("확률:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title=None))
                .properties(height=150),
                width="stretch",
            )
    with right:
        st.markdown("**센서 값 — 정상에서 많이 벗어난 순서**")
        table = sensor_table(values, base, spread)
        table = table.reindex(table["정상과 차이(σ)"].abs().sort_values(ascending=False).index)
        st.dataframe(
            table.style.background_gradient(subset=["정상과 차이(σ)"], cmap="RdBu_r", vmin=-6, vmax=6).format(
                {"값": "{:.2f}", "정상": "{:.2f}", "정상과 차이(σ)": "{:+.1f}"}),
            hide_index=True, width="stretch", height=560,
        )
        st.caption("σ = 같은 운전 조건의 정상 기록이 평소 흔들리는 폭. ±3σ를 넘으면 정상에서는 거의 안 나오는 값입니다.")

    # 고장 정도를 0부터 끝까지 올렸을 때 판정이 어떻게 바뀌는지 한눈에
    st.markdown("**고장 정도를 0부터 끝까지 올리면 — 모델 판정의 변화**")
    steps = np.round(np.arange(0, max_sl + 1e-9, 0.25), 2)
    sweep = judge(models, pd.DataFrame([blend(s) for s in steps])[FEATURE_COLUMNS])
    sweep_df = pd.DataFrame(sweep["proba"], columns=[FAULT_KO[c] for c in CLASSES])
    sweep_df["고장 정도"] = steps
    long = sweep_df.melt("고장 정도", var_name="고장", value_name="확률")
    line = (
        alt.Chart(long).mark_line(point=True)
        .encode(
            x=alt.X("고장 정도:Q", scale=alt.Scale(domain=[0, max_sl]), axis=alt.Axis(tickMinStep=0.5)),
            y=alt.Y("확률:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            color=alt.Color("고장:N", scale=alt.Scale(domain=[FAULT_KO[c] for c in CLASSES], range=[COLOR[c] for c in CLASSES])),
            tooltip=["고장 정도", "고장", alt.Tooltip("확률:Q", format=".1%")],
        )
    )
    now = alt.Chart(pd.DataFrame({"고장 정도": [level]})).mark_rule(color="#888", strokeDash=[4, 3]).encode(x="고장 정도:Q")
    st.altair_chart((line + now).properties(height=230), width="stretch")
    st.caption("센서 값은 이 운전 조건에서 그 고장이 났던 학습 기록들의 중앙값(대표 상태)입니다. 기록 한 줄보다 깔끔해서 실제보다 맞히기 쉽습니다. SL 사이 값은 두 단계를 섞은 가상의 상태입니다.")

# ② 시간 순서로 돌려 보기 ──────────────────────────────────────
with tab_time:
    df = load_replay()
    scenes = {}
    for f in FAULTS:
        idx = df.index[df["Label"] == f]
        if len(idx):
            scenes[f] = (max(0, idx.min() - 12), idx.max())  # 고장 2시간 전(10분 × 12)부터 고장 끝까지
    sc = st.radio("장면", list(scenes), format_func=lambda c: FAULT_KO[c], horizontal=True, key="scene")
    a, b = scenes[sc]
    part = df.loc[a:b].reset_index(drop=True)
    out = judge(models, part)
    part["모델"] = out["label"]
    part["모델 SL"] = out["sl"]
    part["확신"] = out["proba"].max(axis=1)
    part["결과"] = np.where(
        (part["모델"] == part["Label"]) & ((part["Label"] == "NORMAL") | (part["모델 SL"] == part["SL"])), "맞음",
        np.where(part["모델"] == part["Label"], "단계만 다름", "고장을 잘못 짚음"),
    )

    if "pos" not in st.session_state or st.session_state.get("pos_scene") != sc:
        st.session_state.pos, st.session_state.pos_scene = 0, sc
    cplay, cspeed, cslider = st.columns([0.8, 1, 4])
    play = cplay.button("▶ 재생", width="stretch")
    speed = cspeed.select_slider("속도", ["느리게", "보통", "빠르게"], value="보통", label_visibility="collapsed")
    pos = cslider.slider("시각", 0, len(part) - 1, key="pos", label_visibility="collapsed")

    view = st.empty()  # 제목·띠·판정 상자를 한 덩어리로 그려서 함께 바뀌게 한다

    def strip_chart(upto: int):
        t = part.assign(i=range(len(part)))
        rows = pd.concat([
            pd.DataFrame({"i": t["i"], "줄": "실제 상태", "고장": t["Label"].map(FAULT_KO), "결과": "맞음"}),
            pd.DataFrame({"i": t["i"], "줄": "모델 판정", "고장": t["모델"].map(FAULT_KO), "결과": t["결과"]}),
        ])
        rows["보임"] = rows["i"] <= upto
        rows = rows[rows["보임"]]
        base_c = alt.Chart(rows).encode(
            x=alt.X("i:Q", scale=alt.Scale(domain=[-0.5, len(part) - 0.5]), axis=None),
            y=alt.Y("줄:N", sort=["실제 상태", "모델 판정"], title=None),
        )
        cells = base_c.mark_square(size=140).encode(
            color=alt.Color("고장:N", scale=alt.Scale(domain=[FAULT_KO[c] for c in CLASSES], range=[COLOR[c] for c in CLASSES]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["줄", "고장", "결과"],
        )
        miss = alt.Chart(rows[(rows["줄"] == "모델 판정") & (rows["결과"] != "맞음")]).mark_point(
            shape="triangle-down", size=60, filled=True, yOffset=-14
        ).encode(
            x="i:Q", y=alt.Y("줄:N", sort=["실제 상태", "모델 판정"]),
            color=alt.Color("결과:N", scale=alt.Scale(domain=["고장을 잘못 짚음", "단계만 다름"], range=["#e5534b", "#e0a030"]), legend=None),
        )
        return (cells + miss).resolve_scale(color="independent").properties(height=120)

    def draw(i: int):
        r = part.iloc[i]
        done = part.iloc[: i + 1]
        n_ok = int((done["결과"] == "맞음").sum())
        with view.container():
            st.markdown(f"#### {r['timestamp']} · 지금까지 {i + 1}개 중 **{n_ok}개** 맞힘")
            st.altair_chart(strip_chart(i), width="stretch")
            l, m, rr = st.columns([1, 1, 1.2])
            with l:
                verdict_box("실제 상태", r["Label"], int(r["SL"]), None, r["phase"])
            with m:
                kind = {"맞음": '<span class="ok">맞음</span>', "단계만 다름": '<span class="warn">단계만 다름</span>',
                        "고장을 잘못 짚음": '<span class="ng">고장을 잘못 짚음</span>'}[r["결과"]]
                verdict_box("모델 판정", r["모델"], int(r["모델 SL"]), float(r["확신"]), "· " + kind)
            with rr:
                proba_chart(out["proba"][i], height=150)

    if play:
        delay = {"느리게": 0.6, "보통": 0.25, "빠르게": 0.06}[speed]
        start = 0 if pos >= len(part) - 1 else pos
        for i in range(start, len(part)):
            draw(i)
            time.sleep(delay)
        st.caption("끝까지 재생했습니다. 슬라이더로 원하는 시각을 골라 볼 수 있습니다.")
    else:
        draw(pos)

    st.caption(
        f"{REPLAY_CSV.relative_to(REPO).as_posix()}의 기록을 10분에 한 줄씩 모델에 넣습니다. "
        "고장이 시작되기 2시간 전 정상 구간부터 보여 줍니다. ▼ 빨강 = 고장을 잘못 짚음, 주황 = 고장은 맞고 단계만 다름."
    )

# ③ 시험 800개 채점 ──────────────────────────────────────────
with tab_test:
    test = load_test()
    with st.spinner("800행을 모델에 넣는 중…"):
        r = judge(models, test)
    test = test.assign(모델=r["label"], 모델SL=r["sl"], 확신=r["proba"].max(axis=1))
    type_ok = test["모델"] == test["Label"]
    full_ok = type_ok & (test["SL"] == test["모델SL"])
    k1, k2, k3 = st.columns(3)
    k1.metric("고장 종류 맞음", f"{int(type_ok.sum())} / {len(test)}", f"{type_ok.mean() * 100:.2f}%", delta_color="off")
    k2.metric("종류 + 단계까지 맞음", f"{int(full_ok.sum())} / {len(test)}", f"{full_ok.mean() * 100:.2f}%", delta_color="off")
    k3.metric("틀림 (빨강 / 주황)", f"{int((~type_ok).sum())} / {int((type_ok & ~full_ok).sum())}")

    l, rr = st.columns([1, 1.3])
    with l:
        st.markdown("**정답(행) × 모델 판정(열)**")
        cm = pd.crosstab(test["Label"].map(FAULT_KO), test["모델"].map(FAULT_KO))
        order = [FAULT_KO[c] for c in CLASSES]
        cm = cm.reindex(index=order, columns=order, fill_value=0)
        cm.index.name, cm.columns.name = "정답 ↓ · 모델 →", None
        st.dataframe(cm.style.background_gradient(cmap="Greens"), width="stretch")
    with rr:
        st.markdown("**틀린 문제**")
        wrong = test[~full_ok].copy()
        wrong["종류"] = np.where(wrong["모델"] == wrong["Label"], "단계만 다름", "고장을 잘못 짚음")
        st.dataframe(
            pd.DataFrame({
                "행": wrong["row_id"], "정답": [name(a, b) for a, b in zip(wrong["Label"], wrong["SL"])],
                "모델": [name(a, b) for a, b in zip(wrong["모델"], wrong["모델SL"])],
                "확신": wrong["확신"].round(2), "종류": wrong["종류"],
            }),
            hide_index=True, width="stretch", height=330,
        )
    st.caption("dataset/test/test.csv — 모델이 학습 때 한 번도 보지 못한 800행(종류마다 200행). 센서 19개만 넣고 정답은 채점에만 씁니다.")
