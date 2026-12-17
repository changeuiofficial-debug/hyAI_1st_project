"""냉동기 그림 위에서 센서 숫자가 움직이는 화면을 만듭니다.

정상, 뜨거운 쪽 판, 높은 압력 쪽, 차가운 쪽 판이나 압축기를 고르면
그림에 적힌 센서 숫자가 그 상태의 중앙값으로 움직입니다.
"""

import base64
import json

import pandas as pd

from src.config import ALLOWED_SL, FAULT_KO, PROJECT_DIR

IMAGE_PATH = PROJECT_DIR / "assets" / "chiller.png"

# 그림 안에서 누를 자리. 값은 그림 너비와 높이에 대한 퍼센트다.
HOTSPOTS = [
    ("CONDENSER_FLOW", "응축기 유량 감소", "condenser", 38, 27, 25, 40),
    ("NON_CONDENSABLES", "불응축 가스", "gas", 60, 8, 38, 34),
    ("REFRIGERANT_LEAK", "냉매 누설", "leak", 35, 60, 28, 34),
    ("REFRIGERANT_LEAK", "냉매 누설", "leak", 71, 46, 27, 46),
]

# 그림에 그려진 센서 옆에 숫자를 얹는다. left, top은 퍼센트이고 anchor는 숫자가 뻗는 방향이다.
READOUTS = [
    ("TCI", "TCI", "°C", 39.0, 39.2, "right"),
    ("TCO", "TCO", "°C", 37.2, 49.3, "right"),
    ("TEO", "TEO", "°C", 34.2, 64.6, "right"),
    ("TEI", "TEI", "°C", 32.4, 74.8, "right"),
    ("PRC", "PRC", "bar", 91.5, 25.5, "left"),
    ("TR_dis", "TR_dis", "°C", 89.0, 38.0, "left"),
    ("T_suc", "T_suc", "°C", 87.5, 56.5, "left"),
    ("kW", "kW", "kW", 96.0, 63.0, "left"),
    ("PRE", "PRE", "bar", 84.8, 69.5, "left"),
]


def _payload(frame: pd.DataFrame) -> dict:
    columns = [item[0] for item in READOUTS]
    normal = frame.loc[frame["Label"] == "NORMAL", columns].median()
    normal_values = {column: round(float(normal[column]), 2) for column in columns}
    parts = {
        "NORMAL": {
            "name": FAULT_KO["NORMAL"],
            "stageOrder": ["0"],
            "stages": {
                "0": {
                    "rows": int((frame["Label"] == "NORMAL").sum()),
                    "values": normal_values,
                }
            },
        }
    }
    for label in ("CONDENSER_FLOW", "NON_CONDENSABLES", "REFRIGERANT_LEAK"):
        stages = {}
        for sl in ALLOWED_SL[label]:
            chosen = frame.loc[(frame["Label"] == label) & (frame["SL"] == sl), columns]
            median = chosen.median()
            stages[str(sl)] = {
                "rows": int(len(chosen)),
                "values": {column: round(float(median[column]), 2) for column in columns},
            }
        parts[label] = {
            "name": FAULT_KO[label],
            "stageOrder": [str(sl) for sl in ALLOWED_SL[label]],
            "stages": stages,
        }
    return {
        "normal": normal_values,
        "units": {column: unit for column, _name, unit, _left, _top, _anchor in READOUTS},
        "parts": parts,
    }


def interactive_board(frame: pd.DataFrame) -> str:
    """센서 숫자가 움직이는 냉동기 그림 HTML을 돌려줍니다."""
    image = base64.b64encode(IMAGE_PATH.read_bytes()).decode("ascii")
    data = json.dumps(_payload(frame), ensure_ascii=False)
    spots = []
    for label, name, kind, left, top, width, height in HOTSPOTS:
        spots.append(
            f'<button type="button" class="chiller-hot {kind}" data-part="{label}" '
            f'aria-label="{name}" style="left:{left}%;top:{top}%;width:{width}%;height:{height}%"></button>'
        )
    readouts = []
    for column, name, _unit, left, top, anchor in READOUTS:
        readouts.append(
            f'<div class="chiller-readout anchor-{anchor}" data-key="{column}" data-anchor="{anchor}" '
            f'aria-label="{name}" style="left:{left}%;top:{top}%">'
            f'<div class="value"></div><div class="delta"></div></div>'
        )
    return f"""
<div class="chiller-board">
  <div class="chiller-stage">
    <img alt="냉동기 구조" src="data:image/jpeg;base64,{image}">
    {"".join(spots)}
    {"".join(readouts)}
  </div>
  <aside class="chiller-side">
    <div id="chiller-parts"></div>
    <h2 id="chiller-title">정상</h2>
    <div id="chiller-stages"></div>
    <p id="chiller-summary"></p>
    <p class="chiller-note">숫자는 기록된 행의 중앙값입니다. 같은 설정에서 다시 맞춘 실험값은 아닙니다. 파란 숫자는 정상보다 올라간 값이고, 주황 숫자는 내려간 값입니다.</p>
  </aside>
</div>
<style>
.chiller-board {{ display:flex; gap:18px; align-items:flex-start; font-family:"Malgun Gothic",sans-serif; color:#1c2430; }}
.chiller-stage {{ position:relative; flex:1.7; min-width:0; }}
.chiller-stage img {{ width:100%; display:block; border-radius:12px; }}
.chiller-hot {{ position:absolute; z-index:2; padding:0; border:2px solid transparent; border-radius:14px; background:transparent; cursor:pointer; }}
.chiller-hot:hover {{ background:rgba(255,255,255,0.08); }}
.chiller-readout {{
  position:absolute; z-index:4; padding:2px 6px 3px; border-radius:7px; pointer-events:none;
  background:rgba(10,16,26,0.92); color:#f4f7fb; border:1px solid rgba(255,255,255,0.4);
  line-height:1.15; white-space:nowrap; box-shadow:0 3px 10px rgba(0,0,0,0.35);
}}
.chiller-readout.anchor-right {{ transform:translate(2px, -50%); }}
.chiller-readout.anchor-left {{ transform:translate(calc(-100% - 2px), -50%); }}
.chiller-readout.anchor-right.moving {{ transform:translate(2px, -50%) scale(1.06); }}
.chiller-readout.anchor-left.moving {{ transform:translate(calc(-100% - 2px), -50%) scale(1.06); }}
.chiller-readout .value {{ font-size:12px; font-weight:700; font-variant-numeric:tabular-nums; }}
.chiller-readout .delta {{ min-height:12px; font-size:11px; font-variant-numeric:tabular-nums; }}
.chiller-readout.up {{ border-color:#8ec5ff; }}
.chiller-readout.up .value, .chiller-readout.up .delta {{ color:#9fd0ff; }}
.chiller-readout.down {{ border-color:#ffb089; }}
.chiller-readout.down .value, .chiller-readout.down .delta {{ color:#ffc2a3; }}
.chiller-side {{ flex:0.8; min-width:220px; }}
.chiller-side h2 {{ margin:0 0 8px; font-size:28px; }}
#chiller-parts, #chiller-stages {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:10px; min-height:34px; }}
#chiller-parts button, #chiller-stages button {{ border:1px solid #c5ced8; background:#fff; border-radius:999px; padding:6px 12px; cursor:pointer; }}
#chiller-parts button.on {{ background:#243044; color:#fff; border-color:#243044; }}
#chiller-stages button.on {{ background:#9e2b3a; color:#fff; border-color:#9e2b3a; }}
#chiller-summary {{ margin:0 0 8px; font-size:16px; }}
.chiller-note {{ margin:0; color:#5c6773; font-size:13px; }}
</style>
<script>
const chillerData = {data};
const chillerNormal = chillerData.normal;
let chillerPart = "";
let chillerStage = "";
let chillerFrame = 0;
let chillerShown = Object.assign({{}}, chillerNormal);

function chillerMix(from, to, portion) {{
  const mixed = {{}};
  Object.keys(chillerNormal).forEach(function (key) {{
    mixed[key] = from[key] + (to[key] - from[key]) * portion;
  }});
  return mixed;
}}

function chillerPaint(shown, target, moving) {{
  document.querySelectorAll(".chiller-readout").forEach(function (chip) {{
    const key = chip.dataset.key;
    const value = shown[key];
    const gap = value - chillerNormal[key];
    const destination = target[key] - chillerNormal[key];
    const changed = Math.abs(destination) >= 0.15 || (moving && Math.abs(gap) >= 0.15);
    const anchor = chip.dataset.anchor;
    chip.querySelector(".value").textContent = value.toFixed(1) + chillerData.units[key];
    const delta = chip.querySelector(".delta");
    chillerShown[key] = value;
    if (!changed) {{
      chip.className = "chiller-readout anchor-" + anchor;
      delta.textContent = "";
      return;
    }}
    const toneSource = Math.abs(destination) >= 0.15 ? destination : gap;
    const tone = toneSource > 0 ? "up" : "down";
    chip.className = "chiller-readout anchor-" + anchor + " " + tone + (moving ? " moving" : "");
    const sign = gap > 0 ? "+" : "";
    delta.textContent = sign + gap.toFixed(1);
  }});
}}

function chillerAnimate(target) {{
  const from = Object.assign({{}}, chillerShown);
  cancelAnimationFrame(chillerFrame);
  const started = performance.now();
  const duration = 1200;
  function step(now) {{
    const portion = Math.min(1, (now - started) / duration);
    const eased = 1 - Math.pow(1 - portion, 3);
    chillerPaint(chillerMix(from, target, eased), target, portion < 1);
    if (portion < 1) chillerFrame = requestAnimationFrame(step);
  }}
  chillerFrame = requestAnimationFrame(step);
}}

function chillerSelect(part, stage) {{
  chillerPart = part;
  chillerStage = stage;
  const item = chillerData.parts[part];
  const info = item.stages[stage];
  document.getElementById("chiller-title").textContent = item.name;
  const summary = part === "NORMAL"
    ? "정상 운전이고, 고장 단계는 SL0입니다. 이 기록은 " + info.rows + "행입니다."
    : "문제 위치는 " + item.name + "이고, 고장 단계는 SL" + stage + "입니다. 이 단계 기록은 " + info.rows + "행입니다.";
  document.getElementById("chiller-summary").textContent = summary;
  const parts = document.getElementById("chiller-parts");
  parts.innerHTML = "";
  ["NORMAL", "CONDENSER_FLOW", "NON_CONDENSABLES", "REFRIGERANT_LEAK"].forEach(function (key) {{
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = chillerData.parts[key].name;
    if (key === part) button.className = "on";
    button.addEventListener("click", function () {{
      chillerSelect(key, chillerData.parts[key].stageOrder[0]);
    }});
    parts.appendChild(button);
  }});
  const stages = document.getElementById("chiller-stages");
  stages.innerHTML = "";
  item.stageOrder.forEach(function (sl) {{
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = "SL" + sl;
    if (sl === stage) button.className = "on";
    button.addEventListener("click", function () {{ chillerSelect(part, sl); }});
    stages.appendChild(button);
  }});
  chillerAnimate(info.values);
}}

document.querySelectorAll(".chiller-hot").forEach(function (spot) {{
  spot.addEventListener("click", function () {{
    const part = spot.dataset.part;
    chillerSelect(part, chillerData.parts[part].stageOrder[0]);
  }});
}});
chillerSelect("NORMAL", "0");
</script>
"""
