"""template.html 에 three.js 와 data.json 을 넣어 파일 하나짜리 대시보드를 만든다.

실행: python build.py   (precompute.py 로 data.json 을 먼저 만든다)
결과: chiller_dashboard.html  (인터넷 없이 브라우저에서 바로 열림)
"""

from pathlib import Path

HERE = Path(__file__).resolve().parent

template = (HERE / "template.html").read_text(encoding="utf-8")
three = (HERE / "vendor" / "three.min.js").read_text(encoding="utf-8")
# r159 UMD 빌드 첫 줄의 '곧 없어짐' 경고는 콘솔만 어지럽히므로 지운다.
# 그 줄은 쉼표로 다음 식과 이어지므로 줄을 지우지 않고 경고만 void 0 으로 바꾼다.
first, rest = three.split("\n", 1)
if first.startswith("console.warn(") and first.endswith("),"):
    three = "void 0,\n" + rest
data = (HERE / "data.json").read_text(encoding="utf-8")

# Pretendard (SIL OFL 1.1, vendor/Pretendard-LICENSE.txt). 한글 2,350자 서브셋을 굵기별로 넣는다.
# 굵기를 한 단계씩 올려 붙인다: 보통(100~599) → SemiBold, 600대 → Bold, 700 이상 → ExtraBold
import base64
FONTS = [("SemiBold", "100 599"), ("Bold", "600 699"), ("ExtraBold", "700 900")]
fonts = "\n".join(
    "@font-face{font-family:\"PretendardEmbed\";font-weight:%s;font-display:block;"
    "src:url(data:font/woff2;base64,%s) format(\"woff2\")}"
    % (rng, base64.b64encode((HERE / "vendor" / f"Pretendard-{w}.subset.woff2").read_bytes()).decode())
    for w, rng in FONTS
)
# 리플레이 데이터: 모델 시험 800개 (precompute_test.py 결과). 없으면 리플레이 버튼을 숨긴다.
rp = HERE / "test_replay.json"
replay = rp.read_text(encoding="utf-8") if rp.exists() else "null"
# 2단계 '가상 데이터 넣어보기' 버튼이 넣는 CSV 원문. 브라우저에서 모델이 계산한다. 없으면 버튼을 숨긴다.
import json
sp = HERE / "replay_data" / "test_timeseries_score.csv"
sample = json.dumps(sp.read_text(encoding="utf-8-sig"), ensure_ascii=False) if sp.exists() else "null"
# 브라우저에서 CSV를 판정할 모델 (export_model_js.py 결과)과 그 실행 코드. 없으면 CSV 넣는 칸을 숨긴다.
fp = HERE / "model_forest.bin"
forest = '"' + base64.b64encode(fp.read_bytes()).decode() + '"' if fp.exists() else "null"
forest_js = (HERE / "forest.js").read_text(encoding="utf-8").replace('if (typeof module !== "undefined") module.exports = Forest;', "")
html = template.replace("/*__FORESTJS__*/", forest_js).replace("/*__FOREST__*/", forest).replace("/*__SAMPLECSV__*/", sample).replace("/*__REPLAY__*/", replay).replace("/*__FONTS__*/", fonts).replace("/*__THREE__*/", three).replace("/*__DATA__*/", data)
assert "/*__" not in html, "자리표시자가 남았습니다"
out = HERE / "chiller_dashboard.html"
out.write_text(html, encoding="utf-8")
print(f"저장: {out} ({out.stat().st_size / 1024:.0f} KB)")
