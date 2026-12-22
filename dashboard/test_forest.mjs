// 브라우저용 모델(forest.js + model_forest.bin)이 파이썬 모델과 같은 답을 내는지 확인한다.
// 실행 (프로젝트 폴더에서): uv run python dashboard/test_forest_ref.py && node dashboard/test_forest.mjs
import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const Forest = require("./forest.js");
const here = new URL(".", import.meta.url);
const raw = gunzipSync(readFileSync(new URL("model_forest.bin", here)));
const m = Forest.decode(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
const ref = JSON.parse(readFileSync(new URL("test_forest_ref.json", here), "utf8"));
let bad = 0, maxd = 0;
for (const [name, set] of Object.entries(ref)) {
  let n = 0;
  set.rows.forEach((r, i) => {
    const p = Forest.predict(m, r.x);
    for (const [c, v] of Object.entries(r.fp)) maxd = Math.max(maxd, Math.abs(p.probs[c] - v));
    if (p.label !== r.label || p.sl !== r.sl) { bad++; n++; if (n <= 5) console.log("다름", name, i, p.label, p.sl, "←파이썬", r.label, r.sl); }
  });
  console.log(`${name}: ${set.rows.length}행 · 다른 판정 ${n}`);
}
console.log(`확률 최대 차이 ${maxd.toExponential(2)}`);
process.exit(bad ? 1 : 0);
