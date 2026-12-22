/* 브라우저에서 랜덤 포레스트 두 개를 돌린다 (export_model_js.py 가 만든 model_forest.bin).
   src/model_rf.py 의 predict_frame 과 같은 규칙:
   1) 고장 종류 = 고장 모델 확률이 가장 큰 클래스 (같으면 앞 클래스)
   2) 정상이면 단계 0. 고장이면 그 고장에 있는 단계만 골라 확률을 다시 나누고 가장 큰 단계 (같으면 작은 단계)
   build.py 가 대시보드에 넣고, test_forest.mjs 가 파이썬 결과와 같은지 확인한다. */
const Forest = (() => {
  // gzip 을 푼 바이트 → 모델
  function decode(buf) {
    const dv = new DataView(buf), hl = dv.getUint32(0, true);
    const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hl))), base = 4 + hl;
    const T = { roots: Int32Array, feat: Int8Array, thr: Float32Array, right: Int32Array, leaf: Float64Array };
    for (const f of Object.values(head.forests))
      for (const [k, [at, n]] of Object.entries(f.at)) f[k] = new T[k](buf, base + at, n);
    return head;
  }
  async function load(b64) {
    const bin = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
    const out = new Blob([bin]).stream().pipeThrough(new DecompressionStream("gzip"));
    return decode(await new Response(out).arrayBuffer());
  }
  // 숲 하나의 클래스 확률 (나무마다 잎 비율을 더해 나무 수로 나눔)
  function proba(f, x) {
    const C = f.classes.length, p = new Float64Array(C), { roots, feat, thr, right, leaf } = f;
    for (let t = 0; t < roots.length; t++) {
      let i = roots[t];
      while (right[i] >= 0) i = x[feat[i]] <= thr[i] ? i + 1 : right[i];
      const l = (-right[i] - 1) * C;
      for (let c = 0; c < C; c++) p[c] += leaf[l + c];
    }
    for (let c = 0; c < C; c++) p[c] /= roots.length;
    return p;
  }
  // values: 특성 순서대로 숫자 배열 하나 → { label, sl, conf, fp: {클래스: 확률} }
  function predict(m, values) {
    const x = Float32Array.from(values), F = m.forests.fault_model, S = m.forests.severity_model;
    const fp = proba(F, x);
    let k = 0; for (let c = 1; c < fp.length; c++) if (fp[c] > fp[k]) k = c;
    const label = F.classes[k], probs = {}; F.classes.forEach((c, i) => (probs[c] = fp[i]));
    if (label === "NORMAL") return { label, sl: 0, conf: fp[k], probs };
    const sp = proba(S, x), allowed = m.allowedSl[label];
    const sc = allowed.map((sl) => { const j = S.classes.indexOf(sl); return j < 0 ? 0 : sp[j]; });
    let b = 0; for (let j = 1; j < sc.length; j++) if (sc[j] > sc[b]) b = j;
    return { label, sl: allowed[b], conf: fp[k], probs };
  }
  return { decode, load, predict };
})();
if (typeof module !== "undefined") module.exports = Forest;
