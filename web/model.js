// The 432-parameter model in the browser: h_{t+1} = ReLU(Wh h_t + Wi x_t), logits = Wo h_10 (az/model.py).
// Weights are flat Float64Arrays (Wh row-major) so a forward pass allocates nothing; an input bank of seeded Gaussian
// inputs is drawn once, so accuracy under a dragged weight is re-measured on the same inputs and moves smoothly.
(function () {
  const N = 16, T = 10;

  function weights(src) {
    return { Wi: Float64Array.from(src.Wi), Wh: Float64Array.from(src.Wh.flat()), Wo: Float64Array.from(src.Wo.flat()) };
  }
  function clone(W) { return { Wi: W.Wi.slice(), Wh: W.Wh.slice(), Wo: W.Wo.slice() }; }

  // Everything one input does: the state after each step (h[0] = 0), pre-activations, and the logits.
  function run(W, x) {
    const h = [new Float64Array(N)], pre = [];
    for (let t = 0; t < T; t++) {
      const z = new Float64Array(N), hp = h[t], s = new Float64Array(N);
      for (let i = 0; i < N; i++) {
        let a = W.Wi[i] * x[t];
        for (let j = 0; j < N; j++) a += W.Wh[i * N + j] * hp[j];
        z[i] = a; s[i] = a > 0 ? a : 0;
      }
      pre.push(z); h.push(s);
    }
    return { h, pre, logits: readout(W, h[T]) };
  }
  function readout(W, h) {
    const L = new Float64Array(T);
    for (let k = 0; k < T; k++) { let a = 0; for (let j = 0; j < N; j++) a += W.Wo[k * N + j] * h[j]; L[k] = a; }
    return L;
  }

  // Positions sorted largest first; the label is the 2nd.
  function order(x) { return Array.from(x.keys()).sort((a, b) => x[b] - x[a]); }
  function label(x) { return order(x)[1]; }
  function argmax(a) { let b = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; }
  // The label's logit minus the best other: positive means right, and its size is the confidence.
  function margin(L, q) { let m = -Infinity; for (let k = 0; k < T; k++) if (k !== q && L[k] > m) m = L[k]; return L[q] - m; }

  // Each input's exact part of h_10 under the input's own on/off pattern, and its vote for each output position.
  // h_10 = sum_t P_t Wi x_t, P_t the gated product of the steps after t; the parts sum to h_10 exactly.
  function votes(W, x, r = run(W, x)) {
    const parts = [];
    for (let t = 0; t < T; t++) {
      let v = new Float64Array(N);
      for (let i = 0; i < N; i++) v[i] = r.pre[t][i] > 0 ? W.Wi[i] * x[t] : 0;
      for (let s = t + 1; s < T; s++) {
        const u = new Float64Array(N);
        for (let i = 0; i < N; i++) {
          if (r.pre[s][i] <= 0) continue;
          let a = 0; for (let j = 0; j < N; j++) a += W.Wh[i * N + j] * v[j];
          u[i] = a;
        }
        v = u;
      }
      parts.push(v);
    }
    return { parts, votes: parts.map(p => readout(W, p)) };
  }

  // Seeded normals (mulberry32 and Box-Muller), so a page shows the same inputs on every load.
  function rng(seed) {
    let a = seed >>> 0, spare = null;
    const u = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    return () => {
      if (spare !== null) { const s = spare; spare = null; return s; }
      const r = Math.sqrt(-2 * Math.log(u() || 1e-12)), th = 2 * Math.PI * u();
      spare = r * Math.sin(th); return r * Math.cos(th);
    };
  }
  const banks = new Map();
  function bank(n, seed = 1) {
    const key = n + ':' + seed;
    if (!banks.has(key)) { const g = rng(seed), X = new Float64Array(n * T); for (let i = 0; i < X.length; i++) X[i] = g(); banks.set(key, X); }
    return banks.get(key);
  }

  // The hot loop of every slider and histogram: logits of input X[o..o+10) into L, with preallocated state, and the
  // label (2nd largest's position) returned.
  const hA = new Float64Array(N), hB = new Float64Array(N);
  function forwardInto(W, X, o, L) {
    let h = hA, g = hB; h.fill(0);
    for (let t = 0; t < T; t++) {
      const xt = X[o + t];
      for (let i = 0; i < N; i++) {
        let a = W.Wi[i] * xt; const r = i * N;
        for (let j = 0; j < N; j++) a += W.Wh[r + j] * h[j];
        g[i] = a > 0 ? a : 0;
      }
      const tmp = h; h = g; g = tmp;
    }
    let m1 = -Infinity, m2 = -Infinity, q1 = 0, q2 = 0;
    for (let k = 0; k < T; k++) {
      let a = 0; const r = k * N;
      for (let j = 0; j < N; j++) a += W.Wo[r + j] * h[j];
      L[k] = a;
      const v = X[o + k];
      if (v > m1) { m2 = m1; q2 = q1; m1 = v; q1 = k; } else if (v > m2) { m2 = v; q2 = k; }
    }
    return q2;
  }
  const Lbuf = new Float64Array(T);
  // Share of bank inputs answered right.
  function accuracy(W, n = 20000, seed = 1) {
    const X = bank(n, seed);
    let right = 0;
    for (let s = 0; s < n; s++) { const q = forwardInto(W, X, s * T, Lbuf); if (argmax(Lbuf) === q) right++; }
    return right / n;
  }
  // How confidently wrong on each bank input: (best other score - the label's score) / |x|, the rare-event level c.
  function margins(W, n, seed = 1) {
    const X = bank(n, seed), out = new Float64Array(n);
    for (let s = 0; s < n; s++) {
      const o = s * T, q = forwardInto(W, X, o, Lbuf);
      let bo = -Infinity, nx = 0;
      for (let k = 0; k < T; k++) { if (k !== q && Lbuf[k] > bo) bo = Lbuf[k]; nx += X[o + k] * X[o + k]; }
      out[s] = (bo - Lbuf[q]) / Math.sqrt(nx);
    }
    return out;
  }

  // Top-k eigenvectors of a symmetric n×n matrix (array of rows) by power iteration with deflation, largest first.
  function eig(A, k) {
    const n = A.length, out = [];
    for (let e = 0; e < k; e++) {
      let v = Array.from({ length: n }, (_, i) => Math.sin(i + 1 + e));
      for (let it = 0; it < 300; it++) {
        for (const u of out) { const d = v.reduce((s, x, i) => s + x * u[i], 0); v = v.map((x, i) => x - d * u[i]); }
        const w = A.map(r => r.reduce((s, a, j) => s + a * v[j], 0)), nv = Math.hypot(...w) || 1;
        v = w.map(x => x / nv);
      }
      out.push(v);
    }
    return out;
  }
  // The plane the readout reads most: top two right singular vectors of Wo, and the angle of a 16-vector in it.
  function plane(W) {
    const A = Array.from({ length: N }, (_, i) => Array.from({ length: N }, (_, j) => { let s = 0; for (let k = 0; k < T; k++) s += W.Wo[k * N + i] * W.Wo[k * N + j]; return s; }));
    const [e1, e2] = eig(A, 2);
    const coords = h => [h.reduce((s, x, i) => s + x * e1[i], 0), h.reduce((s, x, i) => s + x * e2[i], 0)];
    return { e1, e2, coords, angle: h => { const [a, b] = coords(h); return Math.atan2(b, a); }, row: k => W.Wo.subarray(k * N, k * N + N) };
  }

  window.M = { N, T, base: weights(window.DATA.weights), weights, clone, run, readout, order, label, argmax, margin, votes, rng, bank, accuracy, margins, eig, plane };
})();
