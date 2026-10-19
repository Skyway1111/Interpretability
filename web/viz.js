// Drawing helpers every chapter shares: palette, canvases in design pixels (scaled with the page's root size and
// snapped to device pixels, so a 4K screen gets the same picture, larger and crisp), colors for signed values,
// tweens that respect reduced motion, a 3-D projection, toolbar controls, and one tooltip.
(function () {
  const root = document.documentElement;
  const cssVar = k => getComputedStyle(root).getPropertyValue('--' + k).trim();
  const C = {};
  for (const k of ['page', 'surface', 'surface-2', 'ink', 'ink-2', 'muted', 'grid', 'axis', 'pos', 'neg', 'mid', 'max', 'second', 'third', 'other', 'core', 'place', 'right', 'wrong'])
    C[k.replace('-2', '2')] = cssVar(k);
  const FONT = cssVar('sans') || 'system-ui, sans-serif';
  const CORE = [2, 4, 7, 6, 1, 8];
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const SUB = '₀₁₂₃₄₅₆₇₈₉';
  const xi = t => 'x' + SUB[t];

  // One design pixel is S css pixels, S = root font size / 16; K device pixels. Both follow the latest resize.
  let S = 1, K = 1;
  const measure = () => { S = parseFloat(getComputedStyle(root).fontSize) / 16; K = (devicePixelRatio || 1) * S; };
  measure();
  const snap = v => Math.round(v * K) / K;           // a device-pixel edge
  const crisp = v => (Math.round(v * K) + 0.5) / K;  // the center of a device pixel, for 1-px lines

  // A canvas filling `parent`, redrawn by draw(ctx, w, h) in design pixels on every resize.
  function canvas(parent, draw) {
    const cv = document.createElement('canvas');
    parent.appendChild(cv);
    const ctx = cv.getContext('2d');
    const api = { cv, ctx, w: 0, h: 0, draw,
      redraw() {
        if (api.w < 50 || api.h < 50) return;  // not laid out yet; the ResizeObserver redraws once it is
        ctx.setTransform(K, 0, 0, K, 0, 0); ctx.clearRect(0, 0, api.w, api.h); api.draw(ctx, api.w, api.h);
      },
      // a pointer event's position in design pixels
      pt(e) { const r = cv.getBoundingClientRect(); return { x: (e.clientX - r.left) / S, y: (e.clientY - r.top) / S }; },
    };
    new ResizeObserver(() => {
      measure();
      const r = parent.getBoundingClientRect(), d = devicePixelRatio || 1;
      api.w = r.width / S; api.h = r.height / S; cv.width = Math.round(r.width * d); cv.height = Math.round(r.height * d);
      api.redraw();
    }).observe(parent);
    return api;
  }

  function hex(c) { const n = parseInt(c.slice(1), 16); return [n >> 16, (n >> 8) & 255, n & 255]; }
  function mix(a, b, t) { const p = hex(a), q = hex(b); return `rgb(${p.map((v, i) => Math.round(v + (q[i] - v) * t)).join(',')})`; }
  // Signed value on the blue-red diverging pair, gray at zero; |v| >= max is a full pole.
  function diverge(v, max) { const t = Math.min(1, Math.abs(v) / max); return mix(C.mid, v >= 0 ? C.pos : C.neg, Math.sqrt(t)); }
  function alpha(c, a) { const p = hex(c); return `rgba(${p.join(',')},${a})`; }
  function rankColor(rank) { return rank === 0 ? C.max : rank === 1 ? C.second : rank === 2 ? C.third : C.other; }
  function cellColor(n) { return CORE.includes(n) ? C.core : C.place; }

  const ease = t => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
  const lerp = (a, b, t) => a + (b - a) * t;
  // Run fn(t) for t in [0, 1] over ms; a newer tween on the same token cancels the older one.
  function tween(token, ms, fn) {
    token.id = (token.id || 0) + 1;
    const id = token.id;
    if (reduced || ms <= 0) { fn(1); return Promise.resolve(); }
    return new Promise(done => {
      const t0 = performance.now();
      const frame = now => {
        if (token.id !== id) return done();
        const t = Math.min(1, (now - t0) / ms);
        fn(ease(t));
        if (t < 1) requestAnimationFrame(frame); else done();
      };
      requestAnimationFrame(frame);
    });
  }

  // Rotate by yaw about the vertical axis, then pitch, and project orthographically; z is depth for sorting.
  function project([x, y, z], yaw, pitch) {
    const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    const x1 = cy * x + sy * z, z1 = -sy * x + cy * z;
    return { x: x1, y: cp * y - sp * z1, z: sp * y + cp * z1 };
  }

  const fmt = (v, d = 2) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(d);
  const sfmt = (v, d = 1) => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(d);

  let tipEl = null;
  function tip(html, x, y) {
    if (!tipEl) { tipEl = document.createElement('div'); tipEl.id = 'tip'; document.body.appendChild(tipEl); }
    if (html == null) { tipEl.style.display = 'none'; return; }
    tipEl.innerHTML = html; tipEl.style.display = 'block';
    const r = tipEl.getBoundingClientRect();
    tipEl.style.left = Math.min(innerWidth - r.width - 8, x + 14) + 'px';
    tipEl.style.top = Math.min(innerHeight - r.height - 8, y + 14) + 'px';
  }

  // Toolbar controls under a figure.
  function button(bar, label, onclick) { const b = document.createElement('button'); b.textContent = label; b.onclick = onclick; bar.appendChild(b); return b; }
  function slider(bar, label, { min, max, step, value, width }, oninput) {
    const l = document.createElement('label'), s = document.createElement('input');
    s.type = 'range'; s.min = min; s.max = max; s.step = step; s.value = value; if (width) s.style.width = width;
    s.oninput = () => oninput(+s.value);
    l.append(label, s); bar.appendChild(l); return s;
  }
  function select(bar, label, options, value, onchange) {
    const l = document.createElement('label'), s = document.createElement('select');
    for (const [v, name] of options) s.add(new Option(name, v));
    s.value = value; s.onchange = () => onchange(s.value);
    l.append(label, s); bar.appendChild(l); return s;
  }
  function note(bar, s) { const n = document.createElement('span'); n.className = 'note'; n.textContent = s; bar.appendChild(n); return n; }
  function readout(bar) { const n = document.createElement('span'); n.className = 'readout'; bar.appendChild(n); return n; }

  function text(ctx, s, x, y, { color = C.muted, size = 13, align = 'left', base = 'alphabetic', weight = 400 } = {}) {
    ctx.fillStyle = color; ctx.font = `${weight} ${size}px ${FONT}`; ctx.textAlign = align; ctx.textBaseline = base; ctx.fillText(s, x, y);
  }
  function width(ctx, s, size = 13, weight = 400) { ctx.font = `${weight} ${size}px ${FONT}`; return ctx.measureText(s).width; }
  function roundRect(ctx, x, y, w, h, r) { ctx.beginPath(); ctx.roundRect(x, y, w, h, r); }
  // A filled rectangle on device-pixel edges: heatmap cells and bars with no soft seams.
  function rect(ctx, x, y, w, h) { const x0 = snap(x), y0 = snap(y); ctx.fillRect(x0, y0, snap(x + w) - x0, snap(y + h) - y0); }
  // A rounded bar from a baseline: positive v goes up from `base` by len; the free end is rounded (the dataviz mark).
  function bar(ctx, x, base, w, len, r = 3) {
    const top = len >= 0 ? base - len : base, h = Math.abs(len);
    if (h < 0.5) { ctx.fillRect(x, base - 0.5, w, 1); return; }
    const rr = Math.min(r, w / 2, h);
    ctx.beginPath(); ctx.roundRect(x, top, w, h, len >= 0 ? [rr, rr, 0, 0] : [0, 0, rr, rr]); ctx.fill();
  }
  // Crisp 1-px rules.
  function hline(ctx, x0, x1, y) { const yy = crisp(y); ctx.beginPath(); ctx.moveTo(x0, yy); ctx.lineTo(x1, yy); ctx.stroke(); }
  function vline(ctx, x, y0, y1) { const xx = crisp(x); ctx.beginPath(); ctx.moveTo(xx, y0); ctx.lineTo(xx, y1); ctx.stroke(); }
  // A drag handle on a bar's free end: a pill with two grip lines.
  function handle(ctx, cx, y, color = C.ink2) {
    ctx.fillStyle = color; roundRect(ctx, cx - 9, y - 4, 18, 8, 4); ctx.fill();
    ctx.strokeStyle = C.page; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(cx - 4, y - 1.5); ctx.lineTo(cx + 4, y - 1.5); ctx.moveTo(cx - 4, y + 1.5); ctx.lineTo(cx + 4, y + 1.5); ctx.stroke();
  }
  // A short label in a tinted chip, for verdicts and readouts on the canvas.
  function chip(ctx, s, x, y, { color = C.ink, size = 13, align = 'left', weight = 600 } = {}) {
    const w = width(ctx, s, size, weight) + 18, h = size + 12, x0 = align === 'center' ? x - w / 2 : align === 'right' ? x - w : x;
    ctx.fillStyle = alpha(color, 0.14); roundRect(ctx, x0, y - h / 2, w, h, h / 2); ctx.fill();
    text(ctx, s, x0 + w / 2, y + 0.5, { color, size, align: 'center', base: 'middle', weight });
    return w;
  }
  // A row of swatches with names.
  function legend(ctx, x, y, items, size = 12) {
    for (const [name, col] of items) {
      ctx.fillStyle = col; roundRect(ctx, x, y - 5, 10, 10, 2); ctx.fill();
      text(ctx, name, x + 15, y, { size, color: C.ink2, base: 'middle' });
      x += width(ctx, name, size) + 34;
    }
    return x;
  }
  function arrow(ctx, x0, y0, x1, y1, head = 7) {
    const a = Math.atan2(y1 - y0, x1 - x0);
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x1 - head * Math.cos(a - 0.45), y1 - head * Math.sin(a - 0.45)); ctx.lineTo(x1 - head * Math.cos(a + 0.45), y1 - head * Math.sin(a + 0.45)); ctx.closePath(); ctx.fill();
  }
  // A figure whose experiment has not run yet: a dashed frame saying what will fill it.
  function pending(ctx, x, y, w, h, what) {
    ctx.strokeStyle = C.axis; ctx.setLineDash([6, 6]); ctx.strokeRect(x, y, w, h); ctx.setLineDash([]);
    text(ctx, 'Measuring', x + w / 2, y + h / 2 - 8, { size: 16, align: 'center', color: C.ink2, weight: 600 });
    text(ctx, `fills in when ${what} runs`, x + w / 2, y + h / 2 + 16, { size: 12, align: 'center' });
  }
  // Lines of s that fit in maxW at this size, broken at spaces and at newlines.
  function wrap(ctx, s, maxW, size = 13, weight = 400) {
    const out = [];
    for (const para of String(s).split('\n')) {
      let line = '';
      for (const word of para.split(' ')) {
        const t = line ? line + ' ' + word : word;
        if (line && width(ctx, t, size, weight) > maxW) { out.push(line); line = word; } else line = t;
      }
      out.push(line);
    }
    return out;
  }
  // A chance as people say it: a share from 1% up, else 1 in N to three figures (web/build.py's chance).
  function oneIn(p) {
    if (p >= 0.01) return `${(100 * p).toPrecision(2)}%`;
    const n = 1 / p;
    return n >= 1e6 ? `1 in ${+(n / 1e6).toPrecision(2)} million` : `1 in ${(+n.toPrecision(3)).toLocaleString('en-US')}`;
  }
  // Hover and click over a canvas: its draw refills hits with [x, y, w, h, tooltip html, onclick] in design pixels.
  function hits(cv, list) {
    const at = e => { const p = cv.pt(e); return list.find(([x, y, w, h]) => p.x >= x && p.x <= x + w && p.y >= y && p.y <= y + h); };
    cv.cv.addEventListener('pointermove', e => { const h = at(e); tip(h && h[4], e.clientX, e.clientY); cv.cv.style.cursor = h && h[5] ? 'pointer' : ''; });
    cv.cv.addEventListener('pointerleave', () => tip(null));
    cv.cv.addEventListener('click', e => { const h = at(e); if (h && h[5]) h[5](); });
  }
  // Methods in the violence part: the finder, the generic control, cross-entropy (validated all-pairs on the surface);
  // random is context, in the muted gray.
  const M4 = { finder: C.second, mlp: C.core, ce: C.third, random: C.other };

  window.V = { C, CORE, M4, reduced, FONT, xi, get S() { return S; }, snap, crisp, canvas, mix, diverge, alpha, rankColor, cellColor, ease, lerp, tween, project, fmt, sfmt, tip,
    button, slider, select, note, readout, text, width, wrap, oneIn, hits, roundRect, rect, bar, hline, vline, handle, chip, legend, arrow, pending };
})();
