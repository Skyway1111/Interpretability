// Drawing helpers every chapter shares: palette, canvases at device pixel ratio, colors for signed values, tweens that
// respect reduced motion, a 3-D projection, and one tooltip.
(function () {
  const css = getComputedStyle(document.documentElement);
  const C = {};
  for (const k of ['page', 'surface', 'surface-2', 'ink', 'ink-2', 'muted', 'grid', 'axis', 'pos', 'neg', 'mid', 'max', 'second', 'third', 'other', 'core', 'place', 'right', 'wrong'])
    C[k.replace('-2', '2')] = css.getPropertyValue('--' + k).trim();
  const CORE = [2, 4, 7, 6, 1, 8];
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;

  // A canvas filling `parent`, redrawn by draw(ctx, w, h) on every resize, in CSS pixels.
  function canvas(parent, draw) {
    const cv = document.createElement('canvas');
    parent.appendChild(cv);
    const ctx = cv.getContext('2d');
    const api = { cv, ctx, w: 0, h: 0, draw, redraw() {
      if (api.w < 50 || api.h < 50) return;  // not laid out yet; the ResizeObserver redraws once it is
      const d = devicePixelRatio || 1; ctx.setTransform(d, 0, 0, d, 0, 0); ctx.clearRect(0, 0, api.w, api.h); api.draw(ctx, api.w, api.h);
    } };
    new ResizeObserver(() => {
      const r = parent.getBoundingClientRect(), d = devicePixelRatio || 1;
      api.w = r.width; api.h = r.height; cv.width = Math.round(r.width * d); cv.height = Math.round(r.height * d);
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

  function button(bar, label, onclick) { const b = document.createElement('button'); b.textContent = label; b.onclick = onclick; bar.appendChild(b); return b; }
  function text(ctx, s, x, y, { color = C.muted, size = 13, align = 'left', base = 'alphabetic', weight = 400 } = {}) {
    ctx.fillStyle = color; ctx.font = `${weight} ${size}px system-ui, -apple-system, "Segoe UI", sans-serif`; ctx.textAlign = align; ctx.textBaseline = base; ctx.fillText(s, x, y);
  }
  function roundRect(ctx, x, y, w, h, r) { ctx.beginPath(); ctx.roundRect(x, y, w, h, r); }
  // A figure whose experiment has not run yet: a dashed frame saying what will fill it.
  function pending(ctx, x, y, w, h, what) {
    ctx.strokeStyle = C.axis; ctx.setLineDash([6, 6]); ctx.strokeRect(x, y, w, h); ctx.setLineDash([]);
    text(ctx, 'measuring', x + w / 2, y + h / 2 - 8, { size: 16, align: 'center', color: C.ink2, weight: 600 });
    text(ctx, `fills in when ${what} runs`, x + w / 2, y + h / 2 + 16, { size: 12, align: 'center' });
  }
  // Methods in part two: the adaptive fit, cross-entropy, random (the rank trio, validated all-pairs on the dark surface).
  const M3 = { fit: C.second, ce: C.third, random: C.max };

  window.V = { C, CORE, M3, reduced, canvas, mix, diverge, alpha, rankColor, cellColor, ease, lerp, tween, project, fmt, sfmt, tip, button, text, roundRect, pending };
})();
