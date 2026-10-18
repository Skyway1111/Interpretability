// Chapter 3: the one rule. Memory before and after one step, the weighted sum into a chosen cell, the clip at zero,
// and the scores read out after ten steps.
Story.chapter('rule', {
  title: 'One rule, ten times',
  hint: { text: 'Hover a cell to see what feeds it', icon: 'hover', from: 1 },
  steps: [
    `<p>Two words to keep apart. The ten <b>inputs</b> are the numbers that arrive: x<sub>0</sub> first, x<sub>9</sub> last. The sixteen <b>cells</b> are the network's memory, and they are all it carries from one input to the next.</p>
     <p>Before the first input arrives, every cell is zero.</p>`,
    `<p>When an input arrives, every cell computes a new value the same way: take each of the 16 old cell values, multiply it by that cell's <b>memory weight</b> for it, add them all up, and add the new input times the cell's <b>input weight</b>.</p>
     <p>The lines show this for one cell: blue lines push it up, red lines push it down, and thicker lines push harder. Hover any cell on the right to see its own lines.</p>`,
    `<p>Then comes the one twist. <b>If the sum is negative, the cell is set to zero.</b> This clip is called a ReLU, and it is the only bend in the whole machine. Everything else is multiplying and adding.</p>
     <details><summary>The rule in symbols</summary>new Cell i = max(0, Σ<sub>j</sub> W<sub>mem</sub>[i, j] · old Cell j + W<sub>in</sub>[i] · x). Ten inputs, ten applications of this rule.</details>`,
    `<p>Do it ten times, once per input. Then each of the ten answer positions gets a <b>score</b>: a weighted sum of the 16 cells, using the <b>output weights</b>. The highest score is the answer.</p>
     <p>Press play to watch the memory change as the numbers stream in. That's the entire machine. The puzzle is what the 432 weights make it compute.</p>`,
  ],
  mount(fig, bar) {
    const x = [0.31, -1.2, 1.54, 0.1, -0.4, 1.05, -0.9, 0.66, -0.1, 0.4];
    const r = M.run(M.base, x), W = M.base;
    let stage = 0, t = 3, target = 7, clip = 1;
    const tok = {};
    const scale = Math.max(...r.pre.flatMap(z => Array.from(z, Math.abs)));
    const len = (v, room) => Math.sign(v) * Math.sqrt(Math.abs(v) / scale) * room;

    let rows = [];
    const cv = V.canvas(fig, (ctx, w, h) => {
      const top = 128, rh = Math.min(30, (h - top - 56) / 16), colA = w * 0.11, colB = w * 0.52, room = w * 0.15;
      const showOut = stage >= 3 && t === 10;
      // the input tape
      const slot = Math.min(58, (w - 80) / 10);
      for (let s = 0; s < 10; s++) {
        const cx = 40 + slot * (s + 0.5), on = s === t, past = s < t;
        if (on) { ctx.fillStyle = V.C.surface2; V.roundRect(ctx, cx - slot * 0.42, 14, slot * 0.84, 46, 6); ctx.fill(); }
        V.text(ctx, V.fmt(x[s]), cx, 36, { color: on ? V.C.ink : past ? V.C.ink2 : V.C.muted, size: 13, align: 'center', weight: on ? 700 : 400 });
        V.text(ctx, V.xi(s), cx, 52, { size: 11.5, align: 'center', color: on ? V.C.ink2 : V.C.muted });
      }
      V.text(ctx, t < 10 ? `Step ${t + 1} of 10: input ${V.xi(t)} = ${V.fmt(x[t])} arrives` : 'All ten inputs read', 40, 86, { color: V.C.ink, size: 13.5, weight: 600 });
      const hb = r.h[Math.min(t, 10)], ha = t < 10 ? r.h[t + 1] : r.h[10], za = t < 10 ? r.pre[t] : r.pre[9];
      rows = [];
      for (let i = 0; i < 16; i++) {
        const y = top + i * rh + rh / 2, col = stage >= 3 ? V.cellColor(i) : V.C.ink2;
        V.text(ctx, `Cell ${i}`, colA - 8, y, { size: 11.5, align: 'right', base: 'middle', color: i === target && stage >= 1 && !showOut ? V.C.ink : V.C.muted, weight: i === target && stage >= 1 && !showOut ? 600 : 400 });
        ctx.fillStyle = V.alpha(col, 0.9); ctx.fillRect(colA, y - rh * 0.32, Math.max(1, len(hb[i], room)), rh * 0.64);
        if (!showOut) {
          const zl = len(za[i], room), keep = za[i] > 0;
          if (stage >= 2 && !keep) {
            ctx.fillStyle = V.alpha(V.C.neg, 0.5 * (1 - clip) + 0.12); ctx.fillRect(colB, y - rh * 0.32, zl, rh * 0.64);
            ctx.strokeStyle = V.C.neg; ctx.lineWidth = 1; ctx.setLineDash([3, 3]); ctx.strokeRect(colB + zl, y - rh * 0.32, -zl, rh * 0.64); ctx.setLineDash([]);
          } else {
            ctx.fillStyle = V.alpha(col, 0.9); ctx.fillRect(colB, y - rh * 0.32, Math.max(1, stage >= 2 ? len(ha[i], room) : len(Math.max(0, za[i]), room)), rh * 0.64);
          }
          rows.push({ y, i, x0: colB - 20, x1: colB + room + 10 });
        }
      }
      ctx.strokeStyle = V.C.axis; ctx.lineWidth = 1; V.vline(ctx, colA, top - 6, top + 16 * rh); if (!showOut) V.vline(ctx, colB, top - 6, top + 16 * rh);
      V.text(ctx, t < 10 ? 'Memory before' : 'Memory after ten steps', colA, top - 14, { size: 12.5, color: V.C.ink2, weight: 600 });
      if (!showOut) V.text(ctx, 'Memory after', colB, top - 14, { size: 12.5, color: V.C.ink2, weight: 600 });
      if (stage >= 1 && !showOut && t < 10) {
        const yT = top + target * rh + rh / 2;
        let wmax = 0; for (let j = 0; j < 16; j++) wmax = Math.max(wmax, Math.abs(W.Wh[target * 16 + j] * hb[j]));
        for (let j = 0; j < 16; j++) {
          const c = W.Wh[target * 16 + j] * hb[j]; if (!c) continue;
          ctx.strokeStyle = c > 0 ? V.C.pos : V.C.neg; ctx.globalAlpha = 0.25 + 0.75 * Math.abs(c) / (wmax || 1); ctx.lineWidth = 0.5 + 5 * Math.abs(c) / (wmax || 1);
          const y0 = top + j * rh + rh / 2;
          ctx.beginPath(); ctx.moveTo(colA + Math.max(2, len(hb[j], room)) + 4, y0); ctx.bezierCurveTo(colB - 80, y0, colB - 80, yT, colB - 4, yT); ctx.stroke();
        }
        ctx.globalAlpha = 1;
        const zin = W.Wi[target] * x[t];
        const verdict = stage >= 2 ? (za[target] > 0 ? ', kept' : ', clipped to 0') : '';
        V.text(ctx, `Cell ${target}: the lines add to ${V.sfmt(za[target] - zin)}, plus input ${V.sfmt(zin)}, makes ${V.sfmt(za[target])}${verdict}`, colA, top + 16 * rh + 26, { size: 13, color: V.C.ink });
      }
      if (showOut) {
        const colC = w * 0.5, L = r.logits, lmax = Math.max(...L.map(Math.abs)), ans = M.argmax(L), oh = Math.min(30, (h - top - 56) / 16);
        const arm = w * 0.17, zero = colC + 86 + arm;
        V.text(ctx, 'Score for each position', colC, top - 14, { size: 12.5, color: V.C.ink2, weight: 600 });
        ctx.strokeStyle = V.C.axis; V.vline(ctx, zero, top - 4, top + 16 * oh);
        for (let k = 0; k < 10; k++) {
          const y = top + k * oh * 1.6 + oh / 2, lw = (L[k] / lmax) * arm;
          V.text(ctx, `Position ${k}`, colC, y, { size: 11.5, base: 'middle', color: k === ans ? V.C.ink : V.C.muted, weight: k === ans ? 600 : 400 });
          ctx.fillStyle = k === ans ? V.C.second : L[k] >= 0 ? V.alpha(V.C.pos, 0.7) : V.alpha(V.C.neg, 0.7);
          ctx.fillRect(zero, y - oh * 0.35, lw, oh * 0.7);
          V.text(ctx, V.fmt(L[k], 0), zero + lw + (lw >= 0 ? 6 : -6), y, { size: 11.5, align: lw >= 0 ? 'left' : 'right', base: 'middle', color: V.C.ink2 });
        }
        V.chip(ctx, `Answer: position ${ans}  (the second-largest is at ${M.label(x)}) ${ans === M.label(x) ? '✓' : '✗'}`, colC, top + 16 * oh + 24, { color: ans === M.label(x) ? V.C.right : V.C.wrong });
      }
    });

    cv.cv.addEventListener('mousemove', e => {
      const { x: px, y: py } = cv.pt(e);
      const hit = rows.find(q => Math.abs(py - q.y) < 12 && px > q.x0 && px < q.x1);
      if (hit && stage >= 1 && hit.i !== target) { target = hit.i; cv.redraw(); }
    });
    V.button(bar, 'Play', () => {
      V.tween(tok, 5000, u => { const nt = Math.min(10, Math.floor(u * 11)); if (nt !== t) { t = nt; slider.value = t; cv.redraw(); } });
    });
    const slider = V.slider(bar, 'Step', { min: 0, max: 10, step: 1, value: t }, v => { t = v; cv.redraw(); });

    return {
      step(k) {
        stage = k;
        if (k === 2) { clip = 0; V.tween(tok, 900, u => { clip = u; cv.redraw(); }); }
        if (k === 3) { t = 10; slider.value = 10; }
        else if (t === 10) { t = 3; slider.value = 3; }
        cv.redraw();
      },
    };
  },
});
