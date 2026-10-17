// Chapters 4 and 5 share one figure: the inputs over time, and core cells drawn against the quantity each computes,
// with the scale and fit measured live on 2,000 random inputs. Cell 2 holds the record; cell 4 the jump past it;
// cells 7, 6, 1, 8 how far the new input falls below a record.
(function () {
  const rec = (x, b) => { let m = 0; for (let i = 0; i <= b; i++) m = Math.max(m, x[i]); return m; };
  const second = (x, b) => { let a = 0, c = 0; for (let i = 0; i <= b; i++) { if (x[i] > a) { c = a; a = x[i]; } else if (x[i] > c) c = x[i]; } return c; };
  const R = v => Math.max(0, v);
  // Each panel: the cell, the quantity at step t (after reading x_t), and what to call it.
  const PANELS = {
    2: { q: (x, t) => rec(x, t - 1), name: 'the record before this input' },
    4: { q: (x, t) => R(x[t] - rec(x, t - 1)), name: 'how far this input beats the record' },
    7: { q: (x, t) => R(rec(x, t - 1) - x[t]), name: 'how far this input falls below the record' },
    6: { q: (x, t) => R(rec(x, t - 2) - x[t]), name: 'below the record from two steps back' },
    1: { q: (x, t) => R(rec(x, t - 3) - x[t]), name: 'below the record from three steps back' },
    8: { q: (x, t) => R(second(x, t - 1) - x[t]), name: 'below the second-best so far' },
  };
  const fits = {};
  function fit(cell) {
    if (fits[cell]) return fits[cell];
    const X = M.bank(2000, 11), ys = [], qs = [];
    for (let s = 0; s < 2000; s++) {
      const x = X.subarray(s * 10, s * 10 + 10), r = M.run(M.base, x);
      for (let t = 1; t < 10; t++) { ys.push(r.h[t + 1][cell]); qs.push(PANELS[cell].q(x, t)); }
    }
    let a = 0, b = 0; qs.forEach((q, i) => { a += q * ys[i]; b += q * q; });
    const k = a / b, ym = ys.reduce((s, v) => s + v, 0) / ys.length;
    let ss = 0, st = 0; ys.forEach((y, i) => { ss += (y - k * qs[i]) ** 2; st += (y - ym) ** 2; });
    return (fits[cell] = { k, r2: 1 - ss / st });
  }
  const W = DATA.weights;
  const term = (v, what, first) => `${v >= 0 ? (first ? '' : '+ ') : '− '}${Math.abs(v).toFixed(2)} × ${what}`;

  // A timeline figure: inputs on top, then one panel per cell in `cells()`, inputs draggable.
  function timeline(fig, bar, cells, formula) {
    let x = Float64Array.from([0.31, -1.2, 1.54, 0.1, -0.4, 1.95, -0.9, 0.66, 1.2, 0.4]);
    let r = M.run(M.base, x), drag = -1, geo = null;
    const g = M.rng(21);
    const cv = V.canvas(fig, (ctx, w, h) => {
      const list = cells(), left = 60, right = 24, top = 44, slot = (w - left - right) / 10;
      const aH = Math.min(150, h * 0.26), pH = (h - top - aH - 40 - (formula() ? 54 : 0)) / Math.max(1, list.length);
      const cx = t => left + slot * (t + 0.5);
      geo = { left, slot, mid: top + aH / 2, unit: aH / 6.4 };
      V.text(ctx, 'inputs', left - 50, top - 14, { size: 12, color: V.C.ink2 });
      ctx.strokeStyle = V.C.axis; ctx.beginPath(); ctx.moveTo(left, geo.mid); ctx.lineTo(w - right, geo.mid); ctx.stroke();
      for (let t = 0; t < 10; t++) {
        ctx.fillStyle = V.alpha(V.C.ink2, 0.75);
        const v = x[t] * geo.unit; V.roundRect(ctx, cx(t) - 12, Math.min(geo.mid, geo.mid - v), 24, Math.abs(v), 3); ctx.fill();
        V.text(ctx, `x${t}`, cx(t), top + aH + 14, { size: 11, align: 'center' });
      }
      ctx.strokeStyle = V.C.max; ctx.lineWidth = 2; ctx.beginPath();
      for (let t = 0; t < 10; t++) { const y = geo.mid - rec(x, t) * geo.unit; t ? ctx.lineTo(cx(t) - slot / 2, y) : ctx.moveTo(cx(t) - slot / 2, y); ctx.lineTo(cx(t) + slot / 2, y); }
      ctx.stroke();
      V.text(ctx, 'record so far', w - right, top - 14, { size: 12, color: V.C.max, align: 'right' });
      list.forEach((cell, i) => {
        const y0 = top + aH + 34 + i * pH, base = y0 + pH - 22, f = fit(cell), P = PANELS[cell];
        const vals = Array.from({ length: 10 }, (_, t) => r.h[t + 1][cell]), qv = Array.from({ length: 10 }, (_, t) => f.k * P.q(x, t));
        const vmax = Math.max(1, ...vals, ...qv), sc = (pH - 40) / vmax;
        V.text(ctx, `cell ${cell}`, left - 50, y0 + 12, { size: 13, color: V.C.core, weight: 600 });
        V.text(ctx, `dashed: ${f.k.toFixed(1)} × ${P.name}   (match on 2,000 random inputs: R² ${f.r2.toFixed(2)})`, left, y0 + 12, { size: 12 });
        ctx.strokeStyle = V.C.axis; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(left, base); ctx.lineTo(w - right, base); ctx.stroke();
        for (let t = 0; t < 10; t++) { ctx.fillStyle = V.alpha(V.C.core, 0.85); V.roundRect(ctx, cx(t) - 10, base - vals[t] * sc, 20, vals[t] * sc, 3); ctx.fill(); }
        ctx.strokeStyle = V.C.ink; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.5;
        for (let t = 0; t < 10; t++) { ctx.beginPath(); ctx.moveTo(cx(t) - 16, base - qv[t] * sc); ctx.lineTo(cx(t) + 16, base - qv[t] * sc); ctx.stroke(); }
        ctx.setLineDash([]);
      });
      const fm = formula();
      if (fm) fm.forEach((line, i) => V.text(ctx, line, left, h - 40 + i * 20, { size: 13, color: V.C.ink, base: 'middle' }));
    });
    const at = e => { const b = cv.cv.getBoundingClientRect(); return { t: Math.floor((e.clientX - b.left - geo.left) / geo.slot), v: Math.max(-3, Math.min(3, (geo.mid - (e.clientY - b.top)) / geo.unit)), y: e.clientY - b.top }; };
    const set = () => { r = M.run(M.base, x); cv.redraw(); };
    cv.cv.addEventListener('pointerdown', e => { const p = at(e); if (p.t >= 0 && p.t < 10 && Math.abs(p.y - geo.mid) < geo.unit * 3.4) { drag = p.t; x[drag] = p.v; cv.cv.setPointerCapture(e.pointerId); set(); } });
    cv.cv.addEventListener('pointermove', e => { if (drag >= 0) { x[drag] = at(e).v; set(); } });
    cv.cv.addEventListener('pointerup', () => { drag = -1; });
    V.button(bar, 'deal new numbers', () => { x = Float64Array.from({ length: 10 }, g); set(); });
    bar.append('drag the gray bars to change the inputs');
    return cv;
  }

  Story.chapter('record', {
    title: 'The record keeper',
    steps: [
      `<p>Start with <span class="core">cell 2</span>. Its yellow bars show its value after each input. Watch the orange line on top: the <b>record so far</b>, the largest number seen yet (or zero, if all were negative).</p>
       <p>Cell 2 climbs when a new record arrives and otherwise holds still. It <b>is</b> the record, scaled up about seventeen times and running one step behind.</p>`,
      `<p>How do the weights make it hold? Look at its formula under the figure. It has almost no input weight, so new numbers don't reach it directly. It keeps almost all of its own value each step. And it adds <span class="core">cell 4</span> times a weight.</p>
       <p>So cell 2 only grows when cell 4 fires.</p>`,
      `<p><span class="core">Cell 4</span> is the <b>jump</b>: how far the new number beats the record, and zero if it doesn't. Its formula adds the input with a big positive weight and subtracts cell 2, the record.</p>
       <p>A new record makes cell 4 fire. One step later, cell 2 adds that jump. Records only go up, so cell 2 climbs a staircase.</p>`,
      `<p>Drag the gray bars or deal new numbers: the yellow bars follow the dashed lines on every input, not just this one.</p>
       <details><summary>Why cell 4 subtracts itself</summary>Cell 2 runs one step behind, so on the step after a record it still holds the old one. Cell 4's weight on itself, close to −1, subtracts the jump it just reported, so it compares against the new record anyway.</details>`,
    ],
    mount(fig, bar) {
      let stage = 0;
      const cv = timeline(fig, bar, () => (stage >= 2 ? [2, 4] : [2]), () => {
        if (stage < 1) return null;
        const lines = [`cell 2 = max(0, ${term(W.Wh[2][2], 'cell 2', true)} ${term(W.Wh[2][4], 'cell 4')} ${term(W.Wi[2], 'input')} + small terms)`];
        if (stage >= 2) lines.push(`cell 4 = max(0, ${term(W.Wi[4], 'input', true)} ${term(W.Wh[4][2], 'cell 2')} ${term(W.Wh[4][4], 'cell 4')} + small terms)`);
        return lines;
      });
      return { step(k) { stage = k; cv.redraw(); } };
    },
  });

  Story.chapter('compare', {
    title: 'How far below the record?',
    steps: [
      `<p>Four more core cells answer one question: <b>how far below a record did the new number land?</b></p>
       <p><span class="core">Cell 7</span> measures it against the record so far. It adds the input with a big <i>negative</i> weight and adds cell 2, the record, so it is positive exactly when the new number is lower.</p>`,
      `<p>The other three ask the same question against a different record. <span class="core">Cell 6</span> uses the record from two steps back, and <span class="core">cell 1</span> the one from three steps back. <span class="core">Cell 8</span> compares against the second-best number so far.</p>
       <p>Cell 1 matches its description least well. The descriptions are good, not perfect.</p>`,
      `<p>Why would a network care how far below the record a number lands? Because the second-largest number is <b>the one that landed just below the record</b>. The smaller cell 7's reading, the more a number looks like the runner-up.</p>
       <p>Together the six core cells keep the books. The next question is how the network remembers <b>when</b> things happened.</p>`,
    ],
    mount(fig, bar) {
      let stage = 0;
      const cv = timeline(fig, bar, () => (stage >= 1 ? [7, 6, 1, 8] : [7]), () =>
        [`cell 7 = max(0, ${term(W.Wi[7], 'input', true)} ${term(W.Wh[7][2], 'cell 2')} ${term(W.Wh[7][4], 'cell 4')} + small terms)`]);
      return { step(k) { stage = k; cv.redraw(); } };
    },
  });
})();
