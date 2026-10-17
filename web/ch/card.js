// Chapter 14: the whole machine on one card. Every cell's job; timers are described by their impulse responses: a single
// 1 at position p leaves the memory each cell holds at the end, computed from the weights.
Story.chapter('sandbox', {
  title: 'The whole machine on one card',
  steps: [
    `<p>Here is everything on one card. Six core cells keep the books: the record, the jump past it, and four comparators measuring how far a new number lands below a record.</p>
     <p>The other ten are <b>timers</b>. Feed the network a single 1 at one position and see what each cell holds at the end: each one lights up for its own range of positions. Together they remember <i>when</i> the big numbers arrived, which is what the clock reads.</p>`,
    `<p>Want to poke at it yourself? <a href="explorer/index.html">The explorer</a> lets you click any cell or weight, edit any input, and see the cascade behind any answer.</p>
     <p>Every number on this page was computed from the 432 weights in your browser, or quoted from an experiment you can rerun.</p>`,
  ],
  mount(fig) {
    const ROLE = { 2: 'the record so far', 4: 'the jump past the record', 7: 'how far below the record', 6: 'below the record from two steps back', 1: 'below the record from three steps back', 8: 'below the second-best so far' };
    const imp = Array.from({ length: 10 }, (_, p) => { const x = new Array(10).fill(0); x[p] = 1; return M.run(M.base, x).h[10]; });
    const cv = V.canvas(fig, (ctx, w, h) => {
      const left = 30, top = 40, rh = Math.min(36, (h - top - 30) / 16), gx = w * 0.55, cw = Math.min(28, (w - gx - 30) / 10);
      V.text(ctx, 'cell', left, top - 14, { size: 12, color: V.C.ink2 });
      V.text(ctx, 'what it holds after a single 1 at position …', gx, top - 14, { size: 12, color: V.C.ink2 });
      for (let p = 0; p < 10; p++) V.text(ctx, String(p), gx + p * cw + cw / 2, top + 2, { size: 10, align: 'center' });
      [2, 4, 7, 6, 1, 8, 0, 3, 5, 9, 10, 11, 12, 13, 14, 15].forEach((i, row) => {
        const y = top + 12 + row * rh, col = V.cellColor(i), resp = imp.map(hv => hv[i]), mx = Math.max(...resp);
        V.text(ctx, `cell ${i}`, left, y + rh / 2 + 4, { size: 13, color: col, weight: 600 });
        let desc = ROLE[i];
        if (!desc) {
          // positions within 80% of the peak, consecutive runs joined: "0–2, 7"
          const on = resp.map((v, p) => (mx > 0 && v >= 0.8 * mx ? p : -1)).filter(p => p >= 0), runs = [];
          on.forEach(p => (runs.length && runs[runs.length - 1][1] === p - 1 ? (runs[runs.length - 1][1] = p) : runs.push([p, p])));
          desc = runs.length ? `timer: strongest for a 1 at position ${runs.map(([a, b]) => (a === b ? a : `${a}–${b}`)).join(', ')}` : 'timer: silent on a single 1';
        }
        V.text(ctx, desc, left + 70, y + rh / 2 + 4, { size: 13, color: V.C.ink2 });
        resp.forEach((v, p) => { ctx.fillStyle = mx > 0 ? V.alpha(col, 0.15 + 0.85 * Math.max(0, v) / mx) : V.C.surface2; ctx.fillRect(gx + p * cw + 1, y + 2, cw - 2, rh - 4); });
      });
    });
    return { step() { cv.redraw(); } };
  },
});
