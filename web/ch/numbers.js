// Chapter 1: the 432 weights as Hilton posted them, grouped, with the core rows marked.
Story.chapter('numbers', {
  title: '432 numbers',
  hint: { text: 'Hover a square to read its number', icon: 'hover' },
  steps: [
    `<p>This is a complete neural network. Every number it uses is in this picture: <b>432</b> of them. Blue squares are positive numbers, red squares are negative, and the stronger the color, the bigger the number.</p>
     <p>Hover over any square to read it.</p>`,
    `<p>Researchers at the Alignment Research Center trained this network, published it, and asked a simple question: <b>can anyone explain what these numbers do?</b></p>
     <p>Months later they reported no real progress. One of them pointed out that finishing by the end of the year works out to four hours per number.</p>`,
    `<p>The numbers come in three grids, and each row of all three belongs to one of the network's 16 memory <b>cells</b>.</p>
     <p><b>Input weights</b>: one number per cell, saying how a new input enters it. <b>Memory weights</b>: 256 numbers saying how the cells push each other around. <b>Output weights</b>: 160 numbers turning the cells into an answer.</p>`,
    `<p>By the end of this page you will know what every row does. Six of the cells, marked in <span class="core">amber</span>, do the core bookkeeping. The other ten, in <span class="place">rose</span>, keep time.</p>
     <p>Let's start with the job the network was trained to do.</p>`,
  ],
  mount(fig) {
    const W = DATA.weights;
    const maxabs = a => Math.max(...a.flat().map(Math.abs));
    const mats = [
      { title: 'Input weights', sub: 'how an input enters each cell', cols: 1, get: (i) => W.Wi[i], scale: maxabs(W.Wi), name: (i) => `W<sub>in</sub>[${i}]`, what: (i) => `input → Cell ${i}` },
      { title: 'Memory weights', sub: 'how each cell pushes each cell', cols: 16, get: (i, j) => W.Wh[i][j], scale: maxabs(W.Wh), name: (i, j) => `W<sub>mem</sub>[${i}, ${j}]`, what: (i, j) => `Cell ${j} → Cell ${i}` },
      { title: 'Output weights', sub: 'how each cell scores each position', cols: 10, get: (i, j) => W.Wo[j][i], scale: maxabs(W.Wo), name: (i, j) => `W<sub>out</sub>[${j}, ${i}]`, what: (i, j) => `Cell ${i} → position ${j}` },
    ];
    let stage = 0, show = 0, hot = null, boxes = [];
    const tok = {};

    const cv = V.canvas(fig, (ctx, w, h) => {
      const gap = 30, left = 66, bottom = 72, head = 92;
      const s = Math.max(8, Math.min((h - head - bottom) / 16, (w - left - 24 - 2 * gap) / 27));
      const top = head + Math.max(0, (h - head - bottom - 16 * s) / 2);
      const total = 27 * s + 2 * gap, x0 = left + Math.max(0, (w - left - 24 - total) / 2);
      boxes = [];
      // the sign scale
      V.legend(ctx, x0, 26, [['positive', V.C.pos], ['negative', V.C.neg]]);
      V.text(ctx, 'stronger color, bigger number', x0 + 190, 26, { size: 12, base: 'middle' });
      let x = x0;
      mats.forEach((m, mi) => {
        const a = Math.max(0, Math.min(1, show * 3 - mi));
        for (let i = 0; i < 16; i++) for (let j = 0; j < m.cols; j++) {
          const v = m.get(i, j);
          ctx.globalAlpha = a;
          ctx.fillStyle = V.diverge(v, m.scale);
          V.rect(ctx, x + j * s + 1, top + i * s + 1, s - 2, s - 2);
          if (s >= 30) V.text(ctx, V.fmt(v, Math.abs(v) >= 10 ? 0 : 1), x + j * s + s / 2, top + i * s + s / 2 + 1, { color: Math.abs(v) / m.scale > 0.45 ? '#fff' : V.C.ink2, size: 9, align: 'center', base: 'middle' });
          boxes.push({ x: x + j * s, y: top + i * s, s, m, i, j, v });
        }
        ctx.globalAlpha = 1;
        if (stage >= 2) {
          V.text(ctx, m.title, x + m.cols * s / 2, top - 34, { color: V.C.ink, size: 14, align: 'center', weight: 600 });
          V.text(ctx, m.sub, x + m.cols * s / 2, top - 17, { size: 11.5, align: 'center' });
          V.text(ctx, `${16 * m.cols} numbers`, x + m.cols * s / 2, top + 16 * s + 22, { color: V.C.ink2, size: 12.5, align: 'center' });
          if (m.cols > 1 && s >= 13) for (let j = 0; j < m.cols; j++) V.text(ctx, String(j), x + j * s + s / 2, top - 4, { size: 9.5, align: 'center', color: V.C.axis });
          if (m.cols > 1) V.text(ctx, m.cols === 16 ? 'from Cell 0 to 15' : 'position 0 to 9', x + m.cols * s / 2, top + 16 * s + 40, { size: 11, align: 'center' });
        }
        m.x = x; x += m.cols * s + gap;
      });
      for (let i = 0; i < 16; i++) {
        const core = V.CORE.includes(i);
        V.text(ctx, `Cell ${i}`, x0 - 10, top + i * s + s / 2, { color: stage >= 3 ? (core ? V.C.core : V.C.place) : V.C.ink2, size: 12, align: 'right', base: 'middle', weight: stage >= 3 && core ? 600 : 400 });
        if (stage >= 3 && core) { ctx.strokeStyle = V.C.core; ctx.lineWidth = 2; ctx.strokeRect(x0 - 1, top + i * s, x - gap - x0 + 2, s); }
      }
      if (hot) { ctx.strokeStyle = V.C.ink; ctx.lineWidth = 2; ctx.strokeRect(hot.x + 0.5, hot.y + 0.5, hot.s - 1, hot.s - 1); }
    });

    cv.cv.addEventListener('mousemove', e => {
      const { x: px, y: py } = cv.pt(e);
      hot = boxes.find(b => px >= b.x && px < b.x + b.s && py >= b.y && py < b.y + b.s) || null;
      V.tip(hot ? `<b>${hot.m.name(hot.i, hot.j)} = ${V.fmt(hot.v, 3)}</b><br>${hot.m.what(hot.i, hot.j)}` : null, e.clientX, e.clientY);
      cv.redraw();
    });
    cv.cv.addEventListener('mouseleave', () => { hot = null; V.tip(null); cv.redraw(); });

    return {
      step(k) {
        stage = k;
        if (show < 1) V.tween(tok, 1400, t => { show = t; cv.redraw(); }); else cv.redraw();
      },
    };
  },
});
