// Chapter 2: the task. Ten numbers drop in; ranks light up; the network answers; drag bars to try to fool it.
Story.chapter('game', {
  title: 'The game',
  steps: [
    `<p>Here is the whole job. Ten numbers arrive, one at a time, from position 0 to position 9. Some are positive and some negative.</p>
     <p>When the last one lands, the network must point to <b>where the second-largest number was</b>.</p>`,
    `<p>The <span class="max">largest</span> is orange, the <span class="second">second-largest</span> is green, and the <span class="third">third</span> is violet. The right answer is the green one's position.</p>
     <p>For you this is easy: you can see all ten at once. The network can't. It reads each number once, in order, and can never look back, so it has to <b>remember</b> what it has seen.</p>`,
    `<p>The arrow shows the network's answer. It is right on <b data-fact="acc"></b> of random inputs.</p>
     <p><b>Drag any bar</b> to change a number, or deal new ones, and watch the answer follow.</p>`,
    `<p>Now try to make it fail. Here's a hint: make the second- and third-largest numbers <b>almost equal</b>.</p>
     <p>Hold on to whatever you find. By chapter 8 you'll know exactly why it happens.</p>`,
  ],
  mount(fig, bar) {
    let x = Float64Array.from([0.31, -1.2, 1.54, 0.1, -0.4, 1.05, -0.9, 0.66, -0.1, 0.4]);
    let stage = 0, landed = 10, drag = -1;
    const tally = { right: 0, n: 0 }, tok = {}, g = M.rng(7);
    const read = bar.appendChild(document.createElement('span'));
    read.className = 'readout';

    const geo = (w, h) => {
      const left = 50, right = 30, slot = (w - left - right) / 10;
      return { left, right, slot, mid: h * 0.55, unit: h * 0.13 };
    };
    const cv = V.canvas(fig, (ctx, w, h) => {
      const { left, right, slot, mid, unit } = geo(w, h);
      const o = M.order(x), rank = new Array(10); o.forEach((p, r) => (rank[p] = r));
      ctx.strokeStyle = V.C.axis; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(left - 10, mid); ctx.lineTo(w - right + 10, mid); ctx.stroke();
      for (const v of [-2, -1, 1, 2]) V.text(ctx, String(v).replace('-', '−'), left - 16, mid - v * unit + 4, { size: 11, align: 'right' });
      const r = M.run(M.base, x), ans = M.argmax(r.logits), q = o[1];
      for (let t = 0; t < 10; t++) {
        const cx = left + slot * (t + 0.5), bw = Math.min(46, slot * 0.6);
        const fall = Math.max(0, Math.min(1, landed - t));
        if (fall <= 0) { V.text(ctx, `x${t}`, cx, h - 18, { size: 12, align: 'center' }); continue; }
        const v = x[t] * V.ease(fall), y = mid - v * unit;
        ctx.globalAlpha = fall;
        ctx.fillStyle = stage >= 1 ? V.rankColor(rank[t]) : V.C.ink2;
        V.roundRect(ctx, cx - bw / 2, Math.min(y, mid), bw, Math.abs(v * unit), 4); ctx.fill();
        ctx.globalAlpha = 1;
        V.text(ctx, V.fmt(x[t]), cx, v >= 0 ? y - 8 : y + 18, { color: V.C.ink, size: 13, align: 'center', weight: 600 });
        V.text(ctx, `position ${t}`, cx, h - 18, { size: 11, align: 'center' });
      }
      if (stage >= 2 && landed >= 10) {
        const ax = left + slot * (ans + 0.5), good = ans === q;
        ctx.fillStyle = good ? V.C.right : V.C.wrong;
        ctx.beginPath(); ctx.moveTo(ax, 58); ctx.lineTo(ax - 9, 42); ctx.lineTo(ax + 9, 42); ctx.fill();
        V.text(ctx, `network: position ${ans} ${good ? '✓' : '✗'}`, ax, 30, { color: good ? V.C.right : V.C.wrong, size: 14, align: 'center', weight: 600 });
      }
      if (stage >= 2) read.textContent = tally.n ? `you dealt ${tally.n}: network right on ${tally.right}` : 'drag a bar, or deal new numbers';
    });

    function deal() {
      x = Float64Array.from({ length: 10 }, g);
      tally.n++; if (M.argmax(M.run(M.base, x).logits) === M.label(x)) tally.right++;
      drop();
    }
    function drop() { V.tween(tok, 1600, t => { landed = t * 10.5; cv.redraw(); }); }
    const valueAt = (e) => {
      const r = cv.cv.getBoundingClientRect(), { left, slot, mid, unit } = geo(cv.w, cv.h);
      return { t: Math.floor((e.clientX - r.left - left) / slot), v: Math.max(-3, Math.min(3, (mid - (e.clientY - r.top)) / unit)) };
    };
    cv.cv.addEventListener('pointerdown', e => { const p = valueAt(e); if (p.t >= 0 && p.t < 10 && stage >= 2) { drag = p.t; x[drag] = p.v; cv.cv.setPointerCapture(e.pointerId); cv.redraw(); } });
    cv.cv.addEventListener('pointermove', e => { if (drag >= 0) { x[drag] = valueAt(e).v; cv.redraw(); } });
    cv.cv.addEventListener('pointerup', () => { drag = -1; });
    cv.cv.style.cursor = 'ns-resize';
    V.button(bar, 'deal new numbers', deal);
    V.button(bar, 'replay', drop);

    return {
      step(k) {
        const first = stage === 0 && k === 0;
        stage = k;
        if (first) { landed = 0; drop(); } else cv.redraw();
      },
    };
  },
});
