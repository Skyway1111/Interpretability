// Chapter 10: confident mistakes. How rare they are, one of them, the shortcut behind it read from the weights
// (Wo relu(-Wi): a last input far below the record vetoes position 9), and what knowing it buys a search.
Story.chapter('tail', {
  title: 'Confident mistakes',
  steps: [
    `<p>Most mistakes happen near ties, where the network is unsure: its top two scores are almost equal. A few are different. The network's favorite beats the right answer by a mile. It is <b>confidently wrong</b>.</p>
     <p>The chart counts how confidently wrong the network is, over many random inputs. Right of zero is wrong. Notice the scale: each grid line up is ten times more inputs.</p>
     <p>The most confident mistakes we measure are rare. In copies of this network with slightly jiggled weights, typically about <b data-fact="rare_c8"></b> random inputs lands there.</p>`,
    `<p>Here is one. The <span class="second">second-largest</span> number is the last one, at position 9. It's negative, but every number except the largest is even lower.</p>
     <p>The network answers a different position, and it isn't close. Position 9, the right answer, gets the <b>worst</b> score of all.</p>`,
    `<p>Why? Look at what the last number alone does. A negative last number lands far below the record, so the comparator, <span class="core">cell 7</span>, fires hard. Its out weights vote heavily <b>against position 9</b> and gently for everything else.</p>
     <p>That is all in the weights. Per unit of the last number, they put position 9 <b data-fact="tail_D"></b> points behind the rest. On the real mistakes of this kind we measure <b data-fact="tail_slope"></b>.</p>`,
    `<p>It's a <b>shortcut</b>. On ordinary inputs, a last number far below the record is almost never the second-largest, so voting against it is a great bet. It only fails in a corner where everything else is lower still, a corner training almost never visited. At the rarest level, <b data-fact="tail_share_c8"></b> of the confident mistakes come from this one corner.</p>
     <p>Knowing the corner pays. Testing inputs from such corners finds these mistakes about <b data-fact="modes_c8"></b>× faster than random testing. A smart search that ignores the structure manages <b data-fact="ce_c8"></b>×.</p>`,
  ],
  mount(fig) {
    const x = [0.61, -0.86, -0.86, -0.96, -0.84, -1.13, -0.75, -1.56, -0.93, -0.74];
    const W = M.base, N = 16;
    const alone = Array.from({ length: 10 }, (_, k) => { let s = 0; for (let j = 0; j < N; j++) s += W.Wo[k * N + j] * Math.max(0, -W.Wi[j]); return s * Math.abs(x[9]); });
    const cell7 = W.Wo[9 * N + 7] * Math.max(0, -W.Wi[7]);
    let stage = 0, hist = null;
    function histogram() {
      const n = 200000, lo = -30, hi = 15, nb = 90, cnt = new Float64Array(nb);
      for (const c of M.margins(W, n, 29)) { const b = Math.floor((c - lo) / (hi - lo) * nb); if (b >= 0 && b < nb) cnt[b]++; }
      return { lo, hi, nb, cnt, n };
    }
    const scores = (ctx, L, x0, y0, w, h, title, color) => {
      const lmax = 45, zero = y0 + h * 0.55, bw = w / 10;
      V.text(ctx, title, x0, y0 - 6, { size: 12, color: V.C.ink2 });
      ctx.strokeStyle = V.C.axis; ctx.beginPath(); ctx.moveTo(x0, zero); ctx.lineTo(x0 + w, zero); ctx.stroke();
      L.forEach((v, k) => {
        const y = zero - (v / lmax) * h * 0.5, cx = x0 + bw * (k + 0.5);
        ctx.fillStyle = k === 9 ? V.C.second : color; V.roundRect(ctx, cx - bw * 0.3, Math.min(y, zero), bw * 0.6, Math.abs(zero - y), 3); ctx.fill();
        V.text(ctx, V.fmt(v, 0), cx, v >= 0 ? y - 5 : y + 14, { size: 10, align: 'center', color: V.C.ink2 });
        V.text(ctx, String(k), cx, y0 + h + 12, { size: 11, align: 'center', color: k === 9 ? V.C.second : V.C.muted });
      });
    };
    const cv = V.canvas(fig, (ctx, w, h) => {
      if (stage === 0) {
        hist = hist || histogram();
        const left = 70, right = 30, top = 40, bottom = 60, pw = w - left - right, ph = h - top - bottom;
        const ymax = Math.log10(Math.max(...hist.cnt)), X = c => left + (c - hist.lo) / (hist.hi - hist.lo) * pw, Y = v => top + ph - (v / (ymax + 0.3)) * ph;
        for (let d = 0; d <= Math.ceil(ymax); d++) { ctx.strokeStyle = V.C.grid; ctx.beginPath(); ctx.moveTo(left, Y(d)); ctx.lineTo(left + pw, Y(d)); ctx.stroke(); V.text(ctx, (10 ** d).toLocaleString(), left - 8, Y(d) + 4, { size: 11, align: 'right' }); }
        ctx.fillStyle = V.alpha(V.C.wrong, 0.10); ctx.fillRect(X(0), top, X(hist.hi) - X(0), ph);
        const bw = pw / hist.nb;
        hist.cnt.forEach((c, b) => { if (!c) return; const v = Math.log10(c) + 0.3, c0 = hist.lo + (b + 0.5) * (hist.hi - hist.lo) / hist.nb; ctx.fillStyle = c0 > 0 ? V.C.wrong : V.C.ink2; ctx.fillRect(left + b * bw + 1, Y(v), bw - 2, top + ph - Y(v)); });
        for (const c of [0, 8]) { ctx.strokeStyle = V.C.ink; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(X(c), top); ctx.lineTo(X(c), top + ph); ctx.stroke(); ctx.setLineDash([]); }
        V.text(ctx, 'right', X(-4), top + 14, { size: 12, align: 'center', color: V.C.ink2 }); V.text(ctx, 'wrong', X(4), top + 14, { size: 12, align: 'center', color: V.C.wrong });
        V.text(ctx, 'most confident level →', X(8) + 6, top + 34, { size: 11, color: V.C.ink2 });
        V.text(ctx, 'how far the network\'s favorite beats the right answer (per unit of input size)', left + pw / 2, h - 18, { size: 12, align: 'center', color: V.C.ink2 });
        V.text(ctx, `${hist.n.toLocaleString()} random inputs`, left, h - 40, { size: 11 });
      } else {
        const r = M.run(W, x), o = M.order(x), pad = 40, colW = (w - 3 * pad) / 2;
        // the input
        const slot = Math.min(48, (w - 80) / 10), tx = (w - slot * 10) / 2, mid = 92, unit = 30;
        ctx.strokeStyle = V.C.axis; ctx.beginPath(); ctx.moveTo(tx, mid); ctx.lineTo(tx + slot * 10, mid); ctx.stroke();
        x.forEach((v, t) => { ctx.fillStyle = V.rankColor(o.indexOf(t)); const cx = tx + slot * (t + 0.5); V.roundRect(ctx, cx - slot * 0.3, Math.min(mid, mid - v * unit), slot * 0.6, Math.abs(v * unit), 3); ctx.fill(); V.text(ctx, V.fmt(v), cx, v >= 0 ? mid - v * unit - 6 : mid - v * unit + 14, { size: 10, align: 'center', color: V.C.ink2 }); });
        V.text(ctx, 'the input', tx, 26, { size: 12, color: V.C.ink2 });
        const ans = M.argmax(r.logits);
        V.text(ctx, `network answers ${ans} ✗   (right answer: 9)`, w / 2, 168, { size: 15, align: 'center', color: V.C.wrong, weight: 600 });
        const sy = 220, sh = h - sy - 70;
        scores(ctx, Array.from(r.logits), pad, sy, stage >= 2 ? colW : w - 2 * pad, sh, 'the network\'s scores', V.alpha(V.C.ink2, 0.6));
        if (stage >= 2) {
          scores(ctx, alone, 2 * pad + colW, sy, colW, sh, 'the last number alone: |x9| × out · max(0, −in)', V.alpha(V.C.core, 0.7));
          V.text(ctx, `cell 7's share of the veto on position 9: ${V.fmt(cell7 * Math.abs(x[9]), 0)} of ${V.fmt(alone[9], 0)}`, 2 * pad + colW, h - 22, { size: 12, color: V.C.core });
        }
      }
    });
    return { step(k) { stage = k; cv.redraw(); } };
  },
});
