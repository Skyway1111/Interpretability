// Chapter 15, rarer and rarer: GPT-2 on every sentence of the mixed-up-names family. How rare confident mistakes get;
// how many each searcher finds in a fixed budget; the fit's lead over cross-entropy growing with rarity; and counting,
// whose lead grows too once the budget lets the fit see the tail (experiments/llm_ioi.py, research/findings/llm-baselines.md).
Story.chapter('rarer', {
  title: 'Rarer and rarer',
  steps: [
    `<p><a data-ch="tail"></a> asked whether understanding a model pays more as its failures get rarer. For the tiny network the answer was no: the corners' edge over a generic sampler stayed flat. To ask the same of GPT-2, rare has to mean rare.</p>
     <p>So GPT-2 ran on every sentence of the mixed-up-names family, <b data-fact="ioi_n"></b> of them, each counted once. It picks the wrong name on <b data-fact="ioi_r0"></b>. Confident mistakes are far rarer: <b data-fact="ioi_r2"></b> at a margin of 2, and at a margin of 5 just <b data-fact="ioi_k5"></b> sentences, <b data-fact="ioi_r5"></b>.</p>`,
    `<p>Now search. Each searcher gets the same budget of runs and tries to find as many confident mistakes as it can. <b>Random</b> picks sentences blindly. <b>Cross-entropy</b> learns which choice in each slot tends to fail, and nothing more. <b>The fit</b> models the margin as votes plus pairs and triples of slots, like the votes read in context in <a data-ch="gpt2"></a>, with a small network for what those miss, and refits every 64 runs.</p>
     <p>At a margin of 3 the fit finds <b data-fact="ioi_fit3"></b>. Cross-entropy finds <b data-fact="ioi_ce3"></b>, and the same kind of fit refit only 8 times finds <b data-fact="ioi_old3"></b>: each failure it finds points the next batch at its neighbors.</p>`,
    `<p>Here is the answer <a data-ch="tail"></a> was after. The fit's lead over cross-entropy grows as the mistakes get rarer, from <b data-fact="ioi_lead0"></b>× at a margin of 0 to <b data-fact="ioi_lead3"></b>× at a margin of 3. Understanding pays more for rarer failures, at least when the job is finding them.</p>`,
    `<p>Counting them is harder. To estimate how often GPT-2 fails, the fit samples where it expects failures and reweights what it finds. Scored on average over many tries, with <span data-fact="ioi_big"></span> runs it beats plain sampling by <b data-fact="ioi_est0"></b>× at a margin of 0, <b data-fact="ioi_est3"></b>× at 3 and <b data-fact="ioi_est5"></b>× at 5. Cross-entropy stays within <span data-fact="ioi_ce32"></span>× of plain sampling. With <span data-fact="ioi_mid"></span> runs the fit's lead is only <span data-fact="ioi_est8"></span>×: it needs enough runs to see the tail.</p>
     <p>Every failure the fit finds it counts exactly, so the rarer the failures, the more of them it has simply found. The rarest share a handful of choices (<span data-fact="ioi_slots5"></span>), which a slot-by-slot learner like cross-entropy can stumble on too: at a margin of 5 it narrows the fit's lead to <b data-fact="ioi_edge5"></b>×.</p>`,
  ],
  mount(fig) {
    const D = DATA.ioi, levels = D.map(r => r.c);
    let stage = 0;
    // a log-scale y axis over decades, gridlines recessive; returns the value -> y map
    const logY = (ctx, left, top, pw, ph, lo, hi, label) => {
      const Y = v => top + ph - (Math.log10(v) - lo) / (hi - lo) * ph;
      for (let e = Math.ceil(lo); e <= hi; e++) {
        ctx.strokeStyle = V.C.grid; ctx.lineWidth = 1; V.hline(ctx, left, left + pw, Y(10 ** e));
        V.text(ctx, label(10 ** e), left - 8, Y(10 ** e), { size: 11, align: 'right', base: 'middle' });
      }
      return Y;
    };
    const xAxis = (ctx, X, y, n) => levels.slice(0, n).forEach((c, i) => V.text(ctx, `margin ≥ ${c}`, X(i), y, { size: 12, align: 'center', color: V.C.ink2 }));
    const cv = V.canvas(fig, (ctx, w, h) => {
      const left = 90, top = 80, pw = w - left - 40, ph = h - top - 100, n = levels.length;
      const X = i => left + (i + 0.5) * pw / n;
      if (stage === 0) {
        V.text(ctx, 'Share of the family GPT-2 gets wrong, by how confident it is', left, top - 40, { size: 12.5, color: V.C.ink2, weight: 600 });
        V.text(ctx, 'log scale', left, top - 22, { size: 11.5 });
        const Y = logY(ctx, left, top, pw, ph, -7, 0, v => v >= 0.01 ? `${Math.round(v * 100)}%` : `10${'⁻'}${'⁰¹²³⁴⁵⁶⁷⁸⁹'[Math.round(-Math.log10(v))]}`);
        ctx.strokeStyle = V.C.ink2; ctx.lineWidth = 2; ctx.beginPath(); D.forEach((r, i) => (i ? ctx.lineTo(X(i), Y(r.rate)) : ctx.moveTo(X(i), Y(r.rate)))); ctx.stroke(); ctx.lineWidth = 1;
        D.forEach((r, i) => {
          ctx.fillStyle = V.C.wrong; ctx.beginPath(); ctx.arc(X(i), Y(r.rate), 5, 0, 7); ctx.fill();
          V.text(ctx, `${r.k.toLocaleString()} sentences`, X(i), Y(r.rate) - 14, { size: 11, align: 'center', color: V.C.ink });
        });
        xAxis(ctx, X, top + ph + 22, n);
      } else if (stage === 1 || stage === 2) {
        const S = D.map(r => r.search8192), series = [['random', 'random', V.M3.random], ['cross-entropy', 'cross-entropy', V.M3.ce], ['adaptive', 'the fit', V.M3.fit]];
        if (stage === 1) {
          V.text(ctx, 'Confident mistakes found in 8,192 runs', left, top - 40, { size: 12.5, color: V.C.ink2, weight: 600 });
          V.text(ctx, 'log scale; random is the expected count', left, top - 22, { size: 11.5 });
          const Y = logY(ctx, left, top, pw, ph, -2, 4, v => v >= 1 ? v.toLocaleString() : String(v));
          const bw = pw / n / 4.5;
          D.forEach((r, i) => series.forEach(([key, , col], j) => {
            const v = Math.max(S[i][key], 0.01), x = X(i) + (j - 1) * (bw + 2) - bw / 2;
            ctx.fillStyle = col; V.roundRect(ctx, x, Y(v), bw, Y(0.01) - Y(v), [4, 4, 0, 0]); ctx.fill();
            if (key === 'adaptive' && S[i][key] >= 1) V.text(ctx, S[i][key].toLocaleString(), x + bw / 2, Y(v) - 6, { size: 11, align: 'center', color: V.C.ink });
          }));
          xAxis(ctx, X, top + ph + 22, n);
          V.legend(ctx, left, top + ph + 52, series.map(([, name, col]) => [name, col]));
        } else {
          const m = 5, lead = D.slice(0, m).map(r => r.search8192.adaptive / r.search8192['cross-entropy']), hi = Math.max(...lead) * 1.2;
          const X5 = i => left + (i + 0.5) * pw / m, Yl = v => top + ph - v / hi * ph;
          V.text(ctx, "The fit's lead: its failures found over cross-entropy's, 8,192 runs", left, top - 40, { size: 12.5, color: V.C.ink2, weight: 600 });
          for (let v = 0; v <= hi; v += 5) { ctx.strokeStyle = V.C.grid; ctx.lineWidth = 1; V.hline(ctx, left, left + pw, Yl(v)); V.text(ctx, `${v}×`, left - 8, Yl(v), { size: 11, align: 'right', base: 'middle' }); }
          ctx.strokeStyle = V.M3.fit; ctx.lineWidth = 2; ctx.beginPath(); lead.forEach((v, i) => (i ? ctx.lineTo(X5(i), Yl(v)) : ctx.moveTo(X5(i), Yl(v)))); ctx.stroke(); ctx.lineWidth = 1;
          lead.forEach((v, i) => {
            ctx.fillStyle = V.M3.fit; ctx.beginPath(); ctx.arc(X5(i), Yl(v), 5, 0, 7); ctx.fill();
            V.text(ctx, `${v.toFixed(0)}×`, X5(i), Yl(v) - 12, { size: 12, align: 'center', color: V.C.ink, weight: 600 });
          });
          xAxis(ctx, X5, top + ph + 22, m);
          V.text(ctx, `At a margin of 5 only the fit found any of the ${D[5].k}`, left + pw, top + ph + 52, { size: 11.5, align: 'right' });
        }
      } else {
        const E = D.map(r => r.est32768), bw = pw / n / 3.5;
        V.text(ctx, 'Estimating the rate with 32,768 runs: how many times better than plain sampling, on average', left, top - 40, { size: 12.5, color: V.C.ink2, weight: 600 });
        V.text(ctx, 'log scale', left, top - 22, { size: 11.5 });
        const Y = logY(ctx, left, top, pw, ph, -1, 2, v => `${v}×`);
        ctx.strokeStyle = V.C.ink2; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(left, Y(1)); ctx.lineTo(left + pw, Y(1)); ctx.stroke(); ctx.setLineDash([]);
        D.forEach((r, i) => [['cross-entropy', V.M3.ce], ['adaptive', V.M3.fit]].forEach(([key, col], j) => {
          const v = E[i][key], x = X(i) + (j - 0.5) * (bw + 2) - bw / 2;
          ctx.fillStyle = col; V.roundRect(ctx, x, Y(v), bw, Y(0.1) - Y(v), [4, 4, 0, 0]); ctx.fill();
          V.text(ctx, `${v < 10 ? v.toFixed(1) : v.toFixed(0)}×`, x + bw / 2, Y(v) - 6, { size: 11, align: 'center', color: V.C.ink });
        }));
        xAxis(ctx, X, top + ph + 22, n);
        V.legend(ctx, left, top + ph + 52, [['cross-entropy', V.M3.ce], ['the fit', V.M3.fit]]);
        V.text(ctx, 'dashed line: plain sampling, 1×', left + pw, top + ph + 52, { size: 11.5, align: 'right' });
      }
    });
    return { step(k) { stage = k; cv.redraw(); } };
  },
});
