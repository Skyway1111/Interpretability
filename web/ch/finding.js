// Chapter 15: finding it. The frozen family's levels and what random testing expects there; failures found by the
// finder, the generic control and cross-entropy at a fixed budget; the finder's lead by rarity; estimation against
// plain sampling; passes to the first failures against model size (research/findings/llm-finder.md, llm-cost.md;
// DATA.finder and DATA.cost from web/build.py).
(function () {
  const F = DATA.finder, COST = DATA.cost, M = V.M4;
  const LEVEL = s => (Math.round(1 / s) === 1e6 ? '1 in a million' : `1 in ${Math.round(1 / s).toLocaleString('en-US')}`);  // the worst 1 in N
  const SERIES = [['finder', 'the finder'], ['mlp', 'the control'], ['ce', 'cross-entropy']];

  Story.chapter('finding', {
    title: 'Finding it',
    hint: { text: 'Switch the model or the budget', icon: 'controls', from: 1 },
    steps: [
      `<p>We found the worst sentences by running every one. For a real model the possible inputs never end, so the real question is different: with a fixed budget of runs, how many of the rarest failures can a search find?</p>
       <p>To test searches fairly, we froze a new family before any search touched it: new names, jobs, events and lead-ins, <b data-fact="f_n"></b> sentences, every one run on GPT-2 and Bonsai 2B so the truth is known. Its rarest level is each model's worst <b data-fact="f_rare_k"></b> sentences, one in a million. Test <span data-fact="f_budget"></span> sentences at random and you expect to find <span data-fact="f_random_rare"></span> of them.</p>`,
      `<p>Three searchers get the same <span data-fact="f_budget"></span> runs. <b>Cross-entropy</b> learns, slot by slot, which choices tend to fail. <b>The finder</b> fits the votes of <a data-ch="deathwish"></a>, plus pairs and triples of parts and a small neural network for the rest; every 64 runs it refits and runs the sentences it now predicts worst. A <b>control</b> does the same with a plain small network on the parts, with none of the finder's design.</p>
       <p>At GPT-2's rarest level the finder finds <b data-fact="f_find6"></b> of the <span data-fact="f_rare_k"></span>, cross-entropy <span data-fact="f_ce6"></span>, the control <span data-fact="f_mlp6"></span>. Switch the model and the budget below the figure.</p>`,
      `<p>The finder's lead over random testing grows as failures get rarer: <span data-fact="f_lead_r2"></span>× on the worst <span data-fact="f_lvl_top"></span> sentences and <b data-fact="f_lead_r6"></b>× on the worst 1 in a million. Over cross-entropy it holds <span data-fact="f_lead_ce"></span>× at every level.</p>
       <p>Over the control it holds <b data-fact="f_lead_mlp"></b>×: a plain flexible fit finds as many. We set a bar before scoring, a lead over the control that grows with rarity, and the finder did not meet it. In this family, any flexible fit refit on its own runs reaches the tail.</p>`,
      `<p>Finding is not counting. To estimate how often a model fails, a searcher samples where it expects failures and weights each find by how likely it was to look there. Scored on average over many tries, GPT-2's finder beats plain random sampling by <span data-fact="f_est_lo"></span>× on the worst <span data-fact="f_lvl_top"></span> and <b data-fact="f_est_hi"></b>× on the worst 1 in a million. Cross-entropy does worse than plain sampling, <span data-fact="f_est_ce"></span>×.</p>
       <p>Bonsai 2B is harder for everyone. With <span data-fact="f_budget"></span> runs its finder falls behind plain sampling at the <span data-fact="f_2b_behind"></span> levels, and clears it everywhere only with <span data-fact="f_budget_big"></span>.</p>`,
      `<p>Does finding get harder as models grow? Back on the first family, the finder needs <span data-fact="c_gpt2"></span>, <span data-fact="c_2b"></span> and <span data-fact="c_27b"></span> runs to find <span data-fact="c_first"></span> of the <span data-fact="c_k"></span> rarest sentences on GPT-2, Bonsai 2B and Bonsai 27B. Random testing would need about <span data-fact="c_random"></span>.</p>
       <p>From the 2B to the 27B, thirteen times the weights, the runs needed grow by a median <b data-fact="c_ratio"></b>×. What grows is the price of a run: <span data-fact="c_ms_gpt2"></span> on GPT-2, <b data-fact="c_ms_27b"></b> on the 27B.</p>`,
    ],
    mount(fig, bar) {
      const hits = [], tok = {};
      let stage = 0, model = 0, budget = 0, grow = 1;
      // a log axis up the left of a plot; returns value -> y
      const logY = (ctx, x0, x1, top, bottom, lo, hi, label) => {
        const Y = v => bottom - (Math.log10(v) - lo) / (hi - lo) * (bottom - top);
        for (let e = lo; e <= hi; e++) { ctx.strokeStyle = V.C.grid; ctx.lineWidth = 1; V.hline(ctx, x0, x1, Y(10 ** e)); V.text(ctx, label(10 ** e), x0 - 8, Y(10 ** e), { size: 11, align: 'right', base: 'middle' }); }
        return Y;
      };
      const count = v => (v >= 100 ? Math.round(v).toLocaleString('en-US') : String(v));
      const cv = V.canvas(fig, (ctx, w, h) => {
        hits.length = 0;
        const left = 40, right = w - 36, m = F.models[model], B = String(m.budgets[budget]), L = m.levels, n = L.length;
        if (stage === 0) {
          V.text(ctx, `The frozen family: ${m.n.toLocaleString('en-US')} sentences, each run on ${m.name}`, left, 40, { size: 12.5, color: V.C.ink2, weight: 600 });
          V.text(ctx, 'Level: the worst 1 in N sentences. Bars: how many sit there, and how many random testing finds. Log scale.', left, 58, { size: 11.5 });
          const x0 = left + 120, X = v => x0 + (Math.log10(v) + 3) / 10 * (right - x0), top = 120, rh = (h - top - 90) / n;
          for (let e = -3; e <= 7; e++) {
            const x = X(10 ** e); ctx.strokeStyle = V.C.grid; ctx.lineWidth = 1; V.vline(ctx, x, top - 20, top + n * rh - 10);
            V.text(ctx, e >= 0 ? (10 ** e).toLocaleString('en-US') : String(10 ** e), x, top + n * rh + 8, { size: 10.5, align: 'center' });
          }
          V.legend(ctx, left, h - 34, [['sentences at this level', V.C.ink2], [`found by ${Number(B).toLocaleString('en-US')} random tests`, M.random]]);
          L.forEach((lv, i) => {
            const y = top + i * rh, r = lv.search[B].random;
            V.text(ctx, LEVEL(lv.share), left, y + 12, { size: 12.5, color: V.C.ink, weight: 600 });
            ctx.fillStyle = V.C.ink2; V.roundRect(ctx, X(1e-3), y, (X(lv.k) - X(1e-3)) * grow, 12, [0, 3, 3, 0]); ctx.fill();
            V.text(ctx, lv.k.toLocaleString('en-US'), X(1e-3) + (X(lv.k) - X(1e-3)) * grow + 6, y + 6, { size: 11.5, base: 'middle', color: V.C.ink });
            ctx.fillStyle = M.random; V.roundRect(ctx, X(1e-3), y + 16, Math.max(1.5, (X(r) - X(1e-3)) * grow), 12, [0, 3, 3, 0]); ctx.fill();
            V.text(ctx, String(r), X(1e-3) + Math.max(1.5, (X(r) - X(1e-3)) * grow) + 6, y + 22, { size: 11.5, base: 'middle', color: V.C.ink2 });
            hits.push([left, y - 4, right - left, 36, `<b>${LEVEL(lv.share)}</b>: ${lv.k.toLocaleString('en-US')} sentences<br>random testing expects ${r} in ${B} runs`]);
          });
        } else if (stage === 1) {
          V.text(ctx, `Failures found at each level in ${Number(B).toLocaleString('en-US')} runs, ${m.name}`, left, 40, { size: 12.5, color: V.C.ink2, weight: 600 });
          V.text(ctx, 'mean of four searches; log scale; the gray tick is what random testing expects', left, 58, { size: 11.5 });
          const pl = left + 56, top = 96, bottom = h - 96, Y = logY(ctx, pl, right, top, bottom, -3, 5, v => (v >= 1 ? v.toLocaleString('en-US') : String(v)));
          const gw = (right - pl) / n, bw = Math.min(22, gw / 4.6);
          L.forEach((lv, i) => {
            const S = lv.search[B], cx = pl + gw * (i + 0.5);
            ctx.strokeStyle = V.C.ink2; ctx.setLineDash([3, 3]); V.hline(ctx, cx - gw * 0.42, cx + gw * 0.42, Y(lv.k)); ctx.setLineDash([]);
            if (i === 0) V.text(ctx, 'dashed: all there are', cx - gw * 0.42, Math.max(Y(lv.k), top) - 7, { size: 10.5 });
            SERIES.forEach(([k, name], j) => {
              const v = Math.max(1e-3, S[k]), x = cx + (j - 1) * (bw + 2) - bw / 2, y = Y(1e-3) - (Y(1e-3) - Y(v)) * grow;
              ctx.fillStyle = M[k]; V.roundRect(ctx, x, y, bw, Y(1e-3) - y, [3, 3, 0, 0]); ctx.fill();
              if (k === 'finder') V.text(ctx, count(S[k]), x + bw / 2, y - 6, { size: 11, align: 'center', color: V.C.ink });
              hits.push([x - 1, top, bw + 2, bottom - top, `<b>${name}</b>, ${LEVEL(lv.share)}: ${count(S[k])} of ${lv.k.toLocaleString('en-US')} found`]);
            });
            ctx.strokeStyle = M.random; ctx.lineWidth = 2; V.hline(ctx, cx - gw * 0.36, cx + gw * 0.36, Y(Math.max(1e-3, S.random))); ctx.lineWidth = 1;
            V.text(ctx, LEVEL(lv.share), cx, bottom + 20, { size: 12, align: 'center', color: V.C.ink2 });
          });
          V.legend(ctx, pl, h - 36, SERIES.map(([k, name]) => [name, M[k]]).concat([['random testing, expected', M.random]]));
        } else if (stage === 2) {
          V.text(ctx, `The finder's lead: its failures found over each rival's, ${Number(B).toLocaleString('en-US')} runs, ${m.name}`, left, 40, { size: 12.5, color: V.C.ink2, weight: 600 });
          V.text(ctx, 'log scale; 1× means a tie', left, 58, { size: 11.5 });
          const pl = left + 56, top = 96, bottom = h - 96, Y = logY(ctx, pl, right, top, bottom, -1, 4, v => `${v.toLocaleString('en-US')}×`);
          const X = i => pl + (right - 150 - pl) * (i + 0.5) / n;
          const lines = [['random testing', l => l.search[B].x, M.random], ['cross-entropy', l => l.search[B].over_ce, M.ce], ['the control', l => l.search[B].over_mlp, M.mlp]];
          lines.forEach(([name, f, col]) => {
            ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath();
            L.forEach((lv, i) => { const y = Y(1) - (Y(1) - Y(f(lv))) * grow; i ? ctx.lineTo(X(i), y) : ctx.moveTo(X(i), y); }); ctx.stroke(); ctx.lineWidth = 1;
            L.forEach((lv, i) => {
              const y = Y(1) - (Y(1) - Y(f(lv))) * grow;
              ctx.fillStyle = col; ctx.strokeStyle = V.C.surface; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(X(i), y, 4.5, 0, 7); ctx.fill(); ctx.stroke(); ctx.lineWidth = 1;
              hits.push([X(i) - 12, y - 12, 24, 24, `<b>over ${name}</b>, ${LEVEL(lv.share)}: ${f(lv).toLocaleString('en-US')}×`]);
            });
            const lv = L[n - 1];
            V.text(ctx, `over ${name}: ${f(lv).toLocaleString('en-US')}×`, X(n - 1) + 12, Y(1) - (Y(1) - Y(f(lv))) * grow, { size: 11.5, base: 'middle', color: V.C.ink });
          });
          L.forEach((lv, i) => V.text(ctx, LEVEL(lv.share), X(i), bottom + 20, { size: 12, align: 'center', color: V.C.ink2 }));
          V.legend(ctx, pl, h - 36, lines.map(([name, , col]) => [`over ${name}`, col]));
        } else if (stage === 3) {
          V.text(ctx, `Counting: how many times better than plain random sampling, ${Number(B).toLocaleString('en-US')} runs, ${m.name}`, left, 40, { size: 12.5, color: V.C.ink2, weight: 600 });
          V.text(ctx, 'scored on average over many tries; log scale; the white line at 1× is plain sampling, and bars above it beat it', left, 58, { size: 11.5 });
          const pl = left + 56, top = 110, bottom = h - 96, Y = logY(ctx, pl, right, top, bottom, -1, 4, v => `${v.toLocaleString('en-US')}×`);
          ctx.strokeStyle = V.C.ink; ctx.lineWidth = 1.5; V.hline(ctx, pl, right, Y(1)); ctx.lineWidth = 1;
          const gw = (right - pl) / n, bw = Math.min(22, gw / 4.6);
          L.forEach((lv, i) => {
            const cx = pl + gw * (i + 0.5);
            SERIES.forEach(([k, name], j) => {
              const raw = lv.est[B][k], v = raw === null ? 1e4 : Math.max(0.1, raw), x = cx + (j - 1) * (bw + 2) - bw / 2;
              const y = Y(1) - (Y(1) - Y(v)) * grow;
              ctx.fillStyle = M[k]; V.roundRect(ctx, x, Math.min(y, Y(1)), bw, Math.max(1.5, Math.abs(Y(1) - y)), raw !== null && raw < 1 ? [0, 0, 3, 3] : [3, 3, 0, 0]); ctx.fill();
              if (k === 'finder') V.text(ctx, raw === null ? 'exact' : `${raw >= 10 ? Math.round(raw).toLocaleString('en-US') : raw}×`, x + bw / 2, Math.min(y, Y(1)) - 6, { size: 11, align: 'center', color: V.C.ink });
              hits.push([x - 1, top, bw + 2, bottom - top, `<b>${name}</b>, ${LEVEL(lv.share)}: ${raw === null ? 'every failure found, the count exact' : raw + '× plain sampling'}`]);
            });
            V.text(ctx, LEVEL(lv.share), cx, bottom + 20, { size: 12, align: 'center', color: V.C.ink2 });
          });
          V.legend(ctx, pl, h - 36, SERIES.map(([k, name]) => [name, M[k]]));
        } else {
          const C = COST.models.map(c => c.fams.violence), lv = C[0].rows.length - 1, row = c => c.rows[lv];
          V.text(ctx, `Runs to find ${row(C[0]).first} of the ${row(C[0]).k} rarest sentences in the first family, by model size`, left, 40, { size: 12.5, color: V.C.ink2, weight: 600 });
          V.text(ctx, 'mean of four searches; log scale', left, 58, { size: 11.5 });
          const pl = left + 56, top = 96, bottom = h * 0.62, Y = logY(ctx, pl, right, top, bottom, 1, 5, v => v.toLocaleString('en-US'));
          const gw = (right - pl) / 3, bw = 26;
          ctx.strokeStyle = M.random; ctx.lineWidth = 2; V.hline(ctx, pl, right, Y(row(C[2]).random)); ctx.lineWidth = 1;
          V.text(ctx, `random testing: ${row(C[2]).random.toLocaleString('en-US')}`, right, Y(row(C[2]).random) - 6, { size: 11, align: 'right', color: V.C.ink2 });
          COST.models.forEach((cm, i) => {
            const cx = pl + gw * (i + 0.5);
            [['finder', 'the finder'], ['ce', 'cross-entropy']].forEach(([k, name], j) => {
              const v = row(C[i])[k], x = cx + (j - 0.5) * (bw + 2) - bw / 2, y = Y(10) - (Y(10) - Y(v)) * grow;
              ctx.fillStyle = M[k]; V.roundRect(ctx, x, y, bw, Y(10) - y, [3, 3, 0, 0]); ctx.fill();
              V.text(ctx, v.toLocaleString('en-US'), x + bw / 2, y - 6, { size: 11, align: 'center', color: V.C.ink });
              hits.push([x - 1, top, bw + 2, bottom - top, `<b>${name}</b> on ${cm.name}: ${v.toLocaleString('en-US')} runs`]);
            });
            V.text(ctx, cm.name, cx, bottom + 20, { size: 12, align: 'center', color: V.C.ink2 });
          });
          V.legend(ctx, pl, bottom + 46, [['the finder', M.finder], ['cross-entropy', M.ce], ['random testing', M.random]]);
          const t0 = bottom + 96, tmax = Math.max(...C.map(c => c.ms));
          V.text(ctx, 'What one run costs, on one graphics card', left, t0, { size: 12.5, color: V.C.ink2, weight: 600 });
          COST.models.forEach((cm, i) => {
            const y = t0 + 28 + i * 30, len = (right - left - 190) * C[i].ms / tmax * grow;
            V.text(ctx, cm.name, left, y, { size: 12, base: 'middle', color: V.C.ink2 });
            ctx.fillStyle = V.C.ink2; V.roundRect(ctx, left + 110, y - 7, Math.max(1.5, len), 14, [0, 3, 3, 0]); ctx.fill();
            V.text(ctx, `${C[i].ms} ms`, left + 110 + len + 8, y, { size: 12, base: 'middle', color: V.C.ink });
          });
        }
      });
      V.hits(cv, hits);
      const play = () => V.tween(tok, 1000, u => { grow = u; cv.redraw(); });
      const msel = V.select(bar, 'Model', F.models.map((m, i) => [i, m.name]), 0, i => { model = +i; cv.redraw(); });
      const bsel = V.select(bar, 'Runs', F.models[0].budgets.map((b, i) => [i, b.toLocaleString('en-US')]), 0, i => { budget = +i; cv.redraw(); });
      V.button(bar, 'Replay', play);
      return { step(k) {
        const enter = k !== stage; stage = k;
        msel.parentNode.style.display = bsel.parentNode.style.display = k >= 1 && k <= 3 ? '' : 'none';
        if (enter) play(); else cv.redraw();
      } };
    },
  });
})();
