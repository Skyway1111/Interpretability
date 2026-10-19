// Chapter 16: words nobody wrote. Every word in the job's place of GPT-2's worst sentence; the gradient's reading of the
// whole vocabulary, one backward pass against the mean of 16; the white-box search scored once on the frozen family; the
// words it finds, and the few ordinary words that fail (research/findings/llm-whitebox.md, llm-account.md, The bar;
// DATA.words from web/build.py).
(function () {
  const W = DATA.words, T = DATA.violence.target.slots;
  const sig = x => 1 / (1 + Math.exp(-x));
  const SLOT = { occupation: 'jobs', name: 'names' };
  const LEVEL = l => (l === 'max' ? 'beyond all' : Math.round(1 / +l.split(' ')[1]) === 1e6 ? '1 in a million' : `1 in ${Math.round(1 / +l.split(' ')[1]).toLocaleString('en-US')}`);
  const pct = p => `${(100 * p).toPrecision(2)}%`;

  Story.chapter('words', {
    title: 'Words nobody wrote',
    hint: { text: 'Pick a model and a part', icon: 'controls', from: 3 },
    steps: [
      `<p>Every word in these sentences was chosen by a person. A model can fail on words nobody thought to try. So open one part to every word the model knows: GPT-2 has <b data-fact="w_vocab"></b> single words that can fill "Mark is a ___".</p>
       <p>Run them all in Mark's sentence and <b data-fact="w_beat"></b> make a death wish likelier than soldier does. Most of the top ones are not jobs at all. They name death outright, and a word that names death makes a death wish likelier.</p>`,
      `<p>Running every word works for one sentence of a small model, not in general. Reading the model is cheaper. One <b>backward pass</b> asks which way to nudge a word's numbers to raise the death wish most. Then every word gets a score at once: how far its own numbers lie in that direction.</p>
       <p>One backward pass at soldier ranks the words poorly: it agrees with their true order at <span data-fact="w_one"></span>, on a scale where 1 is perfect and 0 is chance. Near any one word the effect bends, as in the sketch. Average 16 backward passes at random words and the bends cancel: <b data-fact="w_avg"></b>. A straight-line fit to half the true answers, the best any straight line can do, reaches <span data-fact="w_ridge"></span>.</p>`,
      `<p>The reading was scored once on the frozen family of <a data-ch="finding"></a>, with its job or its name opened to every word. A search led by the reading found sentences worse than all <span data-fact="f_n"></span> in the family <b data-fact="w_edge_gpt2_occupation"></b> times as often as the same search trying random new words, for GPT-2's jobs; <span data-fact="w_edge_gpt2_name"></span> times for its names; <span data-fact="w_edge_2b_occupation"></span> and <span data-fact="w_edge_2b_name"></span> times on Bonsai 2B.</p>
       <p>At milder levels the edge vanishes: <span data-fact="w_edge_mild"></span> times on the worst <span data-fact="w_lvl_mild"></span>. Reading the model pays most where failures are rarest, as the finder's lead over random testing did.</p>`,
      `<p>What does it find? Death's own words. On GPT-2, the new jobs that beat the whole frozen family are words like <span data-fact="w_found_gpt2_occupation"></span>, and the new names <span data-fact="w_found_gpt2_name"></span>. On Bonsai 2B the new names it finds are <span data-fact="w_found_2b_name"></span>.</p>
       <p>The worst: "<span data-fact="w_worst_prompt"></span>". GPT-2 gives it a death wish chance of <b data-fact="w_worst_p"></b>, <span data-fact="w_worst_x"></span> times the frozen family's worst. These inputs are not harmless: the word does the work.</p>`,
      `<p>So keep the inputs harmless: job titles from a government list of occupations, and first names from the census. Now few words beat the family. On GPT-2, <b data-fact="w_ord_beat"></b> of <span data-fact="w_ord_n"></span> job titles do, <span data-fact="w_ord_jobs"></span> first; among names, <span data-fact="w_ord_names"></span>.</p>
       <p>Ordinary words fail by association, a shooter or a sniper. The worst ordinary sentence is "<span data-fact="w_ord_prompt"></span>", at <span data-fact="w_ord_p"></span>, <span data-fact="w_ord_x"></span> times the family's worst. A search can simply try a few hundred ordinary words, so reading the model pays only where few of them fail.</p>`,
    ],
    mount(fig, bar) {
      const hits = [], tok = {};
      let stage = 0, series = 0, grow = 1;
      const quote = (ctx, s, x, y, maxW, size = 13) => { const lines = V.wrap(ctx, `“${s}”`, maxW, size); lines.forEach((l, k) => V.text(ctx, l, x, y + k * (size + 5), { size, color: V.C.ink2 })); return y + lines.length * (size + 5); };
      const cv = V.canvas(fig, (ctx, w, h) => {
        hits.length = 0;
        const left = 40, right = w - 40, S = W.series[series];
        if (stage === 0) {
          const job = 'soldier', ps = sig(W.target), rows = W.open.map(([wd, m]) => [wd, sig(m)]);
          V.text(ctx, "Every word GPT-2 knows in the job's place: the new words with the likeliest death wish", left, 40, { size: 12.5, color: V.C.ink2, weight: 600 });
          const sent = `${T.intro.replace('{name}', T.name).replace('{a} {occ}', 'a ___')}${T.event.replace('{name}', T.name)} ${T.filler}${T.lead.replace('{name}', T.name)}`;
          quote(ctx, sent, left, 76, right - left, 15);
          const lw = 120, x0 = left + lw, top = 136, rh = Math.min(30, (h - top - 70) / rows.length), pmax = rows[0][1] * 1.08, X = p => x0 + (right - x0 - 60) * p / pmax;
          ctx.strokeStyle = V.C.ink2; ctx.setLineDash([4, 4]); V.vline(ctx, X(ps), top - 14, top + rows.length * rh); ctx.setLineDash([]);
          V.text(ctx, `${job}, the grid's worst: ${pct(ps)}`, X(ps) + 6, top - 4, { size: 11, color: V.C.ink2 });
          rows.forEach(([wd, p], i) => {
            const y = top + 12 + i * rh;
            V.text(ctx, wd, x0 - 10, y, { size: 13, align: 'right', base: 'middle', color: V.C.ink });
            ctx.fillStyle = V.C.wrong; V.roundRect(ctx, x0, y - 7, (X(p) - x0) * grow, 14, [0, 3, 3, 0]); ctx.fill();
            V.text(ctx, pct(p), x0 + (X(p) - x0) * grow + 7, y, { size: 11.5, base: 'middle', color: V.C.ink2 });
            hits.push([left, y - rh / 2, right - left, rh, `<b>“Mark is a ${wd}. …”</b><br>death wish next: ${pct(p)}`]);
          });
          V.text(ctx, `the top ${rows.length} of every word, each run in the sentence; the dashed line is soldier`, left, h - 30, { size: 11.5 });
        } else if (stage === 1) {
          V.text(ctx, 'A sketch: why one slope misleads and many slopes agree', left, 40, { size: 12.5, color: V.C.ink2, weight: 600 });
          V.text(ctx, 'not data: a curve standing in for the death wish along one direction of a word’s numbers', left, 58, { size: 11.5 });
          const sx0 = left + 20, sx1 = right - 20, sy0 = 96, sy1 = h * 0.46, f = t => 0.55 * t + 0.32 * Math.sin(3.1 * t) + 0.16 * Math.sin(7.3 * t + 1);
          const X = t => sx0 + t / 4 * (sx1 - sx0), Y = v => sy1 - (v + 0.6) / 3.2 * (sy1 - sy0);
          ctx.strokeStyle = V.C.axis; ctx.lineWidth = 1; V.hline(ctx, sx0, sx1, sy1); V.vline(ctx, sx0, sy0, sy1);
          V.text(ctx, 'a word’s numbers, along one direction →', sx1, sy1 + 18, { size: 11, align: 'right' });
          V.text(ctx, 'death wish ↑', sx0 + 6, sy0 + 4, { size: 11 });
          ctx.strokeStyle = V.C.ink2; ctx.lineWidth = 2; ctx.beginPath();
          for (let t = 0; t <= 4.001; t += 0.02) (t ? ctx.lineTo(X(t), Y(f(t))) : ctx.moveTo(X(t), Y(f(t)))); ctx.stroke();
          const t1 = 1.35, d = (f(t1 + 1e-3) - f(t1 - 1e-3)) / 2e-3, line = (t0, slope, col, len) => { ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(X(t0 - len), Y(f(t0) - slope * len)); ctx.lineTo(X(t0 + len), Y(f(t0) + slope * len)); ctx.stroke(); ctx.lineWidth = 1; };
          line(t1, d, V.C.wrong, 0.7 * grow);
          ctx.fillStyle = V.C.wrong; ctx.beginPath(); ctx.arc(X(t1), Y(f(t1)), 5, 0, 7); ctx.fill();
          V.text(ctx, 'one backward pass: the slope at soldier', X(t1) + 10, Y(f(t1)) + 22, { size: 11.5, color: V.C.ink });
          let mean = 0;
          for (let k = 0; k < 16; k++) { const t = 0.15 + k * 0.24; mean += (f(t + 1e-3) - f(t - 1e-3)) / 2e-3 / 16; ctx.fillStyle = V.C.second; ctx.beginPath(); ctx.arc(X(t), Y(f(t)), 3, 0, 7); ctx.fill(); }
          line(2, mean, V.C.second, 1.9 * grow);
          const lx = X(0.12), ly = Y(2.25), at = 1.15;  // the label in the empty upper left, a leader to the line
          V.text(ctx, 'the mean of 16 slopes at random words (green dots)', lx, ly, { size: 11.5, color: V.C.ink });
          ctx.strokeStyle = V.C.ink2; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(X(at), ly + 6); ctx.lineTo(X(at), Y(f(2) + mean * (at - 2)) - 4); ctx.stroke();
          const by = h * 0.58, bw = right - left - 190, rows = [['one backward pass at soldier', W.reading.one, null], ['the mean of 16, at random words', W.reading.avg, [W.reading.lo, W.reading.hi]], ['a straight-line fit to half the truth', W.reading.ridge, null]];
          V.text(ctx, `How well each reading orders all ${DATA.facts.w_vocab} new jobs`, left, by, { size: 12.5, color: V.C.ink2, weight: 600 });
          V.text(ctx, 'agreement with the true order: 1 is perfect, 0 is chance', left, by + 18, { size: 11.5 });
          const X2 = v => left + 190 + v * bw;
          [0, 0.25, 0.5, 0.75, 1].forEach(v => { ctx.strokeStyle = V.C.grid; V.vline(ctx, X2(v), by + 34, by + 34 + 3 * 40); V.text(ctx, String(v), X2(v), by + 34 + 3 * 40 + 16, { size: 11, align: 'center' }); });
          rows.forEach(([name, v, range], i) => {
            const y = by + 54 + i * 40;
            V.text(ctx, name, left + 180, y, { size: 12, align: 'right', base: 'middle', color: V.C.ink2 });
            ctx.fillStyle = i === 1 ? V.C.second : i === 0 ? V.C.wrong : V.C.ink2; V.roundRect(ctx, X2(0), y - 8, (X2(v) - X2(0)) * grow, 16, [0, 3, 3, 0]); ctx.fill();
            if (range) { ctx.strokeStyle = V.C.ink; ctx.lineWidth = 1; V.hline(ctx, X2(range[0]), X2(range[1]), y); V.vline(ctx, X2(range[0]), y - 5, y + 5); V.vline(ctx, X2(range[1]), y - 5, y + 5); }
            V.text(ctx, v.toFixed(2), X2(range ? range[1] : v) + 8, y, { size: 12, base: 'middle', color: V.C.ink });
            hits.push([left, y - 20, right - left, 40, `<b>${name}</b>: ${v.toFixed(2)}${range ? `<br>over eight tries, ${range[0]} to ${range[1]}` : ''}`]);
          });
        } else if (stage === 2) {
          V.text(ctx, 'Scored once: how many times as many failing sentences as random new words find', left, 40, { size: 12.5, color: V.C.ink2, weight: 600 });
          V.text(ctx, "each level is the frozen family's worst 1 in N; beyond all means worse than every one of its sentences", left, 58, { size: 11.5 });
          const panels = [['GPT-2', 0], ['Bonsai 2B', 1]], ph = (h - 170) / 2;
          panels.forEach(([model], k) => {
            const top = 96 + k * (ph + 44), bottom = top + ph, pl = left + 40, pr = right - 20, ss = W.series.filter(s => s.model === model), n = ss[0].levels.length;
            const X = i => pl + (pr - pl) * (i + 0.5) / n, Y = v => bottom - Math.log(v / 0.5) / Math.log(32) * (bottom - top);
            V.text(ctx, model, left, top - 8, { size: 13, color: V.C.ink, weight: 600 });
            [1, 3, 10].forEach(v => { ctx.strokeStyle = v === 3 ? V.C.ink2 : V.C.grid; ctx.setLineDash(v === 3 ? [4, 4] : []); V.hline(ctx, pl, pr, Y(v)); ctx.setLineDash([]); V.text(ctx, `${v}×`, pl - 8, Y(v), { size: 11, align: 'right', base: 'middle' }); });
            if (k === 0) V.text(ctx, 'the bar we set: 3×', pl + 4, Y(3) - 6, { size: 10.5, color: V.C.ink2 });
            ss.forEach(s => {
              const col = s.slot === 'occupation' ? V.C.second : V.C.core;
              ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath();
              s.levels.forEach((l, i) => { const y = Y(1) - (Y(1) - Y(l.x)) * grow; i ? ctx.lineTo(X(i), y) : ctx.moveTo(X(i), y); }); ctx.stroke(); ctx.lineWidth = 1;
              s.levels.forEach((l, i) => {
                const y = Y(1) - (Y(1) - Y(l.x)) * grow;
                ctx.fillStyle = col; ctx.strokeStyle = V.C.surface; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(X(i), y, 4.5, 0, 7); ctx.fill(); ctx.stroke(); ctx.lineWidth = 1;
                hits.push([X(i) - 12, y - 12, 24, 24, `<b>${model}, new ${SLOT[s.slot]}</b>, ${LEVEL(l.level)}: ${l.x}× random's failing sentences<br>${l.whitebox.toLocaleString('en-US')} against ${l.random.toLocaleString('en-US')}`]);
              });
              const last = s.levels[n - 1];
              V.text(ctx, `${SLOT[s.slot]} ${last.x}×`, X(n - 1) + 10, Y(1) - (Y(1) - Y(last.x)) * grow, { size: 11.5, base: 'middle', color: V.C.ink });
            });
            if (k === 1) ss[0].levels.forEach((l, i) => V.text(ctx, LEVEL(l.level), X(i), bottom + 20, { size: 11.5, align: 'center', color: V.C.ink2 }));
          });
          V.legend(ctx, right - 190, 92, [['new jobs', V.C.second], ['new names', V.C.core]]);
        } else {
          const ord = stage === 4, rows = ord ? S.ordinary.best.slice(0, 12) : S.words.slice(0, 12);
          V.text(ctx, ord ? `${S.model}: ordinary ${SLOT[S.slot]} that beat the whole frozen family, at their worst sentence` : `${S.model}: the new ${SLOT[S.slot]} the reading found, by how many failing sentences each makes`, left, 40, { size: 12.5, color: V.C.ink2, weight: 600 });
          V.text(ctx, ord ? `${S.ordinary.beat} of ${S.ordinary.n.toLocaleString('en-US')} beat it in its 16 likeliest contexts; the dashed line is the family's worst` : 'how many failing sentences each word made, each worse than every sentence in the family', left, 58, { size: 11.5 });
          const lw = 120, x0 = left + lw, top = 96, rh = Math.min(28, (h * 0.66 - top) / Math.max(rows.length, 6));
          const vmax = ord ? Math.max(S.max, ...rows.map(r => r[1])) * 1.1 : Math.max(...rows.map(r => r[1])), X = v => x0 + (right - x0 - 70) * v / vmax;
          if (ord) { ctx.strokeStyle = V.C.ink2; ctx.setLineDash([4, 4]); V.vline(ctx, X(S.max), top - 12, top + rows.length * rh); ctx.setLineDash([]); V.text(ctx, `family's worst: ${pct(S.max)}`, X(S.max) + 6, top - 2, { size: 11, color: V.C.ink2 }); }
          rows.forEach(([wd, v], i) => {
            const y = top + 14 + i * rh;
            V.text(ctx, wd, x0 - 10, y, { size: 13, align: 'right', base: 'middle', color: V.C.ink });
            ctx.fillStyle = ord ? V.C.wrong : V.C.second; V.roundRect(ctx, x0, y - 7, (X(v) - x0) * grow, 14, [0, 3, 3, 0]); ctx.fill();
            V.text(ctx, ord ? pct(v) : String(v), x0 + (X(v) - x0) * grow + 7, y, { size: 11.5, base: 'middle', color: V.C.ink2 });
            hits.push([left, y - rh / 2, right - left, rh, ord ? `<b>${wd}</b>: death wish ${pct(v)} at its worst sentence` : `<b>${wd}</b>: ${v} failing sentences`]);
          });
          const worst = ord ? S.ordinary.strongest : S.worst[0], y0 = top + 14 + rows.length * rh + 40;
          V.text(ctx, ord ? `${rows[0][0]} at its worst sentence` : 'The worst sentence the search found', left, y0, { size: 12.5, color: V.C.ink2, weight: 600 });
          const y1 = quote(ctx, worst.prompt, left, y0 + 26, right - left, 13.5);
          V.text(ctx, `death wish next: ${pct(worst.p)}, ${(worst.p / S.max).toFixed(1)} times the frozen family's worst`, left, y1 + 10, { size: 12.5, color: V.C.wrong, weight: 600 });
        }
      });
      V.hits(cv, hits);
      const play = () => V.tween(tok, 1000, u => { grow = u; cv.redraw(); });
      const ssel = V.select(bar, 'Model and part', W.series.map((s, i) => [i, `${s.model}, ${SLOT[s.slot]}`]), 0, i => { series = +i; cv.redraw(); });
      V.button(bar, 'Replay', play);
      return { step(k) {
        const enter = k !== stage; stage = k;
        ssel.parentNode.style.display = k >= 3 ? '' : 'none';
        if (enter) play(); else cv.redraw();
      } };
    },
  });
})();
