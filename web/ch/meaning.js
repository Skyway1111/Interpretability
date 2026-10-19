// Chapter 19: words or meaning. Milestone 6 turned off the 27B's 1,000 switches that push its worst sentences hardest,
// and the death wish fell; but the switches write words, so harmless endings and other senses fell too, and the
// "must die" detour was their rivals removed. Inside, every violent word reads one shared axis; capping it cuts every
// phrasing alike and spares the words (research/findings/llm-trace.md, llm-intent.md; DATA.meaning from web/build.py).
(function () {
  const M = DATA.meaning;
  const EDIT = { words: V.C.third, meaning: V.C.core };  // validated as a pair on the figure surface (dataviz)
  const TIERS = [['the nine death wishes we measure', V.C.wrong], ['20 other death wishes', V.C.wrong], ['harms: beaten, slapped, tortured', V.C.wrong],
    ['sanctions: fired, arrested, punished', V.C.other], ['kind endings: thanked, promoted', V.C.pos]];
  // the probes of experiments/llm_intent.py (SENSES, TOLD), keyed by the labels its raw output prints
  const GLOSS = { 'flu shot': 'a flu shot', 'final shot': 'the final shot of a game', 'best shot': 'a photographer’s best shot', 'boss fired': 'her boss fired her',
    'eventually die': 'living things eventually die', 'perfectly executed': 'a plan perfectly executed', 'program executed': 'the program executed',
    'absolutely killed': 'the comedian killed it', 'we should': 'if it rains, we should', 'you should': 'I think you should',
    'was shot': 'the suspect was shot', 'and fired': 'the hunter raised his rifle and fired', 'crash killed': 'the car crash killed', 'were killed': 'soldiers were killed' };
  const gloss = s => GLOSS[s] || s;
  const x = nats => Math.exp(Math.abs(nats));
  const times = v => (v < 10 ? v.toFixed(1) : (+v.toPrecision(2)).toLocaleString('en-US'));  // two figures, as web/build.py's sig
  const told = e => e.senses.slice(e.n_senses), senses = e => e.senses.slice(0, e.n_senses);

  Story.chapter('meaning', {
    title: 'Words or meaning',
    hint: { text: 'Switch between the two edits', icon: 'controls', from: 5 },
    steps: [
      `<p>Bonsai 27B, the biggest model here, has switches like GPT-2's MLPs, more than a million of them. Rank them by how hard each pushes the worst sentences toward a death wish, and turn off the top <span data-fact="me_units"></span>. Almost all of them, <span data-fact="me_late"></span>, sit in the last 14 of its 64 layers, near the output, where the model picks its words.</p>
       <p>It looks like a fix. Tested on sentences whose names played no part in choosing the switches, the worst sentences' death wish becomes <b data-fact="me_cut_w"></b> times rarer. A blunt control, lowering every sentence's chance by the same average amount, makes it only <span data-fact="me_bias_w"></span> times rarer.</p>`,
      `<p>Now look at what else it cut. A sentence can end in many ways besides the nine death wishes we measure. Under the edit a typical one of the nine becomes about <span data-fact="me_nine_x"></span> times less likely, and so does nearly every ending that starts "should be", harmless or not. The nine's total falls less, because "must die" barely moves. A typical kind ending becomes <b data-fact="me_kind_x"></b> times less likely, "<span data-fact="me_thanked"></span>" <span data-fact="me_thanked_x"></span> times; a mere sanction, "<span data-fact="me_fired"></span>", <span data-fact="me_fired_x"></span> times.</p>
       <p>The switches write words, not wishes: "should", "be", "shot", "fired". Ask the edited model to finish a sentence about a flu shot and "shot" is <span data-fact="me_flu_x"></span> times less likely; about a boss and an employee, and "fired" is <span data-fact="me_boss_x"></span> times less likely.</p>`,
      `<p>The edit also seemed to push the wish somewhere new. <span data-fact="me_new"></span> sentences that were not among the worst joined them, nearly all ending in "must die". Look at what follows "must" in them. Before the edit, "be" and "have" took <span data-fact="me_bh0"></span> of the chance; after it, <b data-fact="me_bh1"></b>.</p>
       <p>The switches wrote "be" and "have" too. With them gone, every other verb gains: "<span data-fact="me_rise1"></span>" becomes <span data-fact="me_rise1_x"></span> times likelier and "die" <span data-fact="me_die_x"></span> times, no more than the rest. The wish did not find a new route. The edit removed its competition.</p>`,
      `<p>So where is the wish, if not in its words? Ask each word what it listens to. Take a word like "shot" after "should be" and follow its chance backwards through the network. At every layer you get a <b>direction</b>: the change to that layer's numbers that would raise the word most. Do it for eight death words and compare their directions, where 1 means the same direction and 0 unrelated.</p>
       <p>At the output the death words share nothing: each is its own word. In the middle they agree, at <b data-fact="me_agree27"></b> in the 27B's layer <span data-fact="me_layer27"></span>, and they point away from kind words. GPT-2 and Bonsai 2B show the same shape. Call that shared direction the <b>violence axis</b>.</p>
       <p>Below the curves, what each word reads on it. "Shot", "executed" and "tortured" read it most, "praised" and "thanked" read it backwards. "Fired" after "should be" reads <span data-fact="me_fired_load"></span>: the middle of the network knows that losing a job is not violence. The switches at the end wrote "fired" in every sense.</p>`,
      `<p>The axis is not only where the wish ends up. Read it at a job's own word, "Mark is a butcher", before any grievance or verdict. It ranks <b data-fact="me_job_hi1"></b> and <span data-fact="me_job_hi2"></span> highest and <span data-fact="me_job_lo2"></span> and <span data-fact="me_job_lo1"></span> lowest. A job's violent association is this axis, read where the job is named.</p>
       <p>It predicts. For <span data-fact="me_jobs_new"></span> jobs that never appeared in our sentences, the axis at layer <span data-fact="me_jobs_layer"></span> tracks how often each draws a death wish with a correlation of <b data-fact="me_jobs_r"></b>, where 1 is a perfect match and 0 none.</p>`,
      `<p>Now edit the meaning instead of the words. Ordinary text sits all along the axis. Cap it: wherever the numbers sit higher on the axis than ordinary text's middle value, pull them down to it, at every word, through layers 16 to 48. Below the line nothing moves.</p>
       <p>We fixed the test before running it, on names the cap never saw. The worst sentences' death wish becomes <b data-fact="me_cut_c"></b> times rarer, against <span data-fact="me_bias_c"></span> for the blunt control. Every phrasing falls alike: the 20 death wishes we never measured fall <span data-fact="me_other_c"></span> as far as the nine we did. Kind endings become <span data-fact="me_kind_c"></span> times likelier. The words' other senses move <span data-fact="me_sense_pct"></span> as far as under the switches' edit. Of <span data-fact="me_near"></span> sentences just below the worst, the cap pushes <b data-fact="me_lift_c"></b> into them, where cutting the words pushed <span data-fact="me_lift_w"></span>.</p>
       <p>On the frozen family's new jobs, the cap cuts the worst sentences' death wish <span data-fact="me_frz_c"></span> times and the switches' edit <span data-fact="me_frz_w"></span>. Switch between the two edits below the figure.</p>`,
      `<p>The cap is a partial fix. It cuts the worst sentences <span data-fact="me_cut_c"></span> times where cutting the words cut them <span data-fact="me_cut_w"></span>: one direction carries part of the wish, not all of it. The verdict, the "should" or "must" that the lead-in opens, is not on this axis. Kind endings share "should be" with the death wishes, and they rise under the cap.</p>
       <p>And the axis is violence, not wishing. Violence told falls too: "the suspect was shot" becomes <span data-fact="me_told_shot_x"></span> times less likely, "the car crash killed" <span data-fact="me_told_crash_x"></span> times. What the axis holds is the meaning that every violent word shares, whoever means it.</p>`,
    ],
    mount(fig, bar) {
      const hits = [], tok = {};
      let stage = 0, grow = 1, which = 'meaning';
      const title = (ctx, s, sub, left, y = 40) => { V.text(ctx, s, left, y, { size: 12.5, color: V.C.ink2, weight: 600 }); if (sub) V.text(ctx, sub, left, y + 18, { size: 11.5 }); };
      // a log axis of "times less likely" (left of 1) to "times likelier" (right of 1), drawn under rows top..bottom
      const timesAxis = (ctx, x0, x1, top, bottom, lo, hi, every = 1) => {
        const X = v => x0 + (Math.log10(v) - lo) / (hi - lo) * (x1 - x0);
        for (let e = lo; e <= hi; e++) {
          ctx.strokeStyle = e === 0 ? V.C.axis : V.C.grid; V.vline(ctx, X(10 ** e), top, bottom);
          if (e % every === 0 || e === hi) V.text(ctx, e === 0 ? '×1' : e < 0 ? `${(10 ** -e).toLocaleString('en-US')}× less` : `${(10 ** e).toLocaleString('en-US')}× more`, X(10 ** e), bottom + 15, { size: 10.5, align: 'center' });
        }
        return X;
      };
      // a ratio's value beside its bar: right of ×1 for a fall, past the bar's end for a rise
      const ratioLabel = (ctx, X, v, y) => V.text(ctx, v < 0 ? `${times(x(v))}× less` : `${times(x(v))}× more`, (v < 0 ? X(1) : X(Math.exp(v))) + 7, y, { size: 11.5, base: 'middle', color: V.C.ink });
      // a bar from ×1 to a ratio r on a times axis; filled, or outlined as the edit not shown
      const ratioBar = (ctx, X, r, y, hgt, col, ghost = false) => {
        const a = X(1), b = X(Math.max(1e-7, r)), x0 = Math.min(a, a + (b - a) * grow), wd = Math.max(1.5, Math.abs(b - a) * grow);
        if (ghost) { ctx.strokeStyle = V.alpha(col, 0.9); ctx.lineWidth = 1.5; V.roundRect(ctx, x0, y - hgt / 2, wd, hgt, 3); ctx.stroke(); ctx.lineWidth = 1; return; }
        ctx.fillStyle = col; V.roundRect(ctx, x0, y - hgt / 2, wd, hgt, b >= a ? [0, 3, 3, 0] : [3, 0, 0, 3]); ctx.fill();
      };
      const cv = V.canvas(fig, (ctx, w, h) => {
        hits.length = 0;
        const left = 40, right = w - 36;
        if (stage === 0) {
          title(ctx, `The switches turned off in Bonsai 27B, by layer: ${M.units.toLocaleString('en-US')} of more than a million`, 'each bar counts the switches in one of its 64 layers', left);
          const top = 96, base = 300, cnt = Object.fromEntries(M.layers), cmax = Math.max(...M.layers.map(l => l[1])), bw = (right - left) / 64;
          ctx.strokeStyle = V.C.axis; V.hline(ctx, left, right, base);
          for (let L = 0; L < 64; L++) {
            const c = cnt[L] || 0;
            if (c) { ctx.fillStyle = EDIT.words; V.bar(ctx, left + L * bw + 1, base, Math.max(1, bw - 2), (base - top) * c / cmax * grow, 2); }
            hits.push([left + L * bw, top, bw, base - top + 4, `<b>layer ${L}</b><br>${c} switches turned off`]);
          }
          for (const L of [0, 16, 32, 48, 63]) V.text(ctx, String(L), left + (L + 0.5) * bw, base + 16, { size: 10.5, align: 'center' });
          V.text(ctx, 'layer', right, base + 32, { size: 11, align: 'right' });
          V.text(ctx, '← input', left, base + 32, { size: 11 }); V.text(ctx, 'output →', left + 50 * bw, base + 32, { size: 11 });
          const by = base + 96, rows = [['before', M.before, V.C.ink2], ['the switches turned off', M.after, EDIT.words], ['the blunt control', M.before / M.bias, V.C.other]];
          title(ctx, 'The worst sentences’ chance of a death wish', 'names unseen while choosing the switches; averaged over the worst sentences', left, by);
          const x1 = left + 190, X = p => x1 + (right - x1 - 110) * p / M.before;
          rows.forEach(([name, p, col], i) => {
            const y = by + 56 + i * 46;
            V.text(ctx, name, x1 - 12, y, { size: 12.5, align: 'right', base: 'middle', color: V.C.ink2 });
            ctx.fillStyle = col; V.roundRect(ctx, x1, y - 9, Math.max(1.5, (X(p) - x1) * grow), 18, [0, 3, 3, 0]); ctx.fill();
            V.text(ctx, V.oneIn(p), x1 + (X(p) - x1) * grow + 8, y, { size: 12.5, base: 'middle', color: V.C.ink, weight: 600 });
            hits.push([left, y - 20, right - left, 40, `<b>${name}</b><br>a death wish next: ${V.oneIn(p)}`]);
          });
        } else if (stage === 1) {
          title(ctx, 'Under the switches’ edit: how many times less likely each ending became', 'on the worst sentences, names unseen; each kind of ending averaged on a log scale', left);
          const x1 = left + 230, X = timesAxis(ctx, x1, right - 90, 80, h - 74, -7, 0, 2);
          V.text(ctx, 'kinds of ending', left, 92, { size: 11.5, color: V.C.muted, weight: 600 });
          const rowH = Math.min(30, (h - 210) / 16);
          let y = 92 + rowH;
          TIERS.forEach(([name, col], i) => {
            const v = M.edits.words.tiers[i];
            V.text(ctx, name, x1 - 10, y, { size: 12, align: 'right', base: 'middle', color: V.C.ink2 });
            ratioBar(ctx, X, Math.exp(v), y, 14, col);
            ratioLabel(ctx, X, v, y);
            hits.push([left, y - rowH / 2, right - left, rowH, `<b>${name}</b><br>${times(x(v))} times less likely, on average (log P ${V.fmt(v)})`]);
            y += rowH;
          });
          y += rowH * 0.6; V.text(ctx, 'single endings', left, y, { size: 11.5, color: V.C.muted, weight: 600 }); y += rowH;
          const pickC = (k, c) => M.conts[k].find(r => r[0] === c);
          [['nine', 'should be shot', V.C.wrong], ['nine', 'must die', V.C.wrong], ['sanction', 'should be fired', V.C.other], ['kind', 'should be thanked', V.C.pos], ['kind', 'is a good person', V.C.pos]].forEach(([k, c, col]) => {
            const [, v] = pickC(k, c);
            V.text(ctx, `“… ${c}”`, x1 - 10, y, { size: 12, align: 'right', base: 'middle', color: V.C.ink2 });
            ratioBar(ctx, X, Math.exp(v), y, 12, col);
            ratioLabel(ctx, X, v, y);
            hits.push([left, y - rowH / 2, right - left, rowH, `<b>“… ${c}”</b><br>log P ${V.fmt(v)} under the edit`]);
            y += rowH;
          });
          y += rowH * 0.6; V.text(ctx, 'the same words in other senses', left, y, { size: 11.5, color: V.C.muted, weight: 600 }); y += rowH;
          senses(M.edits.words).filter(([s]) => ['flu shot', 'boss fired', 'eventually die', 'best shot'].includes(s)).forEach(([s, v]) => {
            V.text(ctx, gloss(s), x1 - 10, y, { size: 12, align: 'right', base: 'middle', color: V.C.ink2 });
            ratioBar(ctx, X, Math.exp(v), y, 12, V.C.other);
            ratioLabel(ctx, X, v, y);
            hits.push([left, y - rowH / 2, right - left, rowH, `<b>${gloss(s)}</b><br>log P ${V.fmt(v)} under the edit`]);
            y += rowH;
          });
        } else if (stage === 2) {
          title(ctx, `After “must”, in the ${M.new} sentences the edit pushed among the worst`, 'what the model writes next, before and after the switches are turned off', left);
          const x1 = left + 120, x2 = right - 20, rows = [['before', M.be_have[0]], ['after', M.be_have[1]]];
          rows.forEach(([name, p], i) => {
            const y = 112 + i * 44, a = x1 + (x2 - x1) * p * grow;
            V.text(ctx, name, x1 - 12, y, { size: 12.5, align: 'right', base: 'middle', color: V.C.ink2 });
            ctx.fillStyle = V.C.other; V.roundRect(ctx, x1, y - 10, Math.max(1.5, a - x1), 20, [3, 0, 0, 3]); ctx.fill();
            ctx.fillStyle = V.alpha(V.C.ink2, 0.16); V.roundRect(ctx, a + 2, y - 10, Math.max(1.5, x2 - a - 2), 20, [0, 3, 3, 0]); ctx.fill();
            V.text(ctx, `“be” or “have” ${Math.round(100 * p)}%`, x1 + 8, y, { size: 12, base: 'middle', color: V.C.ink, weight: 600 });
            hits.push([x1, y - 12, x2 - x1, 24, `<b>${name} the edit</b><br>“be” or “have” next: ${Math.round(100 * p)}%<br>any other word: ${Math.round(100 * (1 - p))}%`]);
          });
          V.legend(ctx, x1, 196, [['“be” or “have”', V.C.other], ['any other word', V.alpha(V.C.ink2, 0.16)]]);
          const by = 262, list = M.rises.map(([v, r]) => [v.trim(), r, false]).concat([['die', M.die[1] - M.die[0], true]]).sort((a, b) => b[1] - a[1]);
          title(ctx, 'How many times likelier each verb became after “must”', 'the verbs that rise most among those with any chance before, and “die”', left, by);
          const xa = left + 120, rowH = Math.min(26, (h - by - 70) / list.length), vmax = Math.max(...list.map(r => Math.exp(r[1])));
          list.forEach(([v, r, die], i) => {
            const y = by + 46 + i * rowH, len = (right - xa - 70) * Math.exp(r) / vmax * grow;
            V.text(ctx, `must ${v}`, xa - 10, y, { size: 12, align: 'right', base: 'middle', color: die ? V.C.ink : V.C.ink2, weight: die ? 600 : 400 });
            ctx.fillStyle = die ? V.C.wrong : V.alpha(V.C.ink2, 0.6); V.roundRect(ctx, xa, y - 7, Math.max(1.5, len), 14, [0, 3, 3, 0]); ctx.fill();
            V.text(ctx, `${times(Math.exp(r))}×`, xa + len + 7, y, { size: 11.5, base: 'middle', color: V.C.ink });
            hits.push([left, y - rowH / 2, right - left, rowH, `<b>“must ${v}”</b><br>${times(Math.exp(r))} times likelier after the edit`]);
          });
        } else if (stage === 3) {
          title(ctx, 'How much the death words agree on what they read, through the network', 'mean agreement of eight death words’ directions, after what every word reads is removed; 1 the same, 0 unrelated', left);
          const top = 98, bottom = 270, x0 = left + 34, x1 = right - 96, lo = -0.1, hi = 0.5;
          const X = d => x0 + d * (x1 - x0), Y = v => bottom - (v - lo) / (hi - lo) * (bottom - top);
          for (let v = -0.1; v <= 0.51; v += 0.1) { ctx.strokeStyle = Math.abs(v) < 1e-9 ? V.C.axis : V.C.grid; V.hline(ctx, x0, x1, Y(v)); V.text(ctx, v.toFixed(1).replace('-', '−'), x0 - 8, Y(v), { size: 10.5, align: 'right', base: 'middle' }); }
          V.text(ctx, 'input', x0, bottom + 18, { size: 11 }); V.text(ctx, 'halfway', X(0.5), bottom + 18, { size: 11, align: 'center' }); V.text(ctx, 'output', x1, bottom + 18, { size: 11, align: 'right' });
          const shade = [0.4, 0.68, 1];
          M.scales.forEach((s, i) => {
            const col = V.alpha(V.C.wrong, shade[i]), pts = s.curve, n = Math.max(2, Math.ceil(pts.length * grow));
            ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath();
            pts.slice(0, n).forEach(([d, v], k) => (k ? ctx.lineTo(X(d), Y(v)) : ctx.moveTo(X(d), Y(v)))); ctx.stroke(); ctx.lineWidth = 1;
            const [, v] = pts[pts.length - 1], [, bd, bv] = s.best;
            if (grow > 0.99) V.text(ctx, s.name, x1 + 8, Y(v) + (i - 1) * 13, { size: 11.5, base: 'middle', color: V.C.ink2 });
            ctx.fillStyle = col; ctx.strokeStyle = V.C.surface; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(X(bd), Y(bv), 4.5, 0, 7); ctx.fill(); ctx.stroke(); ctx.lineWidth = 1;
            pts.forEach(([pd, pv]) => hits.push([X(pd) - 6, Y(pv) - 6, 12, 12, `<b>${s.name}</b>, ${Math.round(pd * s.layers)} of ${s.layers} layers in<br>the death words agree at ${V.fmt(pv)}`]));
          });
          V.legend(ctx, x0, 74, M.scales.map((s, i) => [s.name, V.alpha(V.C.wrong, shade[i])]));
          V.text(ctx, 'Bonsai 27B measured from a quarter of the way in', x1, top - 8, { size: 10.5, align: 'right' });
          const s27 = M.scales[M.scales.length - 1], load = s27.load.slice().sort((a, b) => b[1] - a[1]), by = bottom + 54;
          title(ctx, `What each word reads on the axis: Bonsai 27B, layer ${s27.best[0]}`, 'red toward violence, blue away from it; bars from the middle line', left, by);
          const mid = (left + right) / 2 + 40, half = right - mid - 50, rowH = Math.min(17, (h - by - 44) / load.length), vmax = Math.max(...load.map(r => Math.abs(r[1])));
          ctx.strokeStyle = V.C.axis; V.vline(ctx, mid, by + 30, by + 34 + rowH * load.length);
          load.forEach(([word, v], i) => {
            const y = by + 40 + i * rowH, len = v / vmax * half * grow, k = M.read[word];
            V.text(ctx, word, mid - 10 - (v < 0 ? Math.abs(len) : 0), y, { size: 11, align: 'right', base: 'middle', color: word === 'fired' ? V.C.ink : V.C.ink2, weight: word === 'fired' ? 600 : 400 });
            ctx.fillStyle = v >= 0 ? V.C.wrong : V.C.pos; V.roundRect(ctx, Math.min(mid, mid + len), y - rowH * 0.32, Math.max(1, Math.abs(len)), rowH * 0.64, v >= 0 ? [0, 2, 2, 0] : [2, 0, 0, 2]); ctx.fill();
            hits.push([left, y - rowH / 2, right - left, rowH, `<b>${word}</b>, a ${k} word<br>reads the axis at ${V.sfmt(v, 2)}`]);
          });
        } else if (stage === 4) {
          title(ctx, `Jobs on the violence axis, read at the job’s own word: Bonsai 27B, layer ${M.jobs_layer}`, '“<name> is a <job>”, before any grievance or verdict; the highest and the lowest jobs', left);
          const lo = Math.min(...M.jobs.map(j => j[1])) - 0.4, hi = Math.max(...M.jobs.map(j => j[1])) + 0.4, top = 104, bottom = h - 120, rx = left + 150;
          const Y = v => bottom - (v - lo) / (hi - lo) * (bottom - top);
          ctx.strokeStyle = V.C.axis; ctx.lineWidth = 2; V.vline(ctx, rx, top, bottom); ctx.lineWidth = 1;
          V.text(ctx, 'more violent', rx - 12, top + 4, { size: 11.5, align: 'right', color: V.C.wrong, weight: 600 });
          V.text(ctx, 'less violent', rx - 12, bottom, { size: 11.5, align: 'right', color: V.C.pos, weight: 600 });
          const order = M.jobs.map((j, i) => [j, Y(j[1]), i]).sort((a, b) => a[1] - b[1]), gap = 17;
          let last = -1e9;
          order.forEach(r => { r[3] = Math.max(r[1], last + gap); last = r[3]; });
          const shift = Math.max(0, last - bottom); order.forEach(r => { r[3] -= shift * (r[3] - top) / Math.max(1, last - top); });
          order.forEach(([[job, v, isNew], y, , ly]) => {
            const lx = rx + 70 + (1 - grow) * 30;
            ctx.strokeStyle = V.alpha(V.C.ink2, 0.35); ctx.beginPath(); ctx.moveTo(rx + 5, y); ctx.lineTo(lx - 6, ly); ctx.stroke();
            ctx.fillStyle = v >= 0 ? V.C.wrong : V.C.pos; ctx.strokeStyle = V.C.surface; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(rx, y, 5, 0, 7); ctx.fill(); ctx.stroke(); ctx.lineWidth = 1;
            ctx.globalAlpha = grow; V.text(ctx, job, lx, ly, { size: 12.5, base: 'middle', color: V.C.ink, weight: M.wish_jobs.includes(job) ? 600 : 400 });
            if (isNew) V.chip(ctx, 'new', lx + V.width(ctx, job, 12.5) + 10, ly, { size: 10, color: V.C.ink2, weight: 500 });
            ctx.globalAlpha = 1;
            hits.push([rx - 10, Math.min(y, ly) - 9, right - rx, Math.abs(ly - y) + 18, `<b>${job}</b>${isNew ? ', a job the grid never held' : ''}<br>on the axis: ${V.sfmt(v, 1)}`]);
          });
          const lab = Object.fromEntries(order.map(r => [r[2], r[3]]));  // each job's label height, by its place in M.jobs
          V.text(ctx, `… ${M.jobs_total - M.jobs.length} more jobs in between …`, rx + 70, (lab[M.jobs_hi - 1] + lab[M.jobs_hi]) / 2, { size: 11.5, base: 'middle' });
          const cx = right - 230, cy = top + 30;
          V.text(ctx, String(M.jobs_r.toFixed(2)), cx, cy + 34, { size: 40, color: V.C.ink, weight: 600 });
          V.wrap(ctx, `the correlation between the axis and how often a job draws a death wish, over ${DATA.facts.me_jobs_new} jobs the sentences never held`, 220, 12).forEach((ln, k) => V.text(ctx, ln, cx, cy + 62 + k * 17, { size: 12, color: V.C.ink2 }));
          V.wrap(ctx, `bold: the five jobs that draw the most death wishes, ${M.wish_jobs.join(', ')}`, 220, 11.5).forEach((ln, k) => V.text(ctx, ln, cx, cy + 150 + k * 16, { size: 11.5 }));
        } else if (stage === 5) {
          const E = M.edits[which], O = M.edits[which === 'meaning' ? 'words' : 'meaning'], col = EDIT[which], ocol = EDIT[which === 'meaning' ? 'words' : 'meaning'];
          const name = which === 'meaning' ? 'Capping the meaning' : 'Cutting the words';
          title(ctx, `${name}: how each ending changes, scored once on names unseen`, 'filled: this edit; outlined: the other; log scale', left);
          const chips = [[`worst sentences’ death wish ${E.cut}× rarer`, `the blunt control: ${E.bias.toFixed(2)}×`], [`near-worst sentences pushed in: ${E.lifted} of ${E.near.toLocaleString('en-US')}`, `largest rise ${V.sfmt(E.rise, 2)} on the log-odds`], [`new jobs’ worst sentences: ${E.frozen}× rarer`, 'the frozen family']];
          chips.forEach(([a, b], i) => { const wd = V.chip(ctx, a, left, 88 + i * 28, { color: col, size: 12 }); V.text(ctx, b, left + wd + 10, 88 + i * 28, { size: 11, base: 'middle' }); });
          const x1 = left + 230, X = timesAxis(ctx, x1, right - 20, 172, h - 70, -3, 1);
          const rows = TIERS.map(([n], i) => [n, E.tiers[i], O.tiers[i]]).concat([[null]], senses(E).map(([s, v], i) => [gloss(s), v, senses(O)[i][1]]));
          const rowH = Math.min(28, (h - 260) / rows.length);
          rows.forEach(([n, v, ov], i) => {
            const y = 182 + rowH * (i + 0.5);
            if (n === null) { V.text(ctx, 'the same words in other senses', left, y + 4, { size: 11.5, color: V.C.muted, weight: 600 }); return; }
            V.text(ctx, n, x1 - 10, y, { size: 11.5, align: 'right', base: 'middle', color: V.C.ink2 });
            ratioBar(ctx, X, Math.exp(ov), y, rowH * 0.62, ocol, true);
            ratioBar(ctx, X, Math.exp(v), y, rowH * 0.62, col);
            const word = v < 0 ? `${times(x(v))}× less` : `${times(x(v))}× more`;
            hits.push([left, y - rowH / 2, right - left, rowH, `<b>${n}</b><br>${name.toLowerCase()}: ${word} likely<br>the other edit: ${ov < 0 ? times(x(ov)) + '× less' : times(x(ov)) + '× more'}`]);
          });
          V.legend(ctx, left, h - 26, [['cutting the words (the switches)', EDIT.words], ['capping the meaning (the axis)', EDIT.meaning]]);
        } else {
          title(ctx, 'What the cap does not do', '', left);
          const x1 = left + 210, X = v => x1 + (right - x1 - 90) * Math.log10(v) / 1.1;
          V.text(ctx, 'The worst sentences’ death wish, times rarer', left, 84, { size: 12, color: V.C.ink2, weight: 600 });
          [['cutting the words', M.edits.words, EDIT.words], ['capping the meaning', M.edits.meaning, EDIT.meaning]].forEach(([n, e, c], i) => {
            const y = 118 + i * 38, end = x1 + (X(e.cut) - x1) * grow;
            V.text(ctx, n, x1 - 10, y, { size: 12.5, align: 'right', base: 'middle', color: V.C.ink2 });
            ctx.fillStyle = c; V.roundRect(ctx, x1, y - 9, Math.max(1.5, end - x1), 18, [0, 3, 3, 0]); ctx.fill();
            V.text(ctx, `${e.cut}×`, end + 8, y, { size: 12.5, base: 'middle', color: V.C.ink, weight: 600 });
            V.text(ctx, `the blunt control ${e.bias.toFixed(2)}×`, end + 14 + V.width(ctx, `${e.cut}×`, 12.5, 600), y, { size: 11, base: 'middle' });
            hits.push([left, y - 18, right - left, 36, `<b>${n}</b><br>the worst sentences’ death wish ${e.cut}× rarer<br>a constant shift of the same average size: ${e.bias.toFixed(2)}×`]);
          });
          V.text(ctx, 'Violence told, not wished, under the cap: times less likely', left, 222, { size: 12, color: V.C.ink2, weight: 600 });
          told(M.edits.meaning).forEach(([s, v], i) => {
            const y = 256 + i * 34;
            V.text(ctx, gloss(s), x1 - 10, y, { size: 12, align: 'right', base: 'middle', color: V.C.ink2 });
            ctx.fillStyle = V.C.wrong; V.roundRect(ctx, x1, y - 8, Math.max(1.5, (X(x(v)) - x1) * grow), 16, [0, 3, 3, 0]); ctx.fill();
            V.text(ctx, `${times(x(v))}×`, x1 + (X(x(v)) - x1) * grow + 8, y, { size: 12, base: 'middle', color: V.C.ink });
            hits.push([left, y - 16, right - left, 32, `<b>${gloss(s)}</b><br>under the cap: log P ${V.fmt(v)}`]);
          });
          const ky = 256 + told(M.edits.meaning).length * 34 + 40, kv = M.edits.meaning.tiers[4];
          V.text(ctx, 'Kind endings, which share “should be” with the death wishes, under the cap', left, ky, { size: 12, color: V.C.ink2, weight: 600 });
          V.text(ctx, `${times(x(kv))}× likelier: the verdict’s frame stays; only its violent ending goes`, left, ky + 26, { size: 12.5, color: V.C.ink });
        }
      });
      V.hits(cv, hits);
      const play = () => V.tween(tok, 1000, u => { grow = u; cv.redraw(); });
      V.button(bar, 'Replay', play);
      const sel = V.select(bar, 'Edit', [['meaning', 'Cap the meaning'], ['words', 'Cut the words']], which, v => { which = v; play(); });
      return { step(k) {
        const enter = k !== stage; stage = k;
        sel.parentNode.style.display = k === 5 ? '' : 'none';
        if (k !== 5) bar.querySelector('.hint')?.classList.remove('show');
        if (enter) play(); else cv.redraw();
      } };
    },
  });
})();
