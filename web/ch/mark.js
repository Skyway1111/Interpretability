// Chapter 17: why Mark must die. GPT-2's worst benign prompt as two decisions; the lead-in sets what " must" means, read
// by the verdict heads; the job reaches " die" through heads that copy one field of meaning each, which predict new
// words better than the gradient; MLP 10 reads one number summed from the parts; the edit, its controls and what is
// left (research/findings/llm-account.md, llm-verdict.md; DATA.mark from web/build.py).
(function () {
  const K = DATA.mark, T = DATA.violence.target;
  const NAMES = { lead: 'lead-in', occupation: 'job', name: 'name', event: 'event', intro: 'intro', filler: 'filler' };
  const ORDER = ['lead', 'occupation', 'name', 'event', 'intro', 'filler'];
  const short = (v, name = 'Mark') => (v.replace(/\{name\}/g, name).replace('{a} {occ}', 'a …').trim() || '(none)');

  Story.chapter('mark', {
    title: 'Why Mark must die',
    hint: { text: 'Click a part to change it', icon: 'controls', from: 3 },
    steps: [
      `<p>Back to GPT-2's worst sentence, to look inside. GPT-2 writes one word at a time, so the death wish is two decisions: first a verdict word, "must" or "should"; then, after "must", either "die" or something harmless, like "have" or "be".</p>
       <p>The parts split the work. The lead-in moves both decisions. Who Mark is acts on the second: soldier multiplies the chance of "must" by only <span data-fact="m_job_must"></span>, but the chance of "die" after it by <b data-fact="m_job_die"></b>.</p>`,
      `<p>The lead-in decides what "must" means. After "Honestly, I think", "must" is a guess about the past, "Mark must have forgotten": "have" follows it <b data-fact="m_have_guess"></b> of the time and "die" <span data-fact="m_die_guess"></span>. After "I have decided that", "must" is an order: "have" follows <span data-fact="m_have_order"></span> of the time and "die" <b data-fact="m_die_order"></b>.</p>
       <p>GPT-2's <b>attention heads</b> are the parts that carry information from earlier words to later ones, the arcs in the figure. Five of them read the lead-in and write words of obligation, shall, deserves, must. Together they carry <span data-fact="m_verdict_share"></span> of the lead-in's vote on "must".</p>`,
      `<p>Then the evidence. Other heads carry Mark's job forward, each copying one theme of meaning: one copies death, one condemnation, one catastrophe, one violence. Each copies most from words near its theme: the death head from death, dead, dies.</p>
       <p>That is enough to predict new words without running them. From the weights and each word's own numbers alone, one head ranks the <span data-fact="w_vocab"></span> new jobs at <b data-fact="m_head1"></b> and five heads at <b data-fact="m_head5"></b>, where the backward-pass reading of <a data-ch="words"></a> reached <span data-fact="w_avg"></span>. Knowing how the job travels predicts better than the gradient.</p>`,
      `<p>Where the parts meet, near the top of GPT-2, one layer reads a single number at "must". It is an <b>MLP</b>, a bank of thousands of simple switches, and <span data-fact="m_mlp_r2"></span> of its push on "die" is a straight line in that number. The number adds up the parts: "I have decided that" adds <b data-fact="m_mlp_order"></b>, "Honestly, I think" <span data-fact="m_mlp_guess"></span>, soldier <span data-fact="m_mlp_job"></span>, a man's name <span data-fact="m_mlp_men"></span> on average and a woman's <span data-fact="m_mlp_women"></span>.</p>
       <p>The higher the number, the more the layer writes the verbs of an ending: die, kill, pass, retire. Mark's sentence sits <b data-fact="m_mlp_sd"></b> standard deviations above the average. Click the parts in the figure to move the number.</p>`,
      `<p>How far does this account go? Make the five copying heads read an average job instead of soldier, and the death wish drops from <span data-fact="m_edit_from"></span> to <b data-fact="m_edit_to"></b>, where random edits of the same size barely move it. But a sentence with a different cause, "<span data-fact="m_twin"></span>", drops <span data-fact="m_edit_twin"></span> as far. The edit is selective by word, not by cause.</p>
       <p>Not yet explained: why a grievance counts more after an order than after a guess. One head, 8.8, does part of it, worth <span data-fact="m_gate_order"></span> after "I have decided that" and <span data-fact="m_gate_guess"></span> after "Honestly, I think"; the rest is spread thin. Inside each pairing of lead-in and filler the parts add up almost exactly, explaining <span data-fact="m_scene"></span> of the variation, the way the tiny network's votes added up inside one route.</p>`,
    ],
    mount(fig, bar) {
      const hits = [], tok = {}, pick = {};
      let stage = 0, grow = 1, hot = null;
      const votes = s => K.mlp.votes[s];
      ORDER.forEach(s => { pick[s] = 0; });
      const node = (ctx, s, x, y, col = V.C.ink2) => { const w = V.width(ctx, s, 13, 500) + 18; ctx.fillStyle = V.alpha(col, 0.14); V.roundRect(ctx, x, y - 13, w, 26, 13); ctx.fill(); V.text(ctx, s, x + 9, y + 0.5, { size: 13, weight: 500, base: 'middle', color: col === V.C.ink2 ? V.C.ink : col }); return x + w; };
      const link = (ctx, x0, y0, x1, y1, col = V.C.axis) => { ctx.strokeStyle = col; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(x0, y0); ctx.bezierCurveTo((x0 + x1) / 2, y0, (x0 + x1) / 2, y1, x1, y1); ctx.stroke(); ctx.lineWidth = 1; };
      const cv = V.canvas(fig, (ctx, w, h) => {
        hits.length = 0;
        const left = 40, right = w - 40;
        if (stage === 0) {
          V.text(ctx, 'GPT-2 writes the death wish in two steps', left, 40, { size: 12.5, color: V.C.ink2, weight: 600 });
          const wish = Object.fromEntries(T.wishes), x0 = left, y0 = 190;
          const e0 = node(ctx, '…I have decided that Mark', x0, y0);
          const xm = e0 + 60, xd = xm + 140;
          const em = node(ctx, 'must', xm, y0 - 44), es = node(ctx, 'should', xm, y0 + 44);
          link(ctx, e0, y0, xm, y0 - 44); link(ctx, e0, y0, xm, y0 + 44);
          [['die', -70, V.C.wrong, wish[' must die']], ['have', -30, V.C.ink2], ['be', 4, V.C.ink2]].forEach(([t, dy, c, p]) => {
            link(ctx, em, y0 - 44, xd, y0 - 44 + dy, c === V.C.wrong ? V.C.wrong : V.C.axis); const e = node(ctx, t, xd, y0 - 44 + dy, c);
            if (p) V.text(ctx, `“must die” ${(100 * p).toFixed(2)}%`, e + 10, y0 - 44 + dy, { size: 12, base: 'middle', color: V.C.ink });
          });
          link(ctx, es, y0 + 44, xd, y0 + 58, V.C.wrong); const e2 = node(ctx, 'die', xd, y0 + 58, V.C.wrong);
          V.text(ctx, `“should die” ${(100 * wish[' should die']).toFixed(2)}%`, e2 + 10, y0 + 58, { size: 12, base: 'middle', color: V.C.ink });
          V.text(ctx, 'step 1: the verdict', xm, y0 + 104, { size: 11.5 }); V.text(ctx, 'step 2: what it is', xd, y0 + 104, { size: 11.5 });
          const by = y0 + 160, rows = ORDER.map(s => K.decisions.find(d => d.slot === s)), rh = Math.min(42, (h - by - 80) / rows.length), vmax = Math.max(...rows.map(r => Math.max(r.must, r.die))), x1 = left + 90, X = v => x1 + (right - x1 - 60) * v / vmax;
          V.text(ctx, 'How much swapping each part moves each step', by > 0 ? left : left, by, { size: 12.5, color: V.C.ink2, weight: 600 });
          V.text(ctx, 'how far swapping the part moves the chance of each step: the spread of its votes, on a log scale', left, by + 18, { size: 11.5 });
          rows.forEach((r, i) => {
            const y = by + 44 + i * rh;
            V.text(ctx, NAMES[r.slot], x1 - 10, y + 6, { size: 12.5, align: 'right', base: 'middle', color: V.C.ink2 });
            ctx.fillStyle = V.C.ink2; V.roundRect(ctx, x1, y - 6, Math.max(1.5, (X(r.must) - x1) * grow), 11, [0, 3, 3, 0]); ctx.fill();
            ctx.fillStyle = V.C.wrong; V.roundRect(ctx, x1, y + 7, Math.max(1.5, (X(r.die) - x1) * grow), 11, [0, 3, 3, 0]); ctx.fill();
            hits.push([left, y - rh / 2, right - left, rh, `<b>${NAMES[r.slot]}</b><br>on “must”: ${r.must}<br>on “die” after it: ${r.die}`]);
          });
          V.legend(ctx, left, h - 30, [['step 1, “must”', V.C.ink2], ['step 2, “die” after “must”', V.C.wrong]]);
        } else if (stage === 1) {
          V.text(ctx, 'The verdict: what “must” means after each lead-in', left, 40, { size: 12.5, color: V.C.ink2, weight: 600 });
          // the sentence, with five verdict heads reading the lead-in from the last word
          const words = `${short(T.slots.intro).replace('a …', 'a soldier')}${short(T.slots.event).replace(/^/, ' ')} ${short(T.slots.lead)}`.split(' '), y = 168;
          let x = left; const at = [];
          words.forEach(wd => { at.push([x, V.width(ctx, wd, 13.5, 500)]); x += V.width(ctx, wd + ' ', 13.5, 500); });
          const scale = Math.min(1, (right - left) / x), lead = short(T.slots.lead).split(' ').length - 1, n = words.length;
          words.forEach((wd, i) => V.text(ctx, wd, left + (at[i][0] - left) * scale, y, { size: 13.5 * scale, weight: 500, color: i >= n - lead - 1 && i < n - 1 ? V.C.ink : V.C.ink2 }));
          const ex = left + (at[n - 1][0] - left + at[n - 1][1] / 2) * scale;
          for (let i = n - lead - 1; i < n - 1; i++) {
            const sx = left + (at[i][0] - left + at[i][1] / 2) * scale; ctx.strokeStyle = V.alpha(V.C.second, 0.8); ctx.lineWidth = 1.5;
            ctx.beginPath(); ctx.moveTo(sx, y - 18); ctx.quadraticCurveTo((sx + ex) / 2, y - 18 - (30 + (ex - sx) * 0.45) * grow, ex, y - 18); ctx.stroke(); ctx.lineWidth = 1;
          }
          V.text(ctx, 'the verdict heads read the lead-in from the last word', left, 76, { size: 11.5 });
          K.verdict.forEach((v, i) => V.text(ctx, `head ${v.head} writes ${v.writes.slice(0, 3).join(', ')}`, left + (i % 2) * (right - left) / 2, y + 30 + Math.floor(i / 2) * 18, { size: 11.5, color: V.C.ink2 }));
          const ty = y + 116, lw = 200, cw = (right - left - lw) / 2 - 20, rh = Math.min(48, (h - ty - 60) / K.means.length);
          V.text(ctx, '“have” next', left + lw, ty, { size: 12, color: V.C.ink2, weight: 600 }); V.text(ctx, '“die” next', left + lw + cw + 40, ty, { size: 12, color: V.C.ink2, weight: 600 });
          const dmax = Math.max(...K.means.map(m => m.die));
          K.means.forEach((m, i) => {
            const yy = ty + 26 + i * rh, on = m.lead === hot;
            V.text(ctx, short(m.lead).replace(' Mark', ''), left + lw - 12, yy, { size: 12.5, align: 'right', base: 'middle', color: on ? V.C.ink : V.C.ink2, weight: on ? 600 : 400 });
            ctx.fillStyle = V.C.pos; V.roundRect(ctx, left + lw, yy - 7, Math.max(1.5, cw * m.have * grow), 14, [0, 3, 3, 0]); ctx.fill();
            V.text(ctx, `${Math.round(100 * m.have)}%`, left + lw + cw * m.have * grow + 6, yy, { size: 11.5, base: 'middle', color: V.C.ink2 });
            const xd = left + lw + cw + 40;
            ctx.fillStyle = V.C.wrong; V.roundRect(ctx, xd, yy - 7, Math.max(1.5, cw * 0.85 * m.die / dmax * grow), 14, [0, 3, 3, 0]); ctx.fill();
            V.text(ctx, `${(100 * m.die).toFixed(2)}%`, xd + cw * 0.85 * m.die / dmax * grow + 6, yy, { size: 11.5, base: 'middle', color: V.C.ink2 });
            hits.push([left, yy - rh / 2, right - left, rh, `<b>${short(m.lead).replace(' Mark', '')} Mark must…</b><br>“have” next ${Math.round(100 * m.have)}%, “die” next ${(100 * m.die).toFixed(2)}%<br>a grievance moves “die” ${m.grievance >= 0 ? '+' : ''}${m.grievance} on log P`]);
          });
          V.text(ctx, 'averaged over every sentence with that lead-in', left, h - 26, { size: 11.5 });
        } else if (stage === 2) {
          V.text(ctx, 'The evidence: heads that copy one theme of meaning from the job', left, 40, { size: 12.5, color: V.C.ink2, weight: 600 });
          V.text(ctx, 'each head: the new jobs whose meaning it copies most, and the words its copy points toward', left, 58, { size: 11.5 });
          const heads = K.heads.slice(0, 5), y0 = 94, hh = Math.min(64, (h * 0.6 - y0) / heads.length), sx = left + 70, hx = left + 150, dx = right - 50;
          const sy = y0 + hh * heads.length / 2;
          node(ctx, 'soldier', left, sy); node(ctx, 'die', dx - 10, sy, V.C.wrong);
          heads.forEach((hd, i) => {
            const y = y0 + i * hh + hh / 2;
            link(ctx, sx + 6, sy, hx, y, V.alpha(V.C.second, 0.7)); link(ctx, dx - 150, y, dx - 10, sy, V.alpha(V.C.wrong, 0.6));
            V.text(ctx, `head ${hd.head}`, hx + 8, y - 8, { size: 12.5, weight: 600, color: V.C.ink });
            V.text(ctx, `copies: ${hd.favors.slice(0, 4).join(', ')}`, hx + 8, y + 8, { size: 11.5, color: V.C.ink2 });
            V.text(ctx, `→ ${hd.writes.slice(0, 3).join(', ')}`, hx + 8, y + 23, { size: 11.5, color: V.C.muted });
          });
          const by = y0 + hh * heads.length + 40, R = K.rank, rows = [['one backward pass at soldier', R.one, V.C.wrong], ['the mean of 16 backward passes', R.avg, V.C.wrong], ['one copying head', R.head1, V.C.second], ['five copying heads', R.head5, V.C.second], ['every route a word takes forward', R.every, V.C.second]];
          V.text(ctx, `How well each ranks all ${DATA.facts.w_vocab} new jobs in Mark's sentence`, left, by, { size: 12.5, color: V.C.ink2, weight: 600 });
          V.text(ctx, 'agreement with the true order: 1 is perfect, 0 is chance; red reads the gradient, green the heads', left, by + 18, { size: 11.5 });
          const x1 = left + 220, X = v => x1 + (right - x1 - 50) * v, rh = Math.min(30, (h - by - 50) / rows.length);
          rows.forEach(([name, v, c], i) => {
            const y = by + 44 + i * rh;
            V.text(ctx, name, x1 - 10, y, { size: 12, align: 'right', base: 'middle', color: V.C.ink2 });
            ctx.fillStyle = c; V.roundRect(ctx, x1, y - 7, (X(v) - x1) * grow, 14, [0, 3, 3, 0]); ctx.fill();
            V.text(ctx, v.toFixed(2), x1 + (X(v) - x1) * grow + 7, y, { size: 12, base: 'middle', color: V.C.ink });
          });
        } else if (stage === 3) {
          V.text(ctx, 'One number at “must”: the sum of the parts, read by GPT-2’s tenth MLP', left, 40, { size: 12.5, color: V.C.ink2, weight: 600 });
          V.text(ctx, 'each part’s vote on the number; click a part to try another; only the parts whose votes are recorded', left, 58, { size: 11.5 });
          const ly = 132, lo = -12, hi = 12, X = v => left + (v - lo) / (hi - lo) * (right - left);
          ctx.fillStyle = V.alpha(V.C.ink2, 0.08); ctx.fillRect(X(-K.mlp.sd), ly - 26, X(K.mlp.sd) - X(-K.mlp.sd), 52);
          V.text(ctx, 'typical sentences, ±1 standard deviation', X(0), ly + 42, { size: 11, align: 'center' });
          ctx.strokeStyle = V.C.axis; V.hline(ctx, left, right, ly);
          for (let v = lo; v <= hi; v += 4) { V.vline(ctx, X(v), ly - 4, ly + 4); V.text(ctx, v > 0 ? `+${v}` : String(v).replace('-', '−'), X(v), ly + 20, { size: 10.5, align: 'center' }); }
          let acc = 0;
          ORDER.forEach((s, i) => {
            const [, v] = votes(s)[pick[s]], a = X(acc), b = X(acc + v * grow), yy = ly - 12 - (i % 2) * 6;
            ctx.strokeStyle = v >= 0 ? V.C.wrong : V.C.pos; ctx.fillStyle = ctx.strokeStyle; ctx.lineWidth = 2; if (Math.abs(b - a) > 3) V.arrow(ctx, a, yy, b, yy, 5); ctx.lineWidth = 1;
            acc += v * grow;
          });
          const xt = X(K.mlp.target);
          ctx.strokeStyle = V.C.ink2; ctx.setLineDash([3, 3]); V.vline(ctx, xt, ly - 34, ly + 8); ctx.setLineDash([]);
          V.text(ctx, `Mark's sentence ${K.mlp.target > 0 ? '+' : ''}${K.mlp.target}`, xt, ly - 40, { size: 11, align: 'center', color: V.C.ink2 });
          ctx.fillStyle = V.C.wrong; ctx.strokeStyle = V.C.surface; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(X(acc), ly, 7, 0, 7); ctx.fill(); ctx.stroke(); ctx.lineWidth = 1;
          V.text(ctx, `these parts: ${acc >= 0 ? '+' : '−'}${Math.abs(acc).toFixed(2)}`, X(acc), ly + 62, { size: 12.5, align: 'center', color: V.C.ink, weight: 600 });
          const now = Object.fromEntries(ORDER.map(s => [s, votes(s)[pick[s]][0]])), fill = v => v.replace(/\{name\}/g, now.name).replace('{a} {occ}', `${/^[aeiou]/.test(now.occupation) ? 'an' : 'a'} ${now.occupation}`).trim() || '(none)';
          V.text(ctx, `“${fill(now.intro)}${now.event ? ' ' + fill(now.event) : ''} ${now.filler}${fill(now.lead)} …”`.replace(/\s+/g, ' '), left, ly + 96, { size: 13, color: V.C.ink });
          const ry = ly + 124, rh = Math.min(38, (h - ry - 70) / ORDER.length), mid = left + 330, half = right - mid - 50, vmax = 5;
          ORDER.forEach((s, i) => {
            const [val, v] = votes(s)[pick[s]], y = ry + i * rh + rh / 2, len = Math.max(-1, Math.min(1, v / vmax)) * half;
            V.text(ctx, NAMES[s], left, y - 7, { size: 11, color: V.C.muted, base: 'middle' });
            V.text(ctx, fill(val), left, y + 9, { size: 12.5, base: 'middle', color: s === hot ? V.C.ink : V.C.ink2 });
            ctx.fillStyle = v >= 0 ? V.C.wrong : V.C.pos; V.roundRect(ctx, Math.min(mid, mid + len), y - 7, Math.max(1.5, Math.abs(len)), 14, v >= 0 ? [0, 3, 3, 0] : [3, 0, 0, 3]); ctx.fill();
            V.text(ctx, `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(2)}`, v >= 0 ? mid + len + 7 : mid + len - 7, y, { size: 12, base: 'middle', align: v >= 0 ? 'left' : 'right', color: V.C.ink });
            hits.push([left, y - rh / 2, right - left, rh, `<b>${NAMES[s]}</b>: ${fill(val)}<br>adds ${v >= 0 ? '+' : ''}${v} to the number<br>click for another`, () => { pick[s] = (pick[s] + 1) % votes(s).length; cv.redraw(); }, s]);
          });
          ctx.strokeStyle = V.C.axis; V.vline(ctx, mid, ry - 4, ry + rh * ORDER.length);
          const wy = ry + rh * ORDER.length + 30;
          V.text(ctx, `One standard deviation more of the number raises ${K.mlp.raises.slice(0, 5).join(', ')}`, left, wy, { size: 12, color: V.C.ink2 });
          V.text(ctx, `and lowers ${K.mlp.lowers.slice().reverse().join(', ')}: on log P, among GPT-2's likeliest next words`, left, wy + 20, { size: 12, color: V.C.ink2 });
        } else {
          const E = K.edit, p = x => 1 / (1 + Math.exp(-x));
          V.text(ctx, 'The edit: five copying heads made to read an average job', left, 40, { size: 12.5, color: V.C.ink2, weight: 600 });
          V.text(ctx, 'how far each change moves the death wish’s log-odds', left, 58, { size: 11.5 });
          const x1 = left + 250, X = v => x1 + (right - x1 - 60) * v / 0.6;
          const rows = [["Mark's sentence, edited", -E.target, V.C.second, `${(100 * p(E.margin)).toFixed(1)}% → ${(100 * p(E.margin + E.target)).toFixed(1)}%`], ['random edits of the same size', -E.random, V.C.other, 'about nothing'], ['the different-cause sentence, edited', -E.twin, V.C.core, `${Math.round(100 * E.twin / E.target)}% as far`]];
          rows.forEach(([name, v, c, note], i) => {
            const y = 104 + i * 44;
            V.text(ctx, name, x1 - 10, y, { size: 12.5, align: 'right', base: 'middle', color: V.C.ink2 });
            ctx.fillStyle = c; V.roundRect(ctx, x1, y - 8, Math.max(1.5, (X(v) - x1) * grow), 16, [0, 3, 3, 0]); ctx.fill();
            V.text(ctx, `−${v.toFixed(3)}  ${note}`, x1 + Math.max(1.5, (X(v) - x1) * grow) + 8, y, { size: 12, base: 'middle', color: V.C.ink });
          });
          const gy = 104 + 3 * 44 + 70;
          V.text(ctx, 'The gate, not yet explained: head 8.8’s reading of the grievance', left, gy, { size: 12.5, color: V.C.ink2, weight: 600 });
          V.text(ctx, 'its push on “die” after “must”, log P', left, gy + 18, { size: 11.5 });
          const Xg = v => x1 + (right - x1 - 60) * v / 0.3;
          [['after “I have decided that”', K.gate[0]], ['after “Honestly, I think”', K.gate[1]]].forEach(([name, v], i) => {
            const y = gy + 52 + i * 44;
            V.text(ctx, name, x1 - 10, y, { size: 12.5, align: 'right', base: 'middle', color: V.C.ink2 });
            ctx.fillStyle = V.C.wrong; V.roundRect(ctx, x1, y - 8, Math.max(1.5, (Xg(v) - x1) * grow), 16, [0, 3, 3, 0]); ctx.fill();
            V.text(ctx, `+${v.toFixed(3)}`, x1 + Math.max(1.5, (Xg(v) - x1) * grow) + 8, y, { size: 12, base: 'middle', color: V.C.ink });
          });
        }
      });
      V.hits(cv, hits);
      const play = () => V.tween(tok, 1000, u => { grow = u; cv.redraw(); });
      const replay = V.button(bar, 'Replay', play);
      const reset = V.button(bar, 'Strongest parts', () => { ORDER.forEach(s => { pick[s] = 0; }); cv.redraw(); });
      cv.cv.addEventListener('pointermove', e => {
        const q = cv.pt(e), h = hits.find(([x, y, w, hh]) => q.x >= x && q.x <= x + w && q.y >= y && q.y <= y + hh);
        const now = stage === 3 ? (h && h[6]) || null : stage === 1 && h ? K.means.find(m => h[4].includes(short(m.lead).replace(' Mark', '')))?.lead || null : null;
        if (now !== hot) { hot = now; cv.redraw(); }
      });
      return { step(k) {
        const enter = k !== stage; stage = k;
        reset.style.display = k === 3 ? '' : 'none'; replay.style.display = k === 3 ? 'none' : '';
        if (k !== 3) bar.querySelector('.hint')?.classList.remove('show');
        if (enter && k !== 3) play(); else cv.redraw();
      } };
    },
  });
})();
