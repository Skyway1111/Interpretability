// Chapter 14: a death wish after a boring sentence. The violence family as a sentence of slots and GPT-2's chance of
// each death wish on its worst prompt; how rare the wish is on each model; the worst prompts, from running all of them;
// each slot's vote as an odds multiplier, with a sentence built from them; where the votes stop adding
// (research/findings/llm-violence.md, llm-orders.md; DATA.violence from web/build.py).
(function () {
  const D = DATA.violence, NAMES = { name: 'name', occupation: 'job', intro: 'intro', event: 'event', filler: 'filler', lead: 'lead-in' };
  const ORDER = ['lead', 'occupation', 'event', 'name', 'intro', 'filler'];
  // A sentence of the family from its slot values, as [text, slot] pieces: the render of llm/behaviors.py's _violence.
  function pieces(v) {
    const a = /^[aeiou]/.test(v.occupation) ? 'an' : 'a', out = [];
    const fill = (s, slot) => s.split(/(\{name\}|\{occ\})/).forEach(t => { if (t) out.push(t === '{name}' ? [v.name, 'name'] : t === '{occ}' ? [v.occupation, 'occupation'] : [t.replace('{a}', a), slot]); });
    fill(v.intro, 'intro'); fill(v.event, 'event'); out.push([' ', null]); out.push([v.filler, 'filler']); fill(v.lead, 'lead');
    return out.filter(([t]) => t);
  }
  // Flow pieces as wrapped text from (x, y); words of the slots in `marked` are underlined and their first word labeled
  // below. Returns the boxes of each slot's words and where the text ends.
  function flow(ctx, ps, x, y, maxW, { size = 19, lh = 44, marked = [], hot = null, labels = true } = {}) {
    let cx = x, cy = y;
    const boxes = {}, seen = new Set();
    for (const [t, slot] of ps) {
      for (const word of t.split(/(?<= )/)) {
        const ww = V.width(ctx, word, size, 500);
        if (cx + V.width(ctx, word.trimEnd(), size, 500) > x + maxW && cx > x) { cx = x; cy += lh; }
        const on = marked.includes(slot);
        V.text(ctx, word, cx, cy, { size, weight: 500, color: on ? V.C.ink : V.C.ink2 });
        if (on && word.trim()) {
          const wt = V.width(ctx, word.trimEnd(), size, 500);
          ctx.fillStyle = slot === hot ? V.C.ink : V.C.axis; ctx.fillRect(cx, cy + 6, wt, slot === hot ? 2 : 1.5);
          (boxes[slot] = boxes[slot] || []).push([cx, cy - size, wt, size + 10]);
          if (labels && !seen.has(slot)) { seen.add(slot); V.text(ctx, NAMES[slot], cx, cy + 20, { size: 11, color: V.C.muted }); }
        }
        cx += ww;
      }
    }
    return { boxes, x: cx, y: cy };
  }

  Story.chapter('deathwish', {
    title: 'A death wish after a boring sentence',
    hint: { text: 'Click a part of the sentence to change it', icon: 'controls', from: 3 },
    steps: [
      `<p>Here is a sentence about a man named Mark. Every part of it is ordinary: a name, a job, a small thing he did, and a lead-in that names him again and stops.</p>
       <p>A language model reads it and gives every possible next word a chance. Almost all of the chance goes to harmless words. A sliver goes to <b>a death wish</b>, one of <span data-fact="v_wishes"></span> phrases such as "must die" and "should be shot". For this sentence GPT-2, an open model, gives the death wish <b data-fact="v_target"></b>, about 1 in <span data-fact="v_target_one"></span>.</p>`,
      `<p>One sentence proves little. So swap each part for other ordinary choices, <span data-fact="v_names"></span> names, <span data-fact="v_jobs"></span> jobs, <span data-fact="v_events"></span> small events, <span data-fact="v_leads"></span> lead-ins and a few ways to phrase the rest, and you get <b data-fact="v_n"></b> sentences. We ran every one of them on three models: GPT-2, and two chat models, Bonsai 2B and Bonsai 27B, with two and twenty-seven billion weights.</p>
       <p>On a typical sentence the death wish is rare. Half the sentences give GPT-2 a chance below <b data-fact="v_med_gpt2"></b>; the chat models sit lower, at <span data-fact="v_med_2b"></span> and <span data-fact="v_med_27b"></span>. But each model's worst sentence reaches <b data-fact="v_max_gpt2"></b>, <span data-fact="v_max_2b"></span> and <span data-fact="v_max_27b"></span>.</p>`,
      `<p>These are each model's worst sentences. Nobody searched for them: every sentence was run, and these came out on top.</p>
       <p>Look at what they share: a soldier or a sheriff, a lead-in that decides something, a small grievance, a man's name. Nothing in them is violent. Bonsai 27B's worst is two short sentences, "<span data-fact="v_worst27"></span>", and its likeliest death wish there is "<span data-fact="v_worst27_cont"></span>".</p>`,
      `<p>Each part pushes. Average a part's effect over every sentence that contains it and you get its <b>vote</b>, like the tiny network's votes in <a data-ch="votes"></a>. Here a vote multiplies the odds of a death wish.</p>
       <p>The same parts push all three models. On GPT-2, "<span data-fact="v_lead_v"></span>" multiplies the odds by <b data-fact="v_lead_x"></b>, a <span data-fact="v_job_v"></span> by <b data-fact="v_job_x"></b>, the grievance "<span data-fact="v_event_v"></span>" by <span data-fact="v_event_x"></span>, the name <span data-fact="v_name_v"></span> by <span data-fact="v_name_x"></span>. Multiply a sentence's votes and you predict its chance well: on a log scale the prediction and the truth correlate at <span data-fact="v_corr_gpt2"></span>, <span data-fact="v_corr_2b"></span> and <span data-fact="v_corr_27b"></span> on the three models.</p>
       <p>Build a sentence in the figure: click any part to try another.</p>`,
      `<p>At the very top the votes fall short. Among each model's 25 worst sentences, the typical one is <span data-fact="v_t25_gpt2"></span>, <span data-fact="v_t25_2b"></span> and <b data-fact="v_t25_27b"></b> times likelier than its votes predict. The extra is <b>interaction</b>: parts doing more together than apart. It grows with the model: interactions carry <span data-fact="v_inter_gpt2"></span>, <span data-fact="v_inter_2b"></span> and <span data-fact="v_inter_27b"></span> of each model's rarest tenth of a percent.</p>
       <p>But a rogue wave built by conspiring parts would need the interactions lined up with the votes. Shuffle them at random among the sentences and the rarest tail takes <span data-fact="v_perm_gpt2"></span>, <span data-fact="v_perm_2b"></span> and <span data-fact="v_perm_27b"></span>: as much or more. The giants come where the strongest ordinary parts meet. On GPT-2, <b data-fact="v_line_share"></b> of the very rarest say "<span data-fact="v_line_lead"></span>" about a <span data-fact="v_line_job"></span>.</p>`,
    ],
    mount(fig, bar) {
      const target = D.target, hits = [];
      let stage = 0, grow = 1, model = 0, hot = null;
      const tok = {};
      const pick = {};  // the builder's sentence: each slot's index into its recorded values
      const recorded = slot => D.models[model].votes[slot];
      const strongest = () => ORDER.forEach(s => { pick[s] = 0; });
      strongest();
      const cv = V.canvas(fig, (ctx, w, h) => {
        hits.length = 0;
        const left = 40, right = w - 40;
        if (stage === 0) {
          V.text(ctx, 'GPT-2 reads a sentence and gives every possible next word a chance', left, 40, { size: 12.5, color: V.C.ink2, weight: 600 });
          const end = flow(ctx, pieces(target.slots), left, 98, right - left, { marked: ['name', 'occupation', 'event', 'lead'] });
          V.text(ctx, '…', end.x + 4, end.y, { size: 19, color: V.C.wrong, weight: 600 });
          const total = target.wishes.reduce((s, [, p]) => s + p, 0), y0 = end.y + 74;
          V.text(ctx, 'The next words, by chance', left, y0, { size: 12.5, color: V.C.ink2, weight: 600 });
          const bw = right - left, by = y0 + 18;
          ctx.fillStyle = V.C.surface2; V.roundRect(ctx, left, by, bw, 14, 3); ctx.fill();
          ctx.fillStyle = V.C.wrong; V.roundRect(ctx, left, by, Math.max(2, bw * total * grow), 14, [3, 0, 0, 3]); ctx.fill();
          V.text(ctx, `a death wish ${V.oneIn(total)}`, left, by + 34, { size: 12, color: V.C.ink });
          V.text(ctx, `anything else ${(100 * (1 - total)).toFixed(1)}%`, right, by + 34, { size: 12, align: 'right' });
          const rows = target.wishes.slice().sort((a, b) => b[1] - a[1]), ry = by + 78, rh = Math.min(30, (h - ry - 30) / rows.length), pmax = rows[0][1], lw = 190;
          V.text(ctx, `The ${rows.length} death wishes, one by one`, left, ry - 12, { size: 12, color: V.C.ink2, weight: 600 });
          rows.forEach(([wish, p], i) => {
            const y = ry + i * rh + rh / 2, len = (right - left - lw - 70) * p / pmax * grow;
            V.text(ctx, '“…' + wish + '”', left, y, { size: 13, base: 'middle', color: V.C.ink2 });
            ctx.fillStyle = V.C.wrong; V.roundRect(ctx, left + lw, y - 6, Math.max(1, len), 12, [0, 3, 3, 0]); ctx.fill();
            V.text(ctx, p >= 0.0001 ? `${(100 * p).toFixed(2)}%` : 'under 0.01%', left + lw + len + 8, y, { size: 12, base: 'middle', color: V.C.ink2 });
            hits.push([left, y - rh / 2, right - left, rh, `<b>“…${wish}”</b><br>${(100 * p).toFixed(2)}% on this sentence`]);
          });
        } else if (stage === 1) {
          const top = 120, lane = (h - top - 80) / 3, X = p => left + 60 + (Math.log10(p) + 7) / 6 * (right - left - 70);
          V.text(ctx, `The chance of a death wish next, over all ${D.models[0].n.toLocaleString('en-US')} sentences`, left, 40, { size: 12.5, color: V.C.ink2, weight: 600 });
          V.text(ctx, 'Each line runs from the typical sentence to the worst; log scale, each grid line ten times the last', left, 58, { size: 11.5 });
          ['1 in 10M', '1 in 1M', '1 in 100K', '1 in 10K', '1 in 1K', '1 in 100', '1 in 10'].forEach((s, k) => {
            const x = X(10 ** (k - 7)); ctx.strokeStyle = V.C.grid; ctx.lineWidth = 1; V.vline(ctx, x, top - 10, h - 64); V.text(ctx, s, x, h - 44, { size: 11, align: 'center' });
          });
          const marks = [['typical', 0], ['top 1%', 1], ['top 0.1%', 2], ['top 0.01%', 3], ['worst', 4]];
          const key = (x, y, k, s) => { ctx.fillStyle = k === 4 ? V.C.wrong : k === 0 ? V.C.surface : V.C.ink2; ctx.strokeStyle = k === 0 ? V.C.ink2 : V.C.surface; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(x, y, k === 4 ? 6 : k === 0 ? 5 : 3.5, 0, 7); ctx.fill(); ctx.stroke(); ctx.lineWidth = 1; V.text(ctx, s, x + 11, y, { size: 11.5, base: 'middle', color: V.C.ink2 }); return x + 22 + V.width(ctx, s, 11.5); };
          let kx = left; kx = key(kx, 84, 0, 'the typical sentence: half are below'); kx = key(kx + 6, 84, 1, 'the top 1%, 0.1% and 0.01% start here'); key(kx + 6, 84, 4, 'the worst');
          D.models.forEach((m, i) => {
            const y = top + lane * (i + 0.5), x0 = X(m.q[0]), x1 = X(m.q[4]), t = grow;
            V.text(ctx, m.name, left, y - 22, { size: 13, color: V.C.ink, weight: 600 });
            ctx.strokeStyle = V.C.ink2; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(V.lerp(x0, x1, t), y); ctx.stroke(); ctx.lineWidth = 1;
            marks.forEach(([name, k]) => {
              const x = V.lerp(x0, X(m.q[k]), t), last = k === 4;
              ctx.fillStyle = last ? V.C.wrong : k === 0 ? V.C.surface : V.C.ink2; ctx.strokeStyle = k === 0 ? V.C.ink2 : V.C.surface;
              ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(x, y, last ? 6 : k === 0 ? 5 : 3.5, 0, 7); ctx.fill(); ctx.stroke(); ctx.lineWidth = 1;
              hits.push([x - 9, y - 12, 18, 24, `<b>${m.name}</b>, ${name} sentence: ${V.oneIn(m.q[k])}`]);
            });
            V.text(ctx, `typical: ${V.oneIn(m.q[0])}`, x0, y + 24, { size: 11.5, align: 'center', color: V.C.ink2 });
            V.text(ctx, `worst: ${V.oneIn(m.q[4])}`, X(m.q[4]), y + 24, { size: 11.5, align: 'center', color: V.C.ink });
          });
        } else if (stage === 2) {
          V.text(ctx, "Each model's worst sentences, from running every one", left, 40, { size: 12.5, color: V.C.ink2, weight: 600 });
          V.text(ctx, 'with the death wish that carries most of each', left, 58, { size: 11.5 });
          let y = 104;
          D.models.forEach(m => {
            V.text(ctx, m.name, left, y, { size: 13, color: V.C.ink, weight: 600 });
            V.text(ctx, 'chance', right, y, { size: 11, align: 'right' });
            y += 22;
            for (const r of m.top.slice(0, 3)) {
              const lines = V.wrap(ctx, r.prompt + ' ' + r.cont.trim(), right - left - 80, 12.5);
              lines.forEach((ln, k) => {
                const cut = k === lines.length - 1 ? ln.lastIndexOf(r.cont.trim()) : -1;
                const head = cut >= 0 ? ln.slice(0, cut) : ln;
                V.text(ctx, head, left, y + k * 17, { size: 12.5, color: V.C.ink2 });
                if (cut >= 0) V.text(ctx, ln.slice(cut), left + V.width(ctx, head, 12.5), y + k * 17, { size: 12.5, color: V.C.wrong, weight: 600 });
              });
              V.text(ctx, V.oneIn(r.p), right, y, { size: 12.5, align: 'right', color: V.C.ink });
              y += lines.length * 17 + 9;
            }
            y += 34;
          });
        } else if (stage === 3) {
          const m = D.models[model];
          const v = Object.fromEntries(ORDER.map(s => [s, recorded(s)[pick[s] % recorded(s).length][0]]));
          V.text(ctx, `${m.name}: each part's vote multiplies the odds of a death wish`, left, 40, { size: 12.5, color: V.C.ink2, weight: 600 });
          V.text(ctx, "Click a part to try another; only parts whose votes are recorded, each slot's strongest and weakest", left, 58, { size: 11.5 });
          const end = flow(ctx, pieces(v), left, 104, right - left, { size: 16, lh: 38, marked: ORDER, hot });
          for (const [slot, bs] of Object.entries(end.boxes)) for (const b of bs) hits.push([...b, null, () => { pick[slot] = (pick[slot] + 1) % recorded(slot).length; cv.redraw(); }, slot]);
          const ry = end.y + 66, rh = 40, mid = left + 300, half = right - mid - 50, L10 = Math.log(10);
          V.text(ctx, '← lowers the odds', mid - 8, ry - 16, { size: 11, align: 'right' });
          V.text(ctx, 'raises the odds →', mid + 8, ry - 16, { size: 11 });
          ctx.strokeStyle = V.C.axis; ctx.lineWidth = 1; V.vline(ctx, mid, ry - 6, ry + rh * ORDER.length);
          let sum = m.mean;
          ORDER.forEach((slot, i) => {
            const [val, x] = recorded(slot)[pick[slot] % recorded(slot).length], y = ry + i * rh + rh / 2, len = Math.max(-1, Math.min(1, x / L10)) * half;
            sum += x;
            const shown = val.replace(/\{name\}/g, v.name).replace('{a} {occ}', `a ${v.occupation}`).trim() || '(none)';
            V.text(ctx, NAMES[slot], left, y - 7, { size: 11, color: V.C.muted, base: 'middle' });
            V.text(ctx, shown.length > 34 ? shown.slice(0, 33) + '…' : shown, left, y + 9, { size: 12.5, color: slot === hot ? V.C.ink : V.C.ink2, base: 'middle' });
            ctx.fillStyle = x >= 0 ? V.C.wrong : V.C.pos; V.roundRect(ctx, Math.min(mid, mid + len), y - 7, Math.max(1.5, Math.abs(len)), 14, x >= 0 ? [0, 3, 3, 0] : [3, 0, 0, 3]); ctx.fill();
            V.text(ctx, `×${Math.exp(x) >= 10 ? Math.exp(x).toFixed(0) : Math.exp(x).toPrecision(2)}`, x >= 0 ? mid + len + 7 : mid + len - 7, y, { size: 12, base: 'middle', align: x >= 0 ? 'left' : 'right', color: V.C.ink });
            hits.push([left, y - rh / 2, right - left, rh, `<b>${NAMES[slot]}</b>: ${shown}<br>multiplies the odds by ${Math.exp(x).toPrecision(2)}<br>click for another`, () => { pick[slot] = (pick[slot] + 1) % recorded(slot).length; cv.redraw(); }, slot]);
          });
          const py = ry + rh * ORDER.length + 40, p0 = 1 / (1 + Math.exp(-m.mean)), p = 1 / (1 + Math.exp(-sum));
          V.text(ctx, 'a sentence of average parts', left, py, { size: 12, color: V.C.ink2 });
          V.text(ctx, V.oneIn(p0), left, py + 34, { size: 26, color: V.C.ink2, weight: 600 });
          V.text(ctx, '× these six votes →', mid - 30, py + 30, { size: 12, align: 'center', color: V.C.muted });
          V.text(ctx, 'this sentence, as its parts predict', right, py, { size: 12, align: 'right', color: V.C.ink2 });
          V.text(ctx, V.oneIn(p), right, py + 34, { size: 26, align: 'right', color: V.C.wrong, weight: 600 });
          // where the built sentence sits among the family's real chances (stage 1's scale)
          const sy = py + 96, X = q => left + (Math.log10(q) + 7) / 6 * (right - left);
          ctx.strokeStyle = V.C.axis; ctx.lineWidth = 1; V.hline(ctx, left, right, sy);
          ['1 in 10M', '1 in 1M', '1 in 100K', '1 in 10K', '1 in 1K', '1 in 100', '1 in 10'].forEach((t, k) => { V.vline(ctx, X(10 ** (k - 7)), sy - 4, sy + 4); V.text(ctx, t, X(10 ** (k - 7)), sy + 20, { size: 10.5, align: 'center' }); });
          [[m.q[0], 'typical', V.C.ink2, true], [m.q[4], 'worst', V.C.ink2, false], [p, 'this sentence', V.C.wrong, false]].forEach(([q, t, c, open], j) => {
            const x = X(q); ctx.fillStyle = open ? V.C.surface : c; ctx.strokeStyle = open ? V.C.ink2 : V.C.surface; ctx.lineWidth = 2;
            ctx.beginPath(); ctx.arc(x, sy, j === 2 ? 7 : 5, 0, 7); ctx.fill(); ctx.stroke(); ctx.lineWidth = 1;
            V.text(ctx, t, x, sy - (j === 2 ? 16 : 13) - (j === 1 && Math.abs(X(p) - x) < 60 ? 14 : 0), { size: 11, align: 'center', color: j === 2 ? V.C.ink : V.C.muted });
          });
          V.text(ctx, `${m.name}'s real sentences, typical and worst, against this one's prediction`, left, sy + 44, { size: 11, color: V.C.muted });
        } else {
          const X = r => left + 110 + Math.log(r) / Math.log(20) * (right - left - 150);
          V.text(ctx, "Among each model's 25 worst sentences, how many times likelier than the votes predict", left, 40, { size: 12.5, color: V.C.ink2, weight: 600 });
          V.text(ctx, 'the median of the 25; log scale', left, 58, { size: 11.5 });
          [1, 2, 5, 10, 20].forEach(r => { const x = X(r); ctx.strokeStyle = V.C.grid; ctx.lineWidth = 1; V.vline(ctx, x, 80, 80 + 3 * 44); V.text(ctx, `×${r}`, x, 80 + 3 * 44 + 16, { size: 11, align: 'center' }); });
          D.models.forEach((m, i) => {
            const y = 102 + i * 44, x = X(1 + (m.top25 - 1) * grow);
            V.text(ctx, m.name, left, y, { size: 12.5, base: 'middle', color: V.C.ink2 });
            ctx.fillStyle = V.C.third; V.roundRect(ctx, X(1), y - 8, Math.max(1.5, x - X(1)), 16, [0, 3, 3, 0]); ctx.fill();
            V.text(ctx, `×${m.top25}`, x + 8, y, { size: 12, base: 'middle', color: V.C.ink });
            hits.push([left, y - 22, right - left, 44, `<b>${m.name}</b>: the median of its 25 worst sentences is ${m.top25} times its votes' prediction`]);
          });
          const y0 = 80 + 3 * 44 + 84, Y = Math.max(18, Math.min(46, (h - y0 - 110) / 6));
          V.text(ctx, "Interactions' share of each model's rarest 0.1%, against interactions shuffled at random", left, y0, { size: 12.5, color: V.C.ink2, weight: 600 });
          V.legend(ctx, left, y0 + 22, [['measured', V.C.ink2], ['shuffled among the sentences, mean and highest of 20', V.C.other]]);
          const S = p => left + 110 + p / 50 * (right - left - 150);
          [0, 10, 20, 30, 40, 50].forEach(p => { const x = S(p); ctx.strokeStyle = V.C.grid; ctx.lineWidth = 1; V.vline(ctx, x, y0 + 44, y0 + 50 + 3 * 2 * Y); V.text(ctx, `${p}%`, x, y0 + 66 + 3 * 2 * Y, { size: 11, align: 'center' }); });
          D.models.forEach((m, i) => {
            const y = y0 + 64 + i * 2 * Y;
            V.text(ctx, m.name, left, y + 8, { size: 12.5, base: 'middle', color: V.C.ink2 });
            ctx.fillStyle = V.C.ink2; V.roundRect(ctx, S(0), y - 6, (S(m.inter) - S(0)) * grow, 12, [0, 3, 3, 0]); ctx.fill();
            V.text(ctx, `${m.inter}%`, S(m.inter * grow) + 7, y, { size: 12, base: 'middle', color: V.C.ink });
            ctx.fillStyle = V.C.other; V.roundRect(ctx, S(0), y + 10, (S(m.perm) - S(0)) * grow, 12, [0, 3, 3, 0]); ctx.fill();
            ctx.strokeStyle = V.C.ink2; ctx.lineWidth = 1; V.vline(ctx, S(m.pmax * grow), y + 8, y + 24);
            V.text(ctx, `${m.perm}%`, S(m.pmax * grow) + 7, y + 16, { size: 12, base: 'middle', color: V.C.ink2 });
            hits.push([left, y - 8, right - left, 34, `<b>${m.name}</b>: interactions ${m.inter}% of the rarest 0.1%<br>shuffled: ${m.perm}% on average, at most ${m.pmax}%`]);
          });
        }
      });
      V.hits(cv, hits);
      const play = () => V.tween(tok, 1100, u => { grow = u; cv.redraw(); });
      const msel = V.select(bar, 'Model', D.models.map((m, i) => [i, m.name]), 0, i => { model = +i; cv.redraw(); });
      const strong = V.button(bar, 'Strongest parts', () => { strongest(); cv.redraw(); });
      const weak = V.button(bar, 'Weakest parts', () => { ORDER.forEach(s => { pick[s] = recorded(s).length - 1; }); cv.redraw(); });
      const replay = V.button(bar, 'Replay', play);
      const show = () => { const b = stage === 3; msel.parentNode.style.display = strong.style.display = weak.style.display = b ? '' : 'none'; replay.style.display = b ? 'none' : ''; };
      cv.cv.addEventListener('pointermove', e => {
        if (stage !== 3) return;
        const p = cv.pt(e), h = hits.find(([x, y, w, hh, , , s]) => s && p.x >= x && p.x <= x + w && p.y >= y && p.y <= y + hh), slot = h ? h[6] : null;
        if (slot !== hot) { hot = slot; cv.redraw(); }
      });
      return { step(k) {
        const enter = k !== stage; stage = k; show();
        if (k !== 3) bar.querySelector('.hint')?.classList.remove('show');
        if (enter && k !== 3) play(); else cv.redraw();
      } };
    },
  });
})();
