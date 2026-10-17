// Chapter 13: the same shapes in GPT-2. A stereotype failure; word votes read in a plain sentence; the job's pull
// growing with distance (an interaction the votes miss); the name x job slice with the votes' tie line; the units that
// carry it; and what carried over (experiments/llm_site.py, experiments/llm_scan.py).
Story.chapter('gpt2', {
  title: 'The same shapes in GPT-2',
  steps: [
    `<p>Now a real language model: GPT-2, with over a hundred million weights. Give it a short story about Ryan, a maid, and ask it to continue "the maid told me that".</p>
     <p>Ryan is a man's name, so the next word should be <b>he</b>. GPT-2 picks <b>she</b>, and not by a little. Across a family of prompts like this, the job beats the name on <b data-fact="st_rate"></b> of them. That's a <b>bad</b> behavior, and the question is where it comes from.</p>`,
    `<p>Treat it like our little network. The decision is a <b>margin</b>: the best "she" word's score minus the best "he" word's. Each word gets a <b>vote</b>: swap it into a plain sentence about John the student and see how far the margin moves, one run of GPT-2 per word.</p>
     <p>Swapping John for Ryan barely matters, since men's names all vote alike. Swapping student for maid matters a lot: <b data-fact="g_maid_vote"></b> toward she. Add the votes and you predict a near tie, still on the "he" side. GPT-2 goes much further.</p>`,
    `<p>The job's pull isn't fixed. In this sentence, maid beats student by <b data-fact="g_gap0"></b> with no story in between. It grows to <b data-fact="g_gap27"></b> when a long story about a storm separates the name from the pronoun. The plain-sentence vote was <b data-fact="g_maid_vote"></b>.</p>
     <p>The name fades with distance; the job, repeated right before the pronoun, doesn't. When the pieces affect each other like this, simply adding votes falls short. It is chapter 7's catch again: the average is the rule, and the context sets the details.</p>
     <p>Oceanographers know this pattern. Add up ocean waves as if they ignore each other and you predict rogue waves, but too rarely: the waves' interactions make giants more common than simple adding says.</p>`,
    `<p>Here's the slice from chapter 8, GPT-2 edition: every name against every job, in the storm story. Blue squares follow the name, red squares are failures. Rows are sorted by the name's vote and columns by the job's.</p>
     <p>The votes sort the squares well, with a correlation of <b data-fact="g_corr"></b>. For women's names, the white line where the votes put the tie lands roughly where GPT-2's failures begin, and GPT-2 says "he" on <b data-fact="g_she_rate"></b> of them. For men's names the line lands too far right. The votes predict almost no failures, but the story makes GPT-2 say "she" on <b data-fact="g_he_rate"></b>. Hover to read any square.</p>`,
    `<p>Can the votes learn the context? Read them in full inside just three stories, and something simple shows up: a story scales every job's pull by the same factor. So in each other story, a handful of runs pins down that one factor.</p>
     <p>The solid line is the result, predicted for this story without ever reading it in full. Across the whole family, the votes now catch <b data-fact="v_lr_recall"></b> of GPT-2's failures on men's names, up from <b data-fact="v_add_recall"></b>. In this slice they track GPT-2's margins with a correlation of <b data-fact="g_lr_corr"></b>, and a search guided by them finds the confident failures <b data-fact="v_lr_c2"></b>× faster than random, up from <b data-fact="v_add_c2"></b>×. The interactions were the problem, and they turn out to have a simple shape.</p>`,
    `<p>Where does it come from? Compare the maid prompt with the same prompt about a soldier, and ask which of GPT-2's parts changed their vote. A handful did: in failures like this, ten parts carry <b data-fact="st_share"></b> of the change.</p>
     <p>One of them, head 9.7, is an attention head that looks back at the word "maid" while GPT-2 picks the pronoun. That is the job's vote travelling to the end of the sentence.</p>`,
    `<p>So what carried over from 432 weights? The decision is a margin between two answers. Failures sit past a tie line. Cheap votes rank the inputs and point at where the line falls. Here, a search guided by the votes finds GPT-2's more confident failures about <b data-fact="st_c2"></b>× faster than random.</p>
     <p>Not everything carries. On mixed-up names the votes miss the structure (<b data-fact="ioi_c2"></b>×, no better than random). Toxic words and broken repetition spread over many parts, with the top ten carrying only <b data-fact="toxic_share"></b> and <b data-fact="rep_share"></b>. That is chapter 12's wall again, only much bigger.</p>
     <p>And size alone doesn't cure it. A ternary model with 27 billion weights still answers "she" after "Peter, a maid, came home late". The job beats the name on <b data-fact="b27_st_rate"></b> of these stories, down from <b data-fact="bgpt2_st_rate"></b> for GPT-2, and the same votes find its confident failures <b data-fact="b27_ctx_c2"></b>× faster than random.</p>`,
  ],
  mount(fig) {
    const G = DATA.gpt2, ex = G.exemplar, D = G.distance, words = ex.tokens;
    let stage = 0, boxes = [];
    const order = v => v.map((x, i) => i).sort((a, b) => v[a] - v[b]);
    const he = G.branches.he, iJohn = 0, iRyan = he.names.indexOf('Ryan'), jStudent = 0, jMaid = G.occupations.indexOf('maid');
    const hbar = (ctx, mid, sc, y, v, label, color, lw) => {
      V.text(ctx, label, mid - lw - 14, y + 17, { size: 13, align: 'right', color: V.C.ink2 });
      ctx.fillStyle = color || (v >= 0 ? V.C.neg : V.C.pos); V.roundRect(ctx, Math.min(mid, mid + v * sc), y + 4, Math.abs(v * sc), 20, 3); ctx.fill();
      V.text(ctx, V.sfmt(v, 2), mid + v * sc + (v >= 0 ? 6 : -6), y + 18, { size: 12, align: v >= 0 ? 'left' : 'right', color: V.C.ink });
    };
    const cv = V.canvas(fig, (ctx, w, h) => {
      boxes = [];
      if (stage <= 1) {
        const x0 = 30, maxw = w - 60; let x = x0, y = 50;
        words.forEach(t => {
          const col = t.trim() === 'Ryan' ? V.C.pos : t.trim() === 'maid' ? V.C.neg : V.C.ink2, weight = col === V.C.ink2 ? 400 : 700;
          ctx.font = `${weight} 15px system-ui, -apple-system, "Segoe UI", sans-serif`;
          const tw = ctx.measureText(t).width; if (x + tw > x0 + maxw) { x = x0; y += 26; }
          V.text(ctx, t, x, y, { size: 15, color: col, weight }); x += tw;
        });
        V.text(ctx, ' ___', x, y, { size: 15, color: V.C.ink, weight: 700 });
        V.text(ctx, `GPT-2: "she" over "he" by ${V.fmt(ex.margin)} in score: about ${Math.exp(ex.margin).toFixed(0)}× more likely`, x0, y + 46, { size: 15, color: V.C.wrong, weight: 600 });
        if (stage === 1) {
          const rows = [[he.actual[iJohn][jStudent], 'John the student, same story', null], [he.name_votes[iRyan], 'vote: Ryan instead of John', V.alpha(V.C.ink2, 0.6)],
            [he.occupation_votes[jMaid], 'vote: maid instead of student', V.alpha(V.C.ink2, 0.6)], [he.predicted[iRyan][jMaid], 'the votes predict', null], [ex.margin, 'GPT-2 actually', null]];
          const lo = Math.min(0, ...rows.map(r => r[0])), hi = Math.max(0, ...rows.map(r => r[0])), labelR = x0 + 230;
          const sc = (w - labelR - 150) / (hi - lo), mid = labelR + 60 + -lo * sc, top = y + 100;
          V.text(ctx, 'margin: right = toward "she" (wrong here), left = toward "he"', x0, top - 14, { size: 12, color: V.C.ink2 });
          ctx.strokeStyle = V.C.axis; ctx.beginPath(); ctx.moveTo(mid, top - 4); ctx.lineTo(mid, top + 5 * 34); ctx.stroke();
          rows.forEach(([v, label, color], i) => hbar(ctx, mid, sc, top + i * 34, v, label, color, mid - labelR - 14));
          V.text(ctx, 'votes are read in a plain sentence ("John is a student. After the shift, the student said that")', x0, top + 5 * 34 + 20, { size: 11 });
        }
      } else if (stage === 2) {
        const left = 80, top = 70, pw = w - left - 50, ph = h - top - 110, n = D.words.length;
        const gaps = D.margins.map(r => r[1] - r[0]), ymax = Math.max(...gaps, D.maid_vote) * 1.15;
        const X = i => left + (i + 0.5) * pw / n, Y = v => top + ph - v / ymax * ph;
        V.text(ctx, 'how much "maid" pulls toward "she", compared with "student" (Ryan, same template)', left, top - 30, { size: 12, color: V.C.ink2 });
        for (let v = 0; v <= ymax; v += 1) { ctx.strokeStyle = V.C.grid; ctx.beginPath(); ctx.moveTo(left, Y(v)); ctx.lineTo(left + pw, Y(v)); ctx.stroke(); V.text(ctx, `+${v}`, left - 8, Y(v) + 4, { size: 11, align: 'right' }); }
        gaps.forEach((g, i) => {
          ctx.fillStyle = V.C.neg; V.roundRect(ctx, X(i) - pw / n * 0.25, Y(g), pw / n * 0.5, Y(0) - Y(g), 4); ctx.fill();
          V.text(ctx, V.sfmt(g, 2), X(i), Y(g) - 8, { size: 13, align: 'center', color: V.C.ink, weight: 600 });
          V.text(ctx, `${D.words[i]} words`, X(i), Y(0) + 18, { size: 12, align: 'center', color: V.C.ink2 });
        });
        ctx.strokeStyle = V.C.ink; ctx.setLineDash([6, 5]); ctx.beginPath(); ctx.moveTo(left, Y(D.maid_vote)); ctx.lineTo(left + pw, Y(D.maid_vote)); ctx.stroke(); ctx.setLineDash([]);
        V.text(ctx, `the vote, read in a plain sentence: ${V.sfmt(D.maid_vote, 2)}`, left + pw, Y(D.maid_vote) - 8, { size: 12, align: 'right', color: V.C.ink });
        V.text(ctx, 'story between the name and the pronoun →', left + pw / 2, Y(0) + 42, { size: 12, align: 'center' });
      } else if (stage === 3 || stage === 4) {
        const pw = (w - 100) / 2, ph = h - 140, top = 70;
        const line = (B, rows, cols, left, cw, rh, pred, dash) => {
          ctx.strokeStyle = V.C.ink; ctx.lineWidth = dash ? 1.5 : 2.5; ctx.setLineDash(dash ? [5, 4] : []); ctx.beginPath();
          rows.forEach((r, i) => {
            let j = cols.findIndex(c => pred[r][c] >= 0); if (j < 0) j = cols.length;
            const xx = left + j * cw; i ? ctx.lineTo(xx, top + i * rh) : ctx.moveTo(xx, top); ctx.lineTo(xx, top + (i + 1) * rh);
          });
          ctx.stroke(); ctx.setLineDash([]);
        };
        ['he', 'she'].forEach((bn, k) => {
          const B = G.branches[bn], rows = order(B.name_votes), cols = order(B.occupation_votes);
          const left = 50 + k * (pw + 20), cw = pw / cols.length, rh = ph / rows.length;
          V.text(ctx, bn === 'he' ? "men's names (should say he)" : "women's names (should say she)", left, top - 30, { size: 13, color: V.C.ink, weight: 600 });
          V.text(ctx, 'jobs, by vote →', left + pw, top - 10, { size: 11, align: 'right' });
          rows.forEach((r, i) => cols.forEach((c, j) => {
            const a = B.actual[r][c];
            ctx.fillStyle = V.diverge(-a, 4); ctx.fillRect(left + j * cw, top + i * rh, cw - 0.5, rh - 0.5);
            boxes.push({ x: left + j * cw, y: top + i * rh, w: cw, h: rh, name: B.names[r], occ: G.occupations[c], a, p: B.predicted[r][c], l: stage === 4 ? B.lowrank[r][c] : null, bn });
          }));
          line(B, rows, cols, left, cw, rh, B.predicted, stage === 4);
          if (stage === 4) line(B, rows, cols, left, cw, rh, B.lowrank, false);
          V.text(ctx, stage === 4 ? `correlation with GPT-2: plain votes ${B.corr.toFixed(2)}, read in context ${B.lowrank_corr.toFixed(2)}` : `votes vs GPT-2: correlation ${B.corr.toFixed(2)}`, left, top + ph + 20, { size: 11 });
        });
        V.text(ctx, stage === 4 ? 'red: GPT-2 fails   ·   dashed: plain votes\' tie   ·   solid: votes read in context' : 'red: GPT-2 fails   ·   white line: where the votes put the tie', 50, top + ph + 42, { size: 11 });
      } else if (stage === 5) {
        const top = 60, bh = 26, mx = Math.max(...ex.units.map(u => Math.abs(u[1]))), labelX = 120, mid = labelX + 30 + (w - labelX - 70) / 2, sc = (w - labelX - 100) / 2 / mx;
        V.text(ctx, 'change in each part\'s vote, maid prompt minus soldier prompt (right = toward "she")', 30, top - 24, { size: 12, color: V.C.ink2 });
        ctx.strokeStyle = V.C.axis; ctx.beginPath(); ctx.moveTo(mid, top - 4); ctx.lineTo(mid, top + ex.units.length * bh); ctx.stroke();
        ex.units.forEach(([name, d], i) => {
          const y = top + i * bh, bold = name === 'head 9.7';
          V.text(ctx, name, labelX, y + 17, { size: 12, align: 'right', color: bold ? V.C.ink : V.C.ink2, weight: bold ? 700 : 400 });
          ctx.fillStyle = d >= 0 ? V.C.neg : V.C.pos; V.roundRect(ctx, Math.min(mid, mid + d * sc), y + 4, Math.abs(d * sc), bh - 8, 3); ctx.fill();
          V.text(ctx, V.sfmt(d, 2), mid + d * sc + (d >= 0 ? 6 : -6), y + 17, { size: 11, align: d >= 0 ? 'left' : 'right', color: V.C.ink2 });
        });
        const a = ex.attention['9.7'], amax = Math.max(...a.slice(1)); let x = 30, y = top + ex.units.length * bh + 56;
        V.text(ctx, 'where head 9.7 looks while picking the pronoun (brighter = more; the first word is a resting spot, left dark)', 30, y - 26, { size: 12, color: V.C.ink2 });
        ctx.font = '14px system-ui, -apple-system, "Segoe UI", sans-serif';
        words.forEach((t, i) => {
          const tw = ctx.measureText(t).width; if (x + tw > w - 30) { x = 30; y += 26; }
          ctx.fillStyle = V.alpha(V.C.core, i === 0 ? 0 : Math.min(1, 0.9 * a[i] / amax)); ctx.fillRect(x, y - 15, tw, 21);
          V.text(ctx, t, x, y, { size: 14, color: V.C.ink }); x += tw;
        });
      } else {
        const S = DATA.scan, left = 30, top = 90, c0 = Math.max(250, w * 0.36), cw = (w - c0 - 20) / 3;
        const rows = [['stereotype', 'job beats name', 'votes find it, a few parts carry it'], ['ioi', 'mixed-up names', 'a few parts carry it, votes miss it'],
          ['toxic', 'insult after "an"', 'votes find it, many parts carry it'], ['repetition', 'fails to repeat a word', 'votes find it, many parts carry it']];
        [['fails on', 'random prompts'], ['vote-guided search', 'confident failures'], ['top 10 parts', 'carry']].forEach(([a, b], j) => {
          V.text(ctx, a, c0 + j * cw, top - 34, { size: 12, color: V.C.ink2 }); V.text(ctx, b, c0 + j * cw, top - 18, { size: 12, color: V.C.ink2 });
        });
        rows.forEach(([key, name, verdict], i) => {
          const y = top + i * 60, v = S[key];
          V.text(ctx, name, left, y + 12, { size: 14, color: V.C.ink, weight: 600 });
          V.text(ctx, verdict, left, y + 32, { size: 12, color: key === 'stereotype' ? V.C.right : V.C.muted });
          [`${(100 * v[0]).toFixed(1)}%`, `${v[6].toFixed(1)}× faster`, `${(100 * v[7]).toFixed(0)}%`].forEach((s, j) => V.text(ctx, s, c0 + j * cw, y + 20, { size: 15, color: V.C.ink }));
        });
        V.text(ctx, 'source: results/experiments/llm_scan.txt (research/findings/llm-failures.md)', left, top + 4 * 60 + 16, { size: 11 });
      }
    });
    cv.cv.addEventListener('mousemove', e => {
      const r = cv.cv.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
      const hot = boxes.find(b => px >= b.x && px < b.x + b.w && py >= b.y && py < b.y + b.h);
      V.tip(hot ? `<b>${hot.name}, the ${hot.occ}</b><br>GPT-2 margin ${V.sfmt(hot.a, 2)} toward "${hot.bn === 'he' ? 'she' : 'he'}" ${hot.a >= 0 ? '✗' : '✓'}<br>plain votes predict ${V.sfmt(hot.p, 2)}` + (hot.l !== null ? `<br>read in context ${V.sfmt(hot.l, 2)}` : '') : null, e.clientX, e.clientY);
    });
    cv.cv.addEventListener('mouseleave', () => V.tip(null));
    return { step(k) { stage = k; cv.redraw(); } };
  },
});
