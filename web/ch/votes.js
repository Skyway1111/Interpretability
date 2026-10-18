// Chapter 7: votes. The final memory is exactly the sum of one piece per input; read out, each input votes for each
// position. The margin between the answer and the third-largest's position splits among the top three, differently
// on every input; on average it is a tug-of-war between the 2nd and the 3rd (results/experiments/margin_by_rank.txt).
Story.chapter('votes', {
  title: 'Ten waves that add up',
  hint: { text: 'Push the third-largest up with the slider', icon: 'controls', from: 3 },
  steps: [
    `<p>Here's a sharper lens. After the last step, the memory is <b>exactly</b> the sum of ten pieces, one left behind by each input, like a sea surface that is the sum of ten waves. Read each piece out through the output weights and you get each input's <b>votes</b> for each answer position.</p>
     <p>Rows are inputs, columns are answer positions; blue is a vote for, red a vote against.</p>`,
    `<p>Now look at one race: the right answer against the <span class="third">third-largest's</span> position, where most of the network's mistakes point. The right answer's score minus its rival's is the <b>margin</b>: positive means the network is right, and the bigger it is, the more sure it is.</p>
     <p>Each bar is one input's pull on that margin. Nearly all the pull comes from the three largest numbers, and how they split it changes from input to input: deal a few and watch.</p>`,
    `<p>Average the pulls over many random inputs, per unit of each number, and a rule appears:</p>
     <p class="mono"><span data-fact="coef_S"></span> × <span class="second">second</span> <span data-fact="coef_T"></span> × <span class="third">third</span> <span data-fact="coef_M"></span> × <span class="max">largest</span></p>
     <p>The second and third pull almost equally hard in opposite directions: a <b>tug-of-war</b>. The whiskers show how far single inputs stray from the average, and it's a long way. The average is the rule; each input's own route through the clips sets the details.</p>`,
    `<p>Use the slider to push the third-largest up toward the second-largest. However the pulls split, the margin has to shrink to nothing as they meet, and somewhere just before they meet, the answer flips.</p>
     <details><summary>Why the split changes</summary>The votes add up to the scores exactly. But each input's piece depends on which cells were clipped to zero along the way, and that depends on all the other inputs. Near a tie, those details decide the answer.</details>`,
  ],
  mount(fig, bar) {
    let x0 = [0.31, -1.2, 1.54, 0.1, -0.4, 1.05, -0.9, 0.66, -0.1, 0.4], x = x0.slice(), stage = 0, u = 0;
    const g = M.rng(13);
    let avg = null;
    function average() {
      const n = 2000, X = M.bank(n, 17), sum = new Float64Array(10), sq = new Float64Array(10);
      for (let s = 0; s < n; s++) {
        const xi = X.subarray(s * 10, s * 10 + 10), o = M.order(xi), Vt = M.votes(M.base, xi).votes;
        o.forEach((t, rank) => { const c = (Vt[t][o[1]] - Vt[t][o[2]]) / xi[t]; sum[rank] += c; sq[rank] += c * c; });
      }
      return Array.from(sum, (s, k) => ({ mean: s / n, sd: Math.sqrt(Math.max(0, sq[k] / n - (s / n) ** 2)) }));
    }
    const cv = V.canvas(fig, (ctx, w, h) => {
      const r = M.run(M.base, x), V10 = M.votes(M.base, x, r).votes, o = M.order(x), lab = o[1], rival = o[2];
      const hx = 64, hy = 78, hw = (stage >= 1 ? w * 0.48 : w) - 104;
      if (stage < 2) {
        const s = Math.min(hw / 10, (h - 150) / 10), vmax = Math.max(...V10.flatMap(v => Array.from(v, Math.abs)));
        V.text(ctx, 'Each input\'s vote for each answer position', hx, hy - 36, { size: 12.5, color: V.C.ink2, weight: 600 });
        V.legend(ctx, hx, h - 26, [['vote for', V.C.pos], ['vote against', V.C.neg]]);
        for (let k = 0; k < 10; k++) V.text(ctx, String(k), hx + k * s + s / 2, hy - 10, { size: 11.5, align: 'center', color: k === lab ? V.C.second : k === rival && stage >= 1 ? V.C.third : V.C.muted, weight: k === lab ? 700 : 400 });
        V.text(ctx, 'position', hx + 10 * s + 8, hy - 10, { size: 11 });
        for (let t = 0; t < 10; t++) {
          V.text(ctx, V.xi(t), hx - 10, hy + t * s + s / 2, { size: 12, align: 'right', base: 'middle', color: V.rankColor(o.indexOf(t)) });
          for (let k = 0; k < 10; k++) { ctx.fillStyle = V.diverge(V10[t][k], vmax * 0.6); V.rect(ctx, hx + k * s + 1, hy + t * s + 1, s - 2, s - 2); }
        }
        if (stage >= 1) for (const k of [lab, rival]) { ctx.strokeStyle = k === lab ? V.C.second : V.C.third; ctx.lineWidth = 2; ctx.strokeRect(hx + k * s, hy, s, 10 * s); }
      } else {
        avg = avg || average();
        const names = ['1st', '2nd', '3rd', '4th', '5th', '6th', '7th', '8th', '9th', '10th'], bw = hw / 10, zero = hy + (h - hy - 90) / 2;
        const amax = Math.max(...avg.map(a => Math.abs(a.mean) + a.sd)), sc = (h - hy - 110) / 2 / amax;
        V.text(ctx, 'Average pull on the margin per unit of each number, by rank', hx, hy - 36, { size: 12.5, color: V.C.ink2, weight: 600 });
        V.text(ctx, '2,000 random inputs; whiskers span one standard deviation', hx, hy - 18, { size: 11.5 });
        ctx.strokeStyle = V.C.axis; ctx.lineWidth = 1; V.hline(ctx, hx, hx + hw, zero);
        avg.forEach((a, k) => {
          const cx = hx + bw * (k + 0.5);
          ctx.fillStyle = V.rankColor(k); V.bar(ctx, cx - bw * 0.3, zero, bw * 0.6, a.mean * sc, 3);
          ctx.strokeStyle = V.C.ink2; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(cx, zero - (a.mean + a.sd) * sc); ctx.lineTo(cx, zero - (a.mean - a.sd) * sc); ctx.stroke();
          if (Math.abs(a.mean) >= 0.5) V.text(ctx, V.sfmt(a.mean, 0), cx, a.mean >= 0 ? zero - (a.mean + a.sd) * sc - 6 : zero - (a.mean - a.sd) * sc + 16, { size: 11.5, align: 'center', color: V.C.ink2 });
          V.text(ctx, names[k], cx, h - 44, { size: 11, align: 'center', color: k < 3 ? V.rankColor(k) : V.C.muted, weight: k < 3 ? 600 : 400 });
        });
      }
      if (stage >= 1) {
        const bx = w * 0.52 + 74, bw = w * 0.48 - 118, mid = bx + bw / 2, contrib = V10.map(v => v[lab] - v[rival]);
        const cmax = Math.max(1, ...contrib.map(Math.abs)), bh = Math.min(26, (h - 170) / 10);
        V.text(ctx, `Each input's pull on the margin`, bx, hy - 36, { size: 12.5, color: V.C.ink2, weight: 600 });
        V.text(ctx, `score of ${lab} minus score of ${rival}`, bx, hy - 18, { size: 11.5 });
        ctx.strokeStyle = V.C.axis; ctx.lineWidth = 1; V.vline(ctx, mid, hy - 4, hy + 10 * bh * 1.25);
        contrib.forEach((c, t) => {
          const y = hy + t * bh * 1.25, len = (c / cmax) * bw / 2;
          V.text(ctx, V.xi(t), bx - 10, y + bh / 2, { size: 12, align: 'right', base: 'middle', color: V.rankColor(o.indexOf(t)) });
          ctx.fillStyle = V.rankColor(o.indexOf(t)); V.roundRect(ctx, Math.min(mid, mid + len), y + 2, Math.abs(len), bh - 4, 3); ctx.fill();
          if (Math.abs(c) >= 0.5) V.text(ctx, V.sfmt(c, 0), mid + len + (len >= 0 ? 6 : -6), y + bh / 2, { size: 11.5, align: len >= 0 ? 'left' : 'right', base: 'middle', color: V.C.ink2 });
        });
        const m = r.logits[lab] - r.logits[rival], ans = M.argmax(r.logits), good = ans === lab;
        V.chip(ctx, `Margin ${V.sfmt(m, 1)}: the network says ${ans} ${good ? '✓' : '✗'}`, bx, hy + 10 * bh * 1.25 + 30, { color: good ? V.C.right : V.C.wrong });
      }
    });
    const o0 = () => M.order(x0);
    const read = V.readout(bar);
    const apply = () => {
      const [, q, r3] = o0(); x = x0.slice(); x[r3] = V.lerp(x0[r3], x0[q] + 0.25, u);
      read.textContent = `third ${V.fmt(x[r3])}, second ${V.fmt(x0[q])}`; cv.redraw();
    };
    V.button(bar, 'Deal new numbers', () => { x0 = Array.from({ length: 10 }, g); u = 0; slider.value = 0; apply(); });
    const slider = V.slider(bar, 'Push the third up', { min: 0, max: 1, step: 0.002, value: 0, width: '12rem' }, v => { u = v; apply(); });
    bar.appendChild(read);
    apply();
    return { step(k) { stage = k; cv.redraw(); } };
  },
});
