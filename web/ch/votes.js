// Chapter 7: votes. The final memory is exactly the sum of one piece per input; read out, each input votes for each
// position. The gap between the answer and the third-largest's position splits among the top three, differently on
// every input; on average it is a tug-of-war between the 2nd and the 3rd (results/experiments/margin_by_rank.txt).
Story.chapter('votes', {
  title: 'Votes',
  steps: [
    `<p>Here's a sharper lens. After the last step, the memory is <b>exactly</b> the sum of ten pieces, one left behind by each input. Read each piece out through the <b>out</b> weights and you get each input's <b>votes</b> for each answer position.</p>
     <p>Rows are inputs, columns are answer positions; blue is a vote for, red a vote against.</p>`,
    `<p>Now look at one race: the right answer against the <span class="third">third-largest's</span> position, where most of the network's mistakes point. Each bar is one input's pull on the gap between those two scores. Bars to the right help the right answer.</p>
     <p>Nearly all the pull comes from the three largest numbers. How they split it changes from input to input: deal a few and watch.</p>`,
    `<p>Average the pulls over many random inputs, per unit of each number, and a rule appears:</p>
     <p class="mono"><span data-fact="coef_S"></span> × <span class="second">second</span> <span data-fact="coef_T"></span> × <span class="third">third</span> <span data-fact="coef_M"></span> × <span class="max">largest</span></p>
     <p>The second and third pull almost equally hard in opposite directions: a <b>tug-of-war</b>. The whiskers show how far single inputs stray from the average, and it's a long way. The average is the rule. Each input's own route through the clips sets the details.</p>`,
    `<p>Use the slider to push the third-largest up toward the second-largest. However the pulls split, the gap has to shrink to nothing as they meet, and somewhere just before they meet, the answer flips.</p>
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
      const hx = 60, hy = 70, hw = (stage >= 1 ? w * 0.48 : w) - 100;
      if (stage < 2) {
        const s = Math.min(hw / 10, (h - 130) / 10), vmax = Math.max(...V10.flatMap(v => Array.from(v, Math.abs)));
        V.text(ctx, 'answer position →', hx, hy - 30, { size: 12, color: V.C.ink2 });
        for (let k = 0; k < 10; k++) V.text(ctx, String(k), hx + k * s + s / 2, hy - 8, { size: 11, align: 'center', color: k === lab ? V.C.second : k === rival && stage >= 1 ? V.C.third : V.C.muted, weight: k === lab ? 700 : 400 });
        for (let t = 0; t < 10; t++) {
          V.text(ctx, `x${t}`, hx - 10, hy + t * s + s / 2 + 4, { size: 11, align: 'right', color: V.rankColor(o.indexOf(t)) });
          for (let k = 0; k < 10; k++) { ctx.fillStyle = V.diverge(V10[t][k], vmax * 0.6); ctx.fillRect(hx + k * s + 1, hy + t * s + 1, s - 2, s - 2); }
        }
        if (stage >= 1) for (const k of [lab, rival]) { ctx.strokeStyle = k === lab ? V.C.second : V.C.third; ctx.lineWidth = 2; ctx.strokeRect(hx + k * s, hy, s, 10 * s); }
      } else {
        avg = avg || average();
        const names = ['max', '2nd', '3rd', '4th', '5th', '6th', '7th', '8th', '9th', '10th'], bw = hw / 10, zero = hy + (h - hy - 80) / 2;
        const amax = Math.max(...avg.map(a => Math.abs(a.mean) + a.sd)), sc = (h - hy - 100) / 2 / amax;
        V.text(ctx, 'average pull per unit of each number, by rank (2,000 random inputs)', hx, hy - 30, { size: 12, color: V.C.ink2 });
        ctx.strokeStyle = V.C.axis; ctx.beginPath(); ctx.moveTo(hx, zero); ctx.lineTo(hx + hw, zero); ctx.stroke();
        avg.forEach((a, k) => {
          const cx = hx + bw * (k + 0.5), y = zero - a.mean * sc;
          ctx.fillStyle = V.rankColor(k); V.roundRect(ctx, cx - bw * 0.3, Math.min(y, zero), bw * 0.6, Math.abs(a.mean * sc), 3); ctx.fill();
          ctx.strokeStyle = V.C.ink2; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(cx, zero - (a.mean + a.sd) * sc); ctx.lineTo(cx, zero - (a.mean - a.sd) * sc); ctx.stroke();
          if (Math.abs(a.mean) >= 0.5) V.text(ctx, V.sfmt(a.mean, 0), cx, a.mean >= 0 ? zero - (a.mean + a.sd) * sc - 6 : zero - (a.mean - a.sd) * sc + 16, { size: 11, align: 'center', color: V.C.ink2 });
          V.text(ctx, names[k], cx, h - 40, { size: 10, align: 'center', color: k < 3 ? V.rankColor(k) : V.C.muted });
        });
      }
      if (stage >= 1) {
        const bx = w * 0.52 + 70, bw = w * 0.48 - 110, mid = bx + bw / 2, contrib = V10.map(v => v[lab] - v[rival]);
        const cmax = Math.max(1, ...contrib.map(Math.abs)), bh = Math.min(26, (h - 150) / 10);
        V.text(ctx, `this input's pulls on score(${lab}) − score(${rival})`, bx, hy - 30, { size: 12, color: V.C.ink2 });
        ctx.strokeStyle = V.C.axis; ctx.beginPath(); ctx.moveTo(mid, hy - 4); ctx.lineTo(mid, hy + 10 * bh * 1.25); ctx.stroke();
        contrib.forEach((c, t) => {
          const y = hy + t * bh * 1.25, len = (c / cmax) * bw / 2;
          V.text(ctx, `x${t}`, bx - 10, y + bh / 2 + 4, { size: 11, align: 'right', color: V.rankColor(o.indexOf(t)) });
          ctx.fillStyle = V.rankColor(o.indexOf(t)); V.roundRect(ctx, Math.min(mid, mid + len), y + 2, Math.abs(len), bh - 4, 3); ctx.fill();
          if (Math.abs(c) >= 0.5) V.text(ctx, V.sfmt(c, 0), mid + len + (len >= 0 ? 6 : -6), y + bh / 2 + 4, { size: 11, align: len >= 0 ? 'left' : 'right', color: V.C.ink2 });
        });
        const m = r.logits[lab] - r.logits[rival], ans = M.argmax(r.logits), good = ans === lab;
        V.text(ctx, `gap ${V.sfmt(m, 1)}; the network answers ${ans} ${good ? '✓' : '✗'}`, bx, hy + 10 * bh * 1.25 + 30, { size: 15, color: good ? V.C.right : V.C.wrong, weight: 600 });
      }
    });
    const o0 = () => M.order(x0);
    const slider = document.createElement('input');
    slider.type = 'range'; slider.min = 0; slider.max = 1; slider.step = 0.002; slider.value = 0; slider.style.width = '200px';
    const read = document.createElement('span'); read.className = 'readout';
    const apply = () => {
      const [, q, r3] = o0(); x = x0.slice(); x[r3] = V.lerp(x0[r3], x0[q] + 0.25, u);
      read.textContent = `third = ${V.fmt(x[r3])}, second = ${V.fmt(x0[q])}`; cv.redraw();
    };
    slider.oninput = () => { u = +slider.value; apply(); };
    V.button(bar, 'deal new numbers', () => { x0 = Array.from({ length: 10 }, g); u = 0; slider.value = 0; apply(); });
    bar.append('push the third up: ', slider, read);
    apply();
    return { step(k) { stage = k; cv.redraw(); } };
  },
});
