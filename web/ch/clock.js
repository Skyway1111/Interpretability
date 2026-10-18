// Chapter 6: the clock. Two spikes (2 at p, 1 at q); the 16-number memory projected on the readout's top plane is a
// hand; each answer position reads along its own direction, a tick on the rim; the bar on each tick is that position's
// actual score from all 16 cells, so the winner is always visible even when the flattened hand lands between ticks.
Story.chapter('clock', {
  title: 'A clock that remembers when',
  hint: { text: 'Choose where the two numbers land', icon: 'controls', from: 2 },
  steps: [
    `<p>Give the network the simplest input there is: all zeros, except a <span class="max">2</span> (the largest) and a <span class="second">1</span> (the second-largest).</p>
     <p>Its memory is 16 numbers, too many to draw. So we flatten it onto a dial: the two directions in memory that the <b>output weights</b> care about most. After each input, the memory is a point on this dial, and the hand points at it.</p>`,
    `<p>Now the ticks. Each answer position reads the memory along its own direction, drawn as a tick on the rim, and positions 0 to 7 march around the dial in order, about <b data-fact="wheel_step"></b> apart.</p>
     <p>The bar on each tick is that position's full <b>score</b>, from all 16 cells. The tallest bar is the answer. By the last step the hand points close to the tick of the <span class="second">second-largest's</span> position, and that tick's bar is tallest. The network has built a <b>clock</b>: an angle that stores <i>when</i> something happened.</p>`,
    `<p>How does the hand know? If the second-largest arrives <b>after</b> the largest, its arrival starts the hand on a fixed path, so how far the hand has travelled says how long ago it came.</p>
     <p>If it arrives <b>before</b>, it was the record at the time. When the largest shows up and beats it, the hand snaps to the angle for "the old record came this long ago." Pick other positions below and watch both cases.</p>`,
    `<p>It's close, not exact: the flattened hand often lands tens of degrees from its tick, and the other 14 directions of memory finish the job. That is why the bars, not the hand, name the answer. On these clean inputs the network is right <b data-fact="wheel_acc"></b> of the time.</p>
     <p>Real inputs are messier. Press <b>random input</b> to see ten numbers all pushing the hand at once. The clean clock blurs, so the next chapter tries a sharper lens.</p>`,
  ],
  mount(fig, bar) {
    const P = M.plane(M.base);
    let p = 2, q = 5, x = null, stage = 0, tt = 10, messy = false;
    const tok = {}, g = M.rng(5);
    const setX = () => { if (!messy) { x = new Array(10).fill(0); x[p] = 2; x[q] = 1; } };
    setX();
    let r = M.run(M.base, x);

    const cv = V.canvas(fig, (ctx, w, h) => {
      const o = M.order(x), lab = o[1], step = Math.min(10, Math.floor(tt));
      // the input tape
      const slot = Math.min(52, (w - 60) / 10), tx = (w - slot * 10) / 2;
      V.text(ctx, 'The ten inputs', tx, 16, { size: 12, color: V.C.ink2 });
      for (let t = 0; t < 10; t++) {
        const rank = o.indexOf(t), cx = tx + slot * (t + 0.5), on = t < tt, now = t === step - 1 && tt < 10;
        ctx.fillStyle = on ? (x[t] || messy ? V.rankColor(rank) : V.C.axis) : V.C.grid;
        ctx.globalAlpha = on ? 1 : 0.5;
        V.roundRect(ctx, cx - slot * 0.4, 24, slot * 0.8, 30, 5); ctx.fill(); ctx.globalAlpha = 1;
        if (now) { ctx.strokeStyle = V.C.ink; ctx.lineWidth = 2; ctx.strokeRect(cx - slot * 0.4, 24, slot * 0.8, 30); }
        V.text(ctx, messy ? V.fmt(x[t], 1) : String(x[t]), cx, 39, { color: '#fff', size: 12, align: 'center', base: 'middle', weight: 600 });
        V.text(ctx, V.xi(t), cx, 70, { size: 11.5, align: 'center', color: V.C.ink2 });
      }
      const ans = M.argmax(r.logits), good = ans === lab;
      if (tt >= 10) V.chip(ctx, `Network says position ${ans} ${good ? '✓' : '✗'}   second-largest at ${lab}`, w / 2, 100, { color: good ? V.C.right : V.C.wrong, align: 'center' });
      else V.text(ctx, step ? `Step ${step} of 10: ${V.xi(step - 1)} has arrived` : 'Before the first input', w / 2, 100, { size: 13, align: 'center', color: V.C.ink2, base: 'middle' });
      // the dial
      const cx = w / 2, cy = 122 + (h - 122 - 44) / 2, R = Math.min(w * 0.3, (h - 122 - 44) / 3.3);
      const at = (a, rr) => [cx + rr * Math.cos(a), cy - rr * Math.sin(a)];
      ctx.strokeStyle = V.C.axis; ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(cx, cy, R, 0, 2 * Math.PI); ctx.stroke();
      const hv = r.h[step], L = step > 0 ? M.readout(M.base, hv) : new Float64Array(10), lmax = Math.max(1e-9, ...Array.from(L, Math.abs)), barMax = R * 0.42;
      if (stage >= 1) for (let k = 0; k < 10; k++) {
        const a = P.angle(P.row(k)), win = tt >= 10 && k === ans, isLab = k === lab;
        const col = win ? (good ? V.C.right : V.C.wrong) : isLab && tt >= 10 ? V.C.second : V.C.muted;
        // the tick, and the score as a bar along it: outward for a positive score, inward for a negative one
        const [x1, y1] = at(a, R - 6), [x2, y2] = at(a, R + 6);
        ctx.strokeStyle = col; ctx.lineWidth = win || isLab ? 3 : 2; ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
        if (step > 0) {
          const len = (L[k] / lmax) * barMax, [bx0, by0] = at(a, R + (len >= 0 ? 6 : 0)), [bx1, by1] = at(a, R + 6 + len);
          ctx.strokeStyle = len >= 0 ? V.alpha(col, win ? 1 : 0.55) : V.alpha(V.C.neg, 0.35); ctx.lineWidth = win ? 9 : 6; ctx.lineCap = 'round';
          ctx.beginPath(); ctx.moveTo(bx0, by0); ctx.lineTo(bx1, by1); ctx.stroke(); ctx.lineCap = 'butt';
        }
        const [lx, ly] = at(a, R + 12 + barMax + 14);
        V.text(ctx, String(k), lx, ly, { color: win || isLab ? col : V.C.ink2, size: win || isLab ? 16 : 13, align: 'center', base: 'middle', weight: win || isLab ? 700 : 400 });
      }
      // the hand's path so far, on an inner ring, and the hand
      const ang = r.h.slice(1).map(v => (Math.hypot(...v) > 1e-9 ? P.angle(v) : null));
      const ring = R * 0.6;
      let prev = null;
      for (let t = 0; t < step; t++) {
        if (ang[t] === null) continue;
        const [px, py] = at(ang[t], ring);
        if (prev) { ctx.strokeStyle = V.alpha(V.C.ink2, 0.3); ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(prev[0], prev[1]); ctx.lineTo(px, py); ctx.stroke(); }
        ctx.fillStyle = V.alpha(V.C.ink2, 0.6); ctx.beginPath(); ctx.arc(px, py, 2.5, 0, 2 * Math.PI); ctx.fill();
        prev = [px, py];
      }
      const last = ang.slice(0, step).filter(a => a !== null).pop();
      if (last !== undefined) {
        const [hx, hy] = at(last, R * 0.86);
        ctx.strokeStyle = V.C.ink; ctx.fillStyle = V.C.ink; ctx.lineWidth = 3; V.arrow(ctx, cx, cy, hx, hy, 11);
      }
      ctx.fillStyle = V.C.ink; ctx.beginPath(); ctx.arc(cx, cy, 4, 0, 2 * Math.PI); ctx.fill();
      if (h < 520) return;  // a phone's short figure: the dial alone
      if (stage >= 1) {
        V.text(ctx, 'Rim: the ten answer positions, each with its score', 16, h - 32, { size: 11.5 });
        V.text(ctx, 'Inside: where the hand has pointed after each input', 16, h - 14, { size: 11.5 });
      } else V.text(ctx, 'Inside: where the hand has pointed after each input', 16, h - 14, { size: 11.5 });
    });

    function play() { r = M.run(M.base, x); V.tween(tok, 3200, u => { tt = u * 10; cv.redraw(); }); }
    const opts = Array.from({ length: 10 }, (_, k) => [k, String(k)]);
    const sp = V.select(bar, 'Largest at', opts, p, v => { p = +v; if (q === p) { q = (p + 1) % 10; sq.value = q; } messy = false; setX(); play(); });
    const sq = V.select(bar, 'second at', opts, q, v => { q = +v; if (q === p) { p = (q + 1) % 10; sp.value = p; } messy = false; setX(); play(); });
    V.button(bar, 'Replay', play);
    V.button(bar, 'Random input', () => { messy = true; x = Array.from({ length: 10 }, g); play(); });

    return { step(k) { const enter = stage === 0 && k === 0; stage = k; if (enter) play(); else cv.redraw(); } };
  },
});
