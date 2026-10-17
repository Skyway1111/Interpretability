// Chapter 12: the limit. The clip pattern (which cells are switched on at each step) of a near-tie input against its
// reference route, and the cascade one early sign flip sets off (research/findings/circuit.md, the cascade near a tie).
(function () {
  const ndtr = x => { const z = Math.abs(x) / Math.SQRT2, t = 1 / (1 + 0.3275911 * z); const e = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-z * z); return 0.5 * (1 + (x < 0 ? -e : e)); };
  const ndtri = p => { let lo = -8, hi = 8; for (let i = 0; i < 60; i++) { const m = (lo + hi) / 2; if (ndtr(m) < p) lo = m; else hi = m; } return (lo + hi) / 2; };
  // Same top three; the seven lower inputs, in position order, at evenly spaced quantiles of the law below the 3rd.
  function reference(x) { const o = M.order(x), T = x[o[2]], r = x.slice(); o.slice(3).sort((a, b) => a - b).forEach((t, j) => { r[t] = ndtri(ndtr(T) * (j + 0.5) / 7); }); return r; }
  const gates = x => M.run(M.base, x).pre.map(z => Array.from(z, v => v > 0));

  Story.chapter('limits', {
    title: 'What we can\'t explain yet',
    steps: [
      `<p>We can say what every cell does. Can we say, for any single input, <i>why</i> the network answers what it does?</p>
       <p>Mostly. The grid shows which cells are switched on (not clipped) at each step. Fix one pattern of clips for each placement of the largest and second-largest numbers, and the network becomes simple arithmetic that matches it on <b data-fact="route_agree"></b> of inputs. Near ties, where the mistakes are, that drops to <b data-fact="route_near"></b>. Outlined squares are clips that differ from that fixed pattern.</p>`,
      `<p>Near a tie, small things decide. Flip just the sign of the first number. Before anything else has arrived the memory is empty, so that one sign decides every clip of the first step.</p>
       <p>Then the change spreads: different clips change the memory, which changes later clips, step after step. Outlined squares are clips the flip changed. This chain reaction is the <b>cascade</b>.</p>`,
      `<p>Across near-tie inputs, the first number's sign flips every first-step clip on <b data-fact="sign_share"></b> of them, and then about <b data-fact="sign_with"></b> later clips change, against <b data-fact="sign_without"></b> without it.</p>
       <p>And there is no short list of what matters. The most common <b data-fact="cascade_sets50"></b> patterns of first-step flips cover half the near-tie inputs. Covering nine in ten takes <b data-fact="cascade_sets90"></b>.</p>`,
      `<p>That is the honest state of things. Every part has a job. The decision has a shape: a record, comparators, a clock, a tug-of-war. The failures have causes: ties, and a shortcut. But predicting one near-tie decision still means running the cascade, clip by clip, which is almost the same as running the network.</p>
       <p>The researchers who posted this network argue that the same wall stands in large language models, only vastly bigger. So the last question is what carries over.</p>`,
    ],
    mount(fig, bar) {
      let x = [0.31, -1.2, 1.54, 0.1, -0.4, 1.05, -0.9, 1.02, -0.1, 0.4], stage = 0;
      const g = M.rng(51);
      const cv = V.canvas(fig, (ctx, w, h) => {
        const G = gates(x), other = stage >= 1 ? gates(x.map((v, t) => (t === 0 ? -v : v))) : gates(reference(x));
        const left = 80, top = 70, s = Math.min((w - left - 40) / 10, (h - top - 90) / 16);
        V.text(ctx, stage >= 1 ? `outlined: clips changed by flipping x0 from ${V.fmt(x[0])} to ${V.fmt(-x[0])}` : 'outlined: clips that differ from the fixed pattern', left, top - 34, { size: 12, color: V.C.ink2 });
        for (let t = 0; t < 10; t++) V.text(ctx, `step ${t + 1}`, left + t * s + s / 2, top - 10, { size: 10, align: 'center' });
        let diff = 0;
        for (let i = 0; i < 16; i++) {
          V.text(ctx, `cell ${i}`, left - 8, top + i * s + s / 2 + 4, { size: 11, align: 'right', color: V.CORE.includes(i) ? V.C.core : V.C.place });
          for (let t = 0; t < 10; t++) {
            ctx.fillStyle = G[t][i] ? V.alpha(V.cellColor(i), 0.75) : V.C.surface2;
            ctx.fillRect(left + t * s + 2, top + i * s + 2, s - 4, s - 4);
            if (G[t][i] !== other[t][i]) { diff++; ctx.strokeStyle = V.C.ink; ctx.lineWidth = 2; ctx.strokeRect(left + t * s + 1, top + i * s + 1, s - 2, s - 2); }
          }
        }
        const o = M.order(x), ans = M.argmax(M.run(M.base, x).logits);
        V.text(ctx, `${diff} of 160 clips differ   ·   second-largest ${V.fmt(x[o[1]])} at ${o[1]}, third ${V.fmt(x[o[2]])} at ${o[2]}   ·   network answers ${ans} ${ans === o[1] ? '✓' : '✗'}`, left, top + 16 * s + 28, { size: 12, color: V.C.ink2 });
      });
      V.button(bar, 'new near-tie input', () => {
        x = Array.from({ length: 10 }, g); const o = M.order(x); x[o[2]] = x[o[1]] - 0.02; cv.redraw();
      });
      return { step(k) { stage = k; cv.redraw(); } };
    },
  });

  // The cheat sheet: every cell's job. Place cells are described by their impulse responses: a single 1 at position p
  // leaves the memory each cell holds at the end, computed from the weights.
  Story.chapter('sandbox', {
    title: 'The whole machine on one card',
    steps: [
      `<p>Here is everything on one card. Six core cells keep the books: the record, the jump past it, and four comparators measuring how far a new number lands below a record.</p>
       <p>The other ten are <b>timers</b>. Feed the network a single 1 at one position and see what each cell holds at the end: each one lights up for its own range of positions. Together they remember <i>when</i> the big numbers arrived, which is what the clock reads.</p>`,
      `<p>Want to poke at it yourself? <a href="explorer/index.html">The explorer</a> lets you click any cell or weight, edit any input, and see the cascade behind any answer.</p>
       <p>Every number on this page was computed from the 432 weights in your browser, or quoted from an experiment you can rerun.</p>`,
    ],
    mount(fig) {
      const ROLE = { 2: 'the record so far', 4: 'the jump past the record', 7: 'how far below the record', 6: 'below the record from two steps back', 1: 'below the record from three steps back', 8: 'below the second-best so far' };
      const imp = Array.from({ length: 10 }, (_, p) => { const x = new Array(10).fill(0); x[p] = 1; return M.run(M.base, x).h[10]; });
      const cv = V.canvas(fig, (ctx, w, h) => {
        const left = 30, top = 40, rh = Math.min(36, (h - top - 30) / 16), gx = w * 0.55, cw = Math.min(28, (w - gx - 30) / 10);
        V.text(ctx, 'cell', left, top - 14, { size: 12, color: V.C.ink2 });
        V.text(ctx, 'what it holds after a single 1 at position …', gx, top - 14, { size: 12, color: V.C.ink2 });
        for (let p = 0; p < 10; p++) V.text(ctx, String(p), gx + p * cw + cw / 2, top + 2, { size: 10, align: 'center' });
        [2, 4, 7, 6, 1, 8, 0, 3, 5, 9, 10, 11, 12, 13, 14, 15].forEach((i, row) => {
          const y = top + 12 + row * rh, col = V.cellColor(i), resp = imp.map(hv => hv[i]), mx = Math.max(...resp);
          V.text(ctx, `cell ${i}`, left, y + rh / 2 + 4, { size: 13, color: col, weight: 600 });
          let desc = ROLE[i];
          if (!desc) {
            // positions within 80% of the peak, consecutive runs joined: "0–2, 7"
            const on = resp.map((v, p) => (mx > 0 && v >= 0.8 * mx ? p : -1)).filter(p => p >= 0), runs = [];
            on.forEach(p => (runs.length && runs[runs.length - 1][1] === p - 1 ? (runs[runs.length - 1][1] = p) : runs.push([p, p])));
            desc = runs.length ? `timer: strongest for a 1 at position ${runs.map(([a, b]) => (a === b ? a : `${a}–${b}`)).join(', ')}` : 'timer: silent on a single 1';
          }
          V.text(ctx, desc, left + 70, y + rh / 2 + 4, { size: 13, color: V.C.ink2 });
          resp.forEach((v, p) => { ctx.fillStyle = mx > 0 ? V.alpha(col, 0.15 + 0.85 * Math.max(0, v) / mx) : V.C.surface2; ctx.fillRect(gx + p * cw + 1, y + 2, cw - 2, rh - 4); });
        });
      });
      return { step() { cv.redraw(); } };
    },
  });
})();
