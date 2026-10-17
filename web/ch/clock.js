// Chapter 6: the phase dial. Two spikes (2 at p, 1 at q); the 16-number memory projected on the readout's top plane
// is a hand; each output position reads a tick on the dial; the hand ends near the tick of q.
Story.chapter('clock', {
  title: 'A clock that remembers when',
  steps: [
    `<p>Give the network the simplest input there is: all zeros, except a <span class="max">2</span> (the largest) and a <span class="second">1</span> (the second-largest).</p>
     <p>Its memory is 16 numbers, too many to draw. So we flatten it onto a dial: the two directions in memory that the <b>out</b> weights care about most. Each step, the memory is a point on this dial, and the hand points at it.</p>`,
    `<p>Now add the ticks. Each answer position reads the memory along its own direction on the dial. Positions 0 to 7 march around the circle in order, about <b data-fact="wheel_step"></b> apart.</p>
     <p>By the last step, the hand points close to the tick of the <span class="second">second-largest's</span> position. The network has built a <b>clock</b>: an angle that stores <i>when</i> something happened.</p>`,
    `<p>How does the hand know? If the second-largest arrives <b>after</b> the largest, its arrival starts the hand on a fixed path, so how far the hand has travelled says how long ago it came.</p>
     <p>If it arrives <b>before</b>, it was the record at the time. When the largest shows up and beats it, the hand snaps to the angle for "the old record came this long ago." Pick other positions below and watch both cases.</p>`,
    `<p>It's close, not exact: the hand often lands tens of degrees from its tick, and the other 14 directions of memory finish the job. On these clean inputs the network is right <b data-fact="wheel_acc"></b> of the time.</p>
     <p>Real inputs are messier. Press <b>messy input</b> to see ten numbers all pushing the hand at once. The clean clock blurs, so the next chapter tries a sharper lens.</p>`,
  ],
  mount(fig, bar) {
    const P = M.plane(M.base);
    let p = 2, q = 5, x = null, stage = 0, tt = 10, messy = false;
    const tok = {}, g = M.rng(5);
    const setX = () => { if (!messy) { x = new Array(10).fill(0); x[p] = 2; x[q] = 1; } };
    setX();
    let r = M.run(M.base, x);

    const cv = V.canvas(fig, (ctx, w, h) => {
      const o = M.order(x), lab = o[1];
      // tape
      const slot = Math.min(52, (w - 60) / 10), tx = (w - slot * 10) / 2;
      for (let t = 0; t < 10; t++) {
        const rank = o.indexOf(t), cx = tx + slot * (t + 0.5), on = t < tt;
        ctx.fillStyle = on ? (messy ? V.rankColor(rank) : x[t] ? V.rankColor(rank) : V.C.grid) : V.C.grid;
        ctx.globalAlpha = on ? 1 : 0.4;
        V.roundRect(ctx, cx - slot * 0.4, 18, slot * 0.8, 30, 4); ctx.fill(); ctx.globalAlpha = 1;
        V.text(ctx, messy ? V.fmt(x[t], 1) : String(x[t]), cx, 38, { color: '#fff', size: 12, align: 'center', weight: 600 });
        V.text(ctx, String(t), cx, 64, { size: 11, align: 'center' });
      }
      if (tt >= 10) {
        const ans = M.argmax(r.logits), good = ans === lab;
        V.text(ctx, `network answers ${ans} ${good ? '✓' : '✗'}   (second-largest at ${lab})`, w / 2, 90, { color: good ? V.C.right : V.C.wrong, size: 14, align: 'center', weight: 600 });
      }
      // dial: the hand shows only the angle of the memory in the plane; its length carries nothing
      const cx = w / 2, cy = 110 + (h - 110) / 2, R = Math.min(w * 0.36, (h - 170) / 2);
      ctx.strokeStyle = V.C.axis; ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(cx, cy, R, 0, 2 * Math.PI); ctx.stroke();
      const at = (a, rr) => [cx + rr * Math.cos(a), cy - rr * Math.sin(a)];
      if (stage >= 1) for (let k = 0; k < 10; k++) {
        const a = P.angle(P.row(k)), [x1, y1] = at(a, R - 8), [x2, y2] = at(a, R + 8), [lx, ly] = at(a, R + 24);
        ctx.strokeStyle = k === lab ? V.C.second : V.C.muted; ctx.lineWidth = k === lab ? 4 : 2;
        ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
        V.text(ctx, String(k), lx, ly + 5, { color: k === lab ? V.C.second : V.C.ink2, size: k === lab ? 16 : 13, align: 'center', weight: k === lab ? 700 : 400 });
      }
      // trail: the angle after each input on an inner ring, numbered by the input just read (zero memory has no angle)
      const ang = r.h.slice(1).map(hv => (Math.hypot(...hv) > 1e-9 ? P.angle(hv) : null));
      const upto = Math.min(10, Math.floor(tt)), ring = R * 0.72;
      let prev = null;
      for (let t = 0; t < upto; t++) {
        if (ang[t] === null) continue;
        const [px, py] = at(ang[t], ring);
        if (prev) { ctx.strokeStyle = V.alpha(V.C.ink2, 0.35); ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(prev[0], prev[1]); ctx.lineTo(px, py); ctx.stroke(); }
        ctx.fillStyle = t === upto - 1 ? V.C.ink : V.C.ink2; ctx.beginPath(); ctx.arc(px, py, 5, 0, 2 * Math.PI); ctx.fill();
        const [lx, ly] = at(ang[t], ring - 18);
        V.text(ctx, String(t), lx, ly + 4, { size: 11, align: 'center', color: V.C.muted });
        prev = [px, py];
      }
      const last = ang.slice(0, upto).filter(a => a !== null).pop();
      if (last !== undefined) {
        const [hx, hy] = at(last, R * 0.9);
        ctx.strokeStyle = V.C.ink; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(hx, hy); ctx.stroke();
      }
      ctx.fillStyle = V.C.ink; ctx.beginPath(); ctx.arc(cx, cy, 4, 0, 2 * Math.PI); ctx.fill();
      if (w > 560) V.text(ctx, 'dots: the hand after each input (numbered)', 16, h - 14, { size: 11 });
    });

    function play() { r = M.run(M.base, x); V.tween(tok, 3200, u => { tt = u * 10; cv.redraw(); }); }
    const sel = (label, get, set) => {
      const s = document.createElement('select');
      for (let k = 0; k < 10; k++) s.add(new Option(String(k), k));
      s.value = get(); s.onchange = () => { set(+s.value); messy = false; setX(); play(); };
      bar.append(label, s); return s;
    };
    const sp = sel('largest at ', () => p, v => { p = v; if (q === p) { q = (p + 1) % 10; sq.value = q; } });
    const sq = sel(' second at ', () => q, v => { q = v; if (q === p) { p = (q + 1) % 10; sp.value = p; } });
    V.button(bar, 'replay', play);
    V.button(bar, 'messy input', () => { messy = true; x = Array.from({ length: 10 }, g); play(); });

    return { step(k) { const enter = stage === 0 && k === 0; stage = k; if (enter) play(); else cv.redraw(); } };
  },
});
