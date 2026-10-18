// The hero's sea: ten ordinary waves and their sum. Each wave has its own length, height and speed, and the speeds
// are whole numbers of cycles per period, so once a period every crest passes the same point at the same moment
// and the sum throws up a giant. That is the page's thesis drawn once, before any network: a rogue wave is ordinary
// parts lining up. Reduced motion shows the aligned moment still.
(function () {
  const T = 18;                                                     // seconds per alignment
  const WAVES = [[210, 5, 3], [260, 6, -2], [330, 7, 5], [400, 8, -4], [480, 9, 7], [560, 10, 2], [660, 11, -6], [760, 12, 4], [880, 13, -3], [1040, 14, 5]];  // length, height, cycles per period
  const sea = document.getElementById('sea');
  if (!sea) return;
  let t = 0, visible = true;
  const cv = V.canvas(sea, (ctx, w, h) => {
    const vh = Math.min(h, innerHeight / V.S), y0 = vh * 0.27, xs = w * 0.6, step = 2;  // the hero can outgrow the viewport on a phone; the sea stays in the first screen
    const sum = x => WAVES.reduce((s, [L, a, n]) => s + a * Math.cos(2 * Math.PI * ((x - xs) / L - n * t / T)), 0);
    // the water under the sum
    const g = ctx.createLinearGradient(0, y0 - 40, 0, y0 + 260);
    g.addColorStop(0, V.alpha(V.C.pos, 0.16)); g.addColorStop(1, V.alpha(V.C.pos, 0));
    ctx.fillStyle = g; ctx.beginPath(); ctx.moveTo(0, h);
    for (let x = 0; x <= w + step; x += step) ctx.lineTo(x, y0 - sum(x));
    ctx.lineTo(w, h); ctx.closePath(); ctx.fill();
    // the ten, faint
    ctx.lineWidth = 1; ctx.strokeStyle = V.alpha(V.C.ink2, 0.16);
    for (const [L, a, n] of WAVES) {
      ctx.beginPath();
      for (let x = 0; x <= w + step; x += step) { const y = y0 - a * Math.cos(2 * Math.PI * ((x - xs) / L - n * t / T)); x ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
      ctx.stroke();
    }
    // their sum
    ctx.lineWidth = 2; ctx.strokeStyle = V.C.ink; ctx.beginPath();
    for (let x = 0; x <= w + step; x += step) { const y = y0 - sum(x); x ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
    ctx.stroke();
    if (w > 700) {
      V.text(ctx, 'Ten ordinary waves', 28, y0 + 34, { size: 12 });
      V.text(ctx, 'Their sum', 28, y0 - sum(28) - 12, { size: 12, color: V.C.ink2 });
    }
    // the moment they line up
    const dt = ((t % T) + T) % T, near = Math.min(dt, T - dt);
    if (near < 1.6) {
      const a = 1 - near / 1.6, peak = y0 - sum(xs);
      ctx.globalAlpha = a;
      V.text(ctx, 'They line up', xs, peak - 26, { size: 13, align: 'center', color: V.C.ink, weight: 600 });
      V.text(ctx, 'a rogue wave', xs, peak - 10, { size: 12, align: 'center', color: V.C.ink2 });
      ctx.globalAlpha = 1;
    }
    // a scrim so the title reads over the water
    const s = ctx.createLinearGradient(0, vh * 0.3, 0, vh * 0.62);
    s.addColorStop(0, V.alpha(V.C.page, 0)); s.addColorStop(1, V.alpha(V.C.page, 0.94));
    ctx.fillStyle = s; ctx.fillRect(0, vh * 0.3, w, h - vh * 0.3);
  });
  if (V.reduced) { t = 0; return; }
  const t0 = performance.now() / 1000 - (T - 5);                   // the first alignment comes five seconds in
  const loop = now => { if (visible) { t = now / 1000 - t0; cv.redraw(); } requestAnimationFrame(loop); };
  new IntersectionObserver(es => { visible = es[0].isIntersecting; }).observe(sea);
  requestAnimationFrame(loop);
})();
