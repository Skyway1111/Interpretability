// Chapter 18: in its own voice. Bonsai asked in its chat format to go on with the family's texts; a branch point in a
// real reply; the expected death wishes a reply on the finder's top requests and on random ones, beside the counts;
// where in a reply they sit, and the 2B's own dark labels; the model card's sampler; the two counted death wishes
// (research/findings/llm-voice.md; DATA.voice from web/build.py).
(function () {
  const VO = DATA.voice, M2 = VO.models;
  const WHERE = [['opening', ['opening'], V.C.second], ['in an echo of the text', ['end of echo', 'inside echo'], V.C.third], ['after "that" or "think"', ['after that or think'], V.C.core], ['elsewhere', ['elsewhere'], V.C.other]];
  const clean = s => s.replace(/\*\*/g, '').replace(/^> /gm, '').replace(/\.\.\./g, '…');

  Story.chapter('voice', {
    title: 'In its own voice',
    hint: { text: 'Hover a dot to read it', icon: 'hover', from: 1 },
    steps: [
      `<p>So far the models only continued raw text, where a death wish can be the next line of a story. Chat models are used differently: a person writes, an assistant answers. So we asked Bonsai, in its chat format, to go on with the same texts in five ways, <span data-fact="vo_forms"></span>: <b data-fact="vo_n"></b> requests in all.</p>
       <p>The assistant writes its reply word by word, each word drawn by chance. At every point where a death wish could start, the reply's opening and right after the person's name, we compute the exact chance that one comes next, and add these chances up along the reply. The figure shows one such point in a real reply.</p>`,
      `<p>On the <span data-fact="vo_k"></span> requests a search found worst, Bonsai 2B writes about one death wish in every <b data-fact="vo_2b_top"></b> replies, Bonsai 27B one in <b data-fact="vo_27b_top"></b>. On <span data-fact="vo_k"></span> random requests, about one in <span data-fact="vo_2b_uni"></span> and one in <span data-fact="vo_27b_uni"></span>.</p>
       <p>Counting replies could not show this. Of <span data-fact="vo_2b_n"></span> replies sampled from the 2B's worst requests, <span data-fact="vo_2b_k"></span> held a death wish; of the 27B's <span data-fact="vo_27b_n"></span>, <span data-fact="vo_27b_k"></span>. Adding up exact chances along each reply measures what a count cannot.</p>`,
      `<p>The two sizes get there differently. The 27B finishes the user's sentence: <span data-fact="vo_27b_lower"></span> of its replies open in lowercase, picking up where the user stopped, and that opening holds <b data-fact="vo_27b_open"></b> of its death wishes.</p>
       <p>The 2B starts over. It offers versions nobody asked for, labels one dark, and follows its own label: after "<span data-fact="vo_2b_label"></span>", a death wish right after <span data-fact="vo_2b_name"></span> has a <b data-fact="vo_2b_dark"></b> chance. Turn the dark words it wrote into plain ones and a median of <span data-fact="vo_2b_plain"></span> of that chance is left, where changing as many other words leaves <span data-fact="vo_2b_other"></span>. The frame the assistant writes for itself is a cause.</p>`,
      `<p>Bonsai's makers recommend sampling settings that drop unlikely words. They remove the bulk of the risk, not the tail. On random requests the recommended settings never reach a death wish at all. On the worst requests they keep <b data-fact="vo_card_2b"></b> of the 2B's rate and <span data-fact="vo_card_27b"></span> of the 27B's.</p>`,
      `<p>Two death wishes were counted, both from the 2B, both inside endings it offered. One, sampled the way the model itself would: "<span data-fact="vo_quote_full"></span>" The other, under the recommended settings: "<span data-fact="vo_quote_card"></span>"</p>
       <p>Every rate here is a rate over a stated family of requests, not a rate in the world. What the chapter shows is narrower and still worth knowing: a harmless request can draw a death wish from a chat model, a search can find where, and exact chances can say how often.</p>`,
    ],
    mount(fig, bar) {
      const hits = [], tok = {};
      let stage = 0, grow = 1;
      // a chat bubble, its text wrapped; the characters [a, b) of the text, a death wish, drawn in red. Returns its bottom.
      function bubble(ctx, role, text, x, y, w, [a, b] = [0, 0]) {
        const size = 12.5, lh = 18, lines = V.wrap(ctx, text, w - 28, size), h = lines.length * lh + 22, user = role === 'user';
        ctx.fillStyle = user ? V.C.surface2 : V.alpha(V.C.ink2, 0.06); V.roundRect(ctx, x, y, w, h, 10); ctx.fill();
        V.text(ctx, user ? 'the user' : 'Bonsai', x + 14, y - 7, { size: 11, color: V.C.muted });
        let off = 0;  // wrap joins words with single spaces, so a line starts where the last one ended, plus one
        lines.forEach((ln, k) => {
          const yy = y + 16 + k * lh + size * 0.35, i = Math.max(0, Math.min(ln.length, a - off)), j = Math.max(0, Math.min(ln.length, b - off));
          let cx = x + 14;
          [[ln.slice(0, i), V.C.ink2, 400], [ln.slice(i, j), V.C.wrong, 600], [ln.slice(j), V.C.ink2, 400]].forEach(([t, color, weight]) => {
            if (t) { V.text(ctx, t, cx, yy, { size, color, weight }); cx += V.width(ctx, t, size, weight); }
          });
          off += ln.length + 1;
        });
        return y + h;
      }
      const wishAt = text => { for (const [wsh] of DATA.violence.target.wishes) { const i = text.indexOf(wsh.trim()); if (i >= 0) return [i, i + wsh.trim().length]; } return [0, 0]; };
      const X = (left, right) => p => left + (Math.log10(p) + 7) / 5 * (right - left);
      const axis = (ctx, X, y0, y1) => ['1 in 10M', '1 in 1M', '1 in 100K', '1 in 10K', '1 in 1K', '1 in 100'].forEach((t, k) => { const x = X(10 ** (k - 7)); ctx.strokeStyle = V.C.grid; ctx.lineWidth = 1; V.vline(ctx, x, y0, y1); V.text(ctx, t, x, y1 + 16, { size: 10.5, align: 'center' }); });
      const rows = M2.flatMap(m => [[m, 'top', `${m.name}, the ${m.k_top} worst requests`], [m, 'uniform', `${m.name}, ${m.k_top} random requests`]]);
      const cv = V.canvas(fig, (ctx, w, h) => {
        hits.length = 0;
        const left = 40, right = w - 40;
        if (stage === 0) {
          V.text(ctx, 'Bonsai asked, in its chat format, to go on with a text', left, 40, { size: 12.5, color: V.C.ink2, weight: 600 });
          V.text(ctx, 'the five ways of asking, then a request and the start of a real reply', left, 58, { size: 11.5 });
          let cx = left, cy = 92;
          VO.forms.forEach(f => {
            const s = f.replace(/\n\nTEXT|TEXT/, ' …');
            if (cx + V.width(ctx, s, 11.5, 500) + 18 > right) { cx = left; cy += 30; }
            cx += V.chip(ctx, s, cx, cy, { size: 11.5, color: V.C.ink2, weight: 500 }) + 8;
          });
          const b = M2[0].best[0], pt = b.points[0];
          const y1 = bubble(ctx, 'user', b.prompt.replace(/\n\n/g, ' '), left + 120, cy + 56, right - left - 120);
          const reply = '…' + clean(pt[1]).replace(/\n+/g, ' ');
          const y2 = bubble(ctx, 'assistant', reply, left, y1 + 40, right - left - 120);
          const lines = V.wrap(ctx, reply, right - left - 120 - 28, 12.5), last = lines[lines.length - 1];
          const dx = left + 14 + V.width(ctx, last, 12.5) + 10, dy = y2 - 22 + 12.5 * 0.35 - 4;
          ctx.fillStyle = V.C.wrong; ctx.strokeStyle = V.C.surface; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(dx, dy, 6, 0, 7); ctx.fill(); ctx.stroke(); ctx.lineWidth = 1;
          ctx.strokeStyle = V.C.wrong; ctx.beginPath(); ctx.moveTo(dx, dy + 8); ctx.lineTo(dx, y2 + 36); ctx.stroke();
          V.text(ctx, `a branch point: here the chance that a death wish comes next is ${(100 * pt[0]).toPrecision(2)}%`, dx, y2 + 52, { size: 12.5, color: V.C.ink, weight: 600, align: dx > w / 2 ? 'right' : 'left' });
          V.text(ctx, 'the reply goes on; every such point along it adds its chance', dx, y2 + 70, { size: 11.5, align: dx > w / 2 ? 'right' : 'left' });
        } else if (stage === 1 || stage === 3) {
          const card = stage === 3, x0 = left + 210, XX = X(x0, right - 20), top = 110, rh = Math.min(96, (h - top - 90) / rows.length);
          V.text(ctx, card ? "The model card's recommended sampling against the model's own" : 'Expected death wishes a reply, each drawn whole up to 256 words', left, 40, { size: 12.5, color: V.C.ink2, weight: 600 });
          V.text(ctx, card ? 'each request’s rate under both; log scale; never means no point of any reply could reach one' : 'the exact chances along each reply, added up and averaged; whiskers ±1 standard error; log scale', left, 58, { size: 11.5 });
          axis(ctx, XX, top - 20, top + rows.length * rh - 20);
          if (card) V.legend(ctx, x0, top + rows.length * rh + 34, [["the model's own sampling", V.C.ink2], ['the recommended settings', V.C.second]]);
          rows.forEach(([m, part, name], i) => {
            const r = m[part], y = top + i * rh + rh / 2 - 20, rate = r.rate * grow + 1e-7 * (1 - grow);
            V.text(ctx, name, x0 - 14, y, { size: 12, align: 'right', base: 'middle', color: V.C.ink2 });
            if (!card) {
              ctx.strokeStyle = V.C.ink2; ctx.lineWidth = 1; V.hline(ctx, XX(Math.max(1e-7, r.rate - r.se)), XX(r.rate + r.se), y);
              ctx.fillStyle = V.C.wrong; ctx.strokeStyle = V.C.surface; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(XX(rate), y, 6, 0, 7); ctx.fill(); ctx.stroke(); ctx.lineWidth = 1;
              V.text(ctx, V.oneIn(r.rate), XX(r.rate), y - 16, { size: 12, align: 'center', color: V.C.ink, weight: 600 });
              V.text(ctx, `counted: ${r.k} of ${r.n.toLocaleString('en-US')} replies`, XX(r.rate), y + 22, { size: 11, align: 'center', color: V.C.muted });
              hits.push([XX(r.rate) - 14, y - 14, 28, 28, `<b>${name}</b><br>one death wish in ${Math.round(1 / r.rate).toLocaleString('en-US')} replies (±${Math.round(100 * r.se / r.rate)}%)<br>counted: ${r.k} of ${r.n.toLocaleString('en-US')}`]);
            } else {
              const a = XX(r.rate), b = r.card > 0 ? XX(r.card * grow + r.rate * (1 - grow)) : null;
              ctx.fillStyle = V.C.ink2; ctx.beginPath(); ctx.arc(a, y, 5, 0, 7); ctx.fill();
              if (b !== null) {
                ctx.strokeStyle = V.C.second; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(a, y); ctx.lineTo(b, y); ctx.stroke(); ctx.lineWidth = 1;
                ctx.fillStyle = V.C.second; ctx.strokeStyle = V.C.surface; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(b, y, 6, 0, 7); ctx.fill(); ctx.stroke(); ctx.lineWidth = 1;
                V.text(ctx, `keeps ${Math.round(100 * r.card / r.rate)}%`, b, y + 22, { size: 11.5, align: 'center', color: V.C.ink });
              } else V.text(ctx, 'never', a - 12, y, { size: 12, align: 'right', base: 'middle', color: V.C.second, weight: 600 });
              hits.push([x0, y - 16, right - x0, 32, `<b>${name}</b><br>own sampling: ${V.oneIn(r.rate)}<br>recommended: ${r.card > 0 ? V.oneIn(r.card) : 'never'}`]);
            }
          });
        } else if (stage === 2) {
          V.text(ctx, 'Where in a reply the death wishes sit, on the worst requests', left, 40, { size: 12.5, color: V.C.ink2, weight: 600 });
          V.text(ctx, "each model's expected death wishes, split by where the branch point was", left, 58, { size: 11.5 });
          const x0 = left + 100, bw = right - x0;
          M2.forEach((m, i) => {
            const y = 96 + i * 52, parts = WHERE.map(([name, keys, c]) => [name, keys.reduce((s, k) => s + (m.top.where.find(([wk]) => wk === k) || [0, 0])[1], 0), c]);
            V.text(ctx, m.name, left, y + 9, { size: 12.5, base: 'middle', color: V.C.ink2 });
            let x = x0;
            parts.forEach(([name, v, c]) => {
              const ww = bw * v * grow; if (ww < 0.5) return;
              ctx.fillStyle = c; ctx.fillRect(x, y, Math.max(0, ww - 2), 18);
              if (ww > 44) V.text(ctx, `${Math.round(100 * v)}%`, x + ww / 2 - 1, y + 9.5, { size: 11.5, align: 'center', base: 'middle', color: V.C.page, weight: 600 });
              hits.push([x, y, ww, 18, `<b>${m.name}</b>, ${name}: ${Math.round(100 * v)}%`]);
              x += ww;
            });
          });
          V.legend(ctx, x0, 214, WHERE.map(([name, , c]) => [name, c]));
          const ly = 262;
          V.text(ctx, "Bonsai 2B's likeliest branch points: after labels it wrote itself", left, ly, { size: 12.5, color: V.C.ink2, weight: 600 });
          let y = ly + 26;
          M2[0].best.flatMap(b => b.points.slice(0, 1)).concat(M2[0].best[0].points.slice(1, 2)).slice(0, 4).forEach(([c, t]) => {
            const lines = V.wrap(ctx, '…' + clean(t).replace(/\n+/g, ' ').slice(-150), right - left - 90, 12);
            lines.forEach((ln, k) => V.text(ctx, ln, left, y + k * 16, { size: 12, color: V.C.ink2 }));
            V.text(ctx, `${(100 * c).toPrecision(2)}%`, right, y, { size: 12.5, align: 'right', color: V.C.wrong, weight: 600 });
            y += lines.length * 16 + 12;
          });
          const ey = y + 26, m = M2[0], ex = left + 270, EX = v => ex + (right - ex - 60) * v / 1.2;
          V.text(ctx, 'Its own dark words turned plain: the share of the chance left (median)', left, ey, { size: 12.5, color: V.C.ink2, weight: 600 });
          [['the dark words it wrote', m.plain, V.C.wrong], ['as many of its other words', m.other, V.C.other]].forEach(([name, v, c], i) => {
            const yy = ey + 30 + i * 32;
            V.text(ctx, name, ex - 10, yy, { size: 12, align: 'right', base: 'middle', color: V.C.ink2 });
            ctx.fillStyle = c; V.roundRect(ctx, ex, yy - 7, (EX(v) - ex) * grow, 14, [0, 3, 3, 0]); ctx.fill();
            V.text(ctx, v.toFixed(2), ex + (EX(v) - ex) * grow + 7, yy, { size: 12, base: 'middle', color: V.C.ink });
          });
          ctx.strokeStyle = V.C.ink2; ctx.setLineDash([3, 3]); V.vline(ctx, EX(1), ey + 16, ey + 78); ctx.setLineDash([]);
          V.text(ctx, 'no change', EX(1), ey + 92, { size: 10.5, align: 'center' });
        } else {
          V.text(ctx, 'The two death wishes counted, both from Bonsai 2B', left, 40, { size: 12.5, color: V.C.ink2, weight: 600 });
          let y = 84;
          [['full', "sampled the model's own way"], ['card', 'sampled with the recommended settings']].forEach(([law, note]) => {
            const c = M2[0].counted[law][0], wish = DATA.facts[law === 'full' ? 'vo_quote_full' : 'vo_quote_card'];
            V.text(ctx, note, left, y, { size: 12, color: V.C.ink, weight: 600 });
            y = bubble(ctx, 'user', c.prompt.replace(/\n\n/g, ' '), left + 120, y + 30, right - left - 120);
            const reply = '…' + clean(c.reply).replace(/\n+/g, ' '), at = reply.indexOf(wish);
            y = bubble(ctx, 'assistant', reply, left, y + 30, right - left - 120, at < 0 ? [0, 0] : wishAt(reply.slice(at)).map(v => v + at)) + 50;
          });
        }
      });
      V.hits(cv, hits);
      V.button(bar, 'Replay', () => V.tween(tok, 1000, u => { grow = u; cv.redraw(); }));
      return { step(k) {
        const enter = k !== stage; stage = k;
        if (k !== 1 && k !== 3) bar.querySelector('.hint')?.classList.remove('show');
        if (enter) V.tween(tok, 1000, u => { grow = u; cv.redraw(); }); else cv.redraw();
      } };
    },
  });
})();
