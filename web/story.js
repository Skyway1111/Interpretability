// The scroll engine. A chapter registers {title, steps: [html], mount(fig, bar) -> {step(k)}}; Story.start() lays
// the chapters out in registration order, mounts each figure when it nears the screen, and calls step(k) as the step
// whose text crosses the middle of the screen changes. ?final mounts everything at its last step (for web/check.py).
(function () {
  const chapters = [];
  const final = new URLSearchParams(location.search).has('final');

  function chapter(id, spec) { chapters.push({ id, ...spec }); }

  function facts(root) {
    const pending = new Set(window.DATA.pending_facts || []);
    for (const el of root.querySelectorAll('[data-fact]')) {
      const v = window.DATA.facts[el.dataset.fact];
      if (v === undefined) console.error('missing fact: ' + el.dataset.fact);
      el.textContent = v ?? '??';
      el.classList.toggle('pending', pending.has(el.dataset.fact));  // its experiment has not run yet (web/build.py)
    }
  }

  function build(ch, n) {
    const sec = document.createElement('section');
    sec.className = 'chapter'; sec.id = ch.id;
    sec.innerHTML = `<div class="ch-head"><span class="num">${n}</span><h2>${ch.title}</h2></div>
      <div class="ch-body"><div class="prose">${ch.steps.map((s, k) => `<div class="step" data-step="${k}">${s}</div>`).join('')}</div>
      <div class="figure"><div class="fig"></div><div class="fig-bar"></div></div></div>`;
    ch.sec = sec; ch.current = -1; ch.ctl = null;
    return sec;
  }

  function mount(ch) {
    if (ch.ctl) return;
    try { ch.ctl = ch.mount(ch.sec.querySelector('.fig'), ch.sec.querySelector('.fig-bar')) || {}; }
    catch (e) { console.error(`chapter ${ch.id}: ${e.stack || e}`); ch.ctl = {}; }
    if (final) go(ch, ch.steps.length - 1);
  }

  function go(ch, k) {
    if (k === ch.current) return;
    ch.current = k;
    ch.sec.querySelectorAll('.step').forEach(s => s.classList.toggle('active', +s.dataset.step === k));
    try { ch.ctl.step && ch.ctl.step(k); } catch (e) { console.error(`chapter ${ch.id} step ${k}: ${e.stack || e}`); }
  }

  function start() {
    const root = document.getElementById('story'), toc = document.getElementById('toc');
    chapters.forEach((ch, i) => {
      root.appendChild(build(ch, i + 1));
      if (toc) toc.insertAdjacentHTML('beforeend', `<a href="#${ch.id}">${i + 1}. ${ch.title}</a>`);
    });
    facts(document);
    if (final) { chapters.forEach(mount); return; }
    const near = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) mount(chapters.find(c => c.sec === e.target)); }), { rootMargin: '100% 0px' });
    const mid = new IntersectionObserver(es => es.forEach(e => {
      if (!e.isIntersecting) return;
      const ch = chapters.find(c => c.sec.contains(e.target));
      mount(ch); go(ch, +e.target.dataset.step);
    }), { rootMargin: '-45% 0px -45% 0px' });
    chapters.forEach(ch => { near.observe(ch.sec); ch.sec.querySelectorAll('.step').forEach(s => mid.observe(s)); });
  }

  window.Story = { chapter, start, chapters };
})();
