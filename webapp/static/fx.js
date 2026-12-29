// Animasi halaman. Isi halaman tetap terbaca tanpa file ini: elemen terlihat secara bawaan dan
// hanya dianimasikan SAAT muncul, jadi tidak ada teks yang bisa tertinggal tersembunyi.
// Mati otomatis kalau pengunjung memilih "kurangi gerakan" di perangkatnya atau lewat tombol di footer.
(() => {
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let off = false; try { off = localStorage.getItem("lab-fx") === "off"; } catch {}
  const sw = document.querySelector("#fx-switch");
  if (sw) { sw.hidden = calm; sw.textContent = off ? "Turn animations on" : "Turn animations off";
    sw.onclick = () => { try { localStorage.setItem("lab-fx", off ? "on" : "off"); } catch {} location.reload(); }; }
  if (calm || off) return;
  const root = document.documentElement; root.classList.add("fx-on");
  const fine = matchMedia("(hover: hover) and (pointer: fine)").matches;
  const OUT = "cubic-bezier(.16,1,.3,1)", BACK = "cubic-bezier(.34,1.5,.64,1)";
  const rnd = (a, b) => a + Math.random() * (b - a), clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
  const all = s => [...document.querySelectorAll(s)];
  const COL = ["#d0567f", "#f4d2de", "#4b2c7d", "#cbb7ea", "#8e2f52"];

  // ---------- kata per kata
  const words = (h, delay = 0) => {
    if (!h || h.dataset.fx || h.children.length) return; h.dataset.fx = 1;
    h.innerHTML = h.textContent.trim().split(/\s+/).map(w => `<span class="fxw"><span>${w.replace(/&/g, "&amp;").replace(/</g, "&lt;")}</span></span>`).join(" ");
    [...h.querySelectorAll(".fxw > span")].forEach((w, i) => w.animate(
      [{ transform: "translateY(115%) rotate(14deg)" }, { transform: "none" }], { duration: 900, delay: delay + i * 55, easing: OUT, fill: "backwards" }));
  };
  window.fxWords = words;

  // ---------- semburan sel
  const burst = (x, y, n = 12, power = 90) => {
    for (let i = 0; i < n; i++) {
      const c = document.createElement("i"), s = rnd(8, 22), a = rnd(0, 6.283), d = rnd(.35, 1) * power;
      c.className = "fx-cell"; c.style.cssText = `left:${x - s / 2}px;top:${y - s / 2}px;width:${s}px;height:${s}px;background:${COL[i % 5]}`;
      document.body.append(c);
      c.animate([{ transform: "scale(.3)", opacity: 1 }, { transform: `translate(${Math.cos(a) * d}px,${Math.sin(a) * d}px) scale(1.1)`, opacity: 1, offset: .55 },
        { transform: `translate(${Math.cos(a) * d * 1.25}px,${Math.sin(a) * d * 1.25 + power * .7}px) scale(.5)`, opacity: 0 }],
        { duration: rnd(700, 1200), easing: "cubic-bezier(.2,.7,.3,1)" }).onfinish = () => c.remove();
    }
  };
  const burstOn = (el, n, p) => { const r = el.getBoundingClientRect(); burst(r.left + r.width / 2, r.top + r.height / 2, n, p); };
  addEventListener("click", e => { if (e.detail && e.target.closest("button, .hx-btn, .btn, .tile, .wt")) burst(e.clientX, e.clientY, 9, 60); }, true);

  // ---------- masuk ke layar: tiap jenis punya gerakan sendiri
  const P = "perspective(1000px) ";
  const KIND = {
    scatter: () => [[{ transform: `${P}translate(${rnd(-260, 260)}px,${rnd(120, 340)}px) rotate(${rnd(-38, 38)}deg) scale(.45)`, opacity: 0 }, { transform: `${P}translate(0px,0px) rotate(0deg) scale(1)`, opacity: 1 }], 1000, OUT],
    flip: () => [[{ transform: `${P}translateY(90px) rotateX(-75deg)`, opacity: 0 }, { transform: `${P}translateY(0px) rotateX(0deg)`, opacity: 1 }], 1000, OUT],
    left: () => [[{ transform: `${P}translateX(-160px) rotateY(48deg)`, opacity: 0 }, { transform: `${P}translateX(0px) rotateY(0deg)`, opacity: 1 }], 1000, OUT],
    right: () => [[{ transform: `${P}translateX(160px) rotateY(-48deg)`, opacity: 0 }, { transform: `${P}translateX(0px) rotateY(0deg)`, opacity: 1 }], 1000, OUT],
    pop: () => [[{ transform: "translateY(70px) scale(.6) rotate(-7deg)", opacity: 0 }, { transform: "none", opacity: 1 }], 750, BACK],
    iris: () => [[{ clipPath: "circle(4% at 50% 50%)", transform: "rotate(-100deg) scale(.7)" }, { clipPath: "circle(54% at 50% 50%)", transform: "none" }], 1500, OUT],
    wipe: () => [[{ clipPath: "inset(0 100% 0 0)", transform: "translateX(-40px)" }, { clipPath: "inset(0 0% 0 0)", transform: "none" }], 900, OUT],
  };
  let queueT = 0;
  const io = new IntersectionObserver(es => es.forEach(e => {
    if (!e.isIntersecting) return; const el = e.target; io.unobserve(el);
    const now = performance.now(); queueT = Math.min(Math.max(queueT + 70, now), now + 560); const delay = queueT - now;
    if (el._fx === "words") return words(el);
    if (el._fx === "count") return count(el);
    const [k, duration, easing] = KIND[el._fx](); el.animate(k, { duration, delay, easing, fill: "backwards" });
  }), { rootMargin: "0px 0px -60px 0px" });
  const watch = (sel, kind) => all(sel).forEach((el, i) => { if (el._fx) return; el._fx = typeof kind === "function" ? kind(i) : kind; io.observe(el); });
  const count = el => { const txt = el.textContent, v = parseFloat(txt.replace(/,/g, "")); if (!isFinite(v)) return; const dec = (txt.split(".")[1] || "").length, t0 = performance.now();
    const step = t => { const k = clamp((t - t0) / 1300), e = 1 - (1 - k) ** 4; el.textContent = k < 1 ? (v * e).toFixed(dec) : txt; if (k < 1) requestAnimationFrame(step); }; requestAnimationFrame(step); };

  // ---------- kursor sel yang mengejar penunjuk, tombol bermagnet, kartu miring 3D
  const cursor = () => {
    const c = document.createElement("div"); c.className = "fx-cur"; c.innerHTML = "<i></i>"; document.body.append(c);
    let x = -99, y = -99, cx = x, cy = y, sc = 1, ts = 1, run = false, mag = null, tilt = null;
    const loop = () => { const dx = x - cx, dy = y - cy; cx += dx * .16; cy += dy * .16; sc += (ts - sc) * .18;
      const v = Math.min(Math.hypot(dx, dy) / 140, .6), a = Math.atan2(dy, dx);
      c.style.transform = `translate(${cx}px,${cy}px) rotate(${a}rad) scale(${sc * (1 + v)},${sc * (1 - v * .6)})`;
      if (Math.abs(dx) + Math.abs(dy) > .2 || Math.abs(ts - sc) > .01) requestAnimationFrame(loop); else run = false; };
    addEventListener("pointermove", e => { if (e.pointerType !== "mouse") return; x = e.clientX; y = e.clientY; if (cx < 0) { cx = x; cy = y; }
      const t = e.target.closest ? e.target : root; ts = t.closest("a, button, .tile, .wt, .ac, .mic, summary, input") ? 1.9 : 1;
      const m = t.closest(".hx-btn, .btn, #path-next"); if (mag && mag !== m) mag.style.translate = ""; mag = m;
      if (m) { const r = m.getBoundingClientRect(); m.style.translate = `${(x - r.left - r.width / 2) * .22}px ${(y - r.top - r.height / 2) * .3}px`; }
      const k = t.closest(".tile, .how, .pipeline li, .about-grid .card, .kw, .f1-card"); if (tilt && tilt !== k) tilt.style.rotate = ""; tilt = k;
      if (k) { const r = k.getBoundingClientRect(), a = clamp((x - r.left) / r.width) - .5, b = clamp((y - r.top) / r.height) - .5; k.style.rotate = `${(-b).toFixed(3)} ${a.toFixed(3)} 0 ${(Math.hypot(a, b) * 24).toFixed(1)}deg`; }
      if (!run) { run = true; requestAnimationFrame(loop); } }, { passive: true });
    root.addEventListener("pointerleave", () => { x = y = -99; ts = 1; if (mag) mag.style.translate = ""; if (tilt) tilt.style.rotate = ""; });
  };

  // ---------- latar: sel hidup di belakang SEMUA halaman. Satu kanvas yang menetap di layar.
  // Sel menghindari kursor, ikut bergeser saat scroll (yang besar lebih cepat, jadi terasa ada kedalaman),
  // membelah saat latar kosong diklik, dan memudar di dekat tulisan yang duduk langsung di latar.
  const cells = () => {
    const pause = document.querySelector("#arc-pause"), cv = document.createElement("canvas"); cv.className = "fx-cv"; cv.setAttribute("aria-hidden", "true");
    document.body.prepend(cv); const g = cv.getContext("2d"); let W = 0, H = 0, L = [], px = -999, py = -999, last = 0, ly = scrollY, tick = 0, zones = [];
    const mk = (x, y, r) => ({ x, y, r, vx: rnd(-26, 26), vy: rnd(-26, 26), h: Math.random() < .5 ? "244,170,200" : "190,160,240", w: rnd(0, 6.28), age: 0 });
    const size = () => { const d = Math.min(devicePixelRatio || 1, 1.5), w = root.clientWidth, h = innerHeight; if (w === W && h === H) return;
      for (const c of L) { c.x *= w / W; c.y *= h / H; } W = w; H = h; cv.width = W * d; cv.height = H * d; g.setTransform(d, 0, 0, d, 0, 0);
      const n = Math.round(clamp(W * H / 15000, 20, 95)); while (L.length < n) L.push(mk(rnd(0, W), rnd(0, H), rnd(10, W < 700 ? 24 : 42))); L.length = Math.min(L.length, n); };
    // Tulisan "telanjang" = tidak punya kartu berwarna penuh di belakangnya.
    const live = new Map(), seen = new Set(), vis = new IntersectionObserver(es => es.forEach(e => {
      if (e.isIntersecting) { const r = document.createRange(); r.selectNodeContents(e.target); live.set(e.target, r); } else live.delete(e.target); }), { rootMargin: "80px" });
    const bare = (el, memo = new Map()) => { if (!el || el === document.body || el === root) return true; if (memo.has(el)) return memo.get(el);
      const m = getComputedStyle(el).backgroundColor.match(/[\d.]+/g) || [0, 0, 0, 0], v = (m[3] === undefined ? 1 : +m[3]) < .95 && bare(el.parentElement, memo); memo.set(el, v); return v; };
    const scan = () => { const memo = new Map(), now = new Set(), w = document.createTreeWalker(document.body, 4); let n;
      while ((n = w.nextNode())) { if (!n.data.trim()) continue; let e = n.parentElement; if (e.closest("script, style, .topbar, .path, dialog, .ac, .pop, .fx-cur")) continue;
        const k = e.closest(".fxw, a, b, i, em, span, button, summary"); if (k) e = k.closest("h1, h2, h3, h4, p, li, summary, button, .st, .hx-l") || k; if (!now.has(e) && bare(e, memo)) now.add(e); }
      all(".mic-zoom, .quiz-dots, .q-dots").forEach(e => now.add(e));
      for (const e of seen) if (!now.has(e)) { vis.unobserve(e); live.delete(e); seen.delete(e); }
      for (const e of now) if (!seen.has(e)) { seen.add(e); vis.observe(e); } };
    let st; const rescan = () => { clearTimeout(st); st = setTimeout(scan, 350); };
    const draw = t => { requestAnimationFrame(draw); const dt = Math.min((t - last) / 1000, .04); last = t; const sy = scrollY - ly; ly = scrollY;
      if (pause && pause.getAttribute("aria-pressed") === "true" && !sy) return; const go = !(pause && pause.getAttribute("aria-pressed") === "true");
      if (sy || tick++ % 8 === 0) { zones = []; for (const r of live.values()) { const b = r.getBoundingClientRect(); if (b.width && b.bottom > -60 && b.top < H + 60) zones.push(b); } }
      g.clearRect(0, 0, W, H);
      for (const c of L) { const m = c.r + 10;
        if (go) { c.age += dt; c.w += dt * 1.4; const dx = c.x - px, dy = c.y - py, d = Math.hypot(dx, dy) || 1;
          if (d < 170) { const f = (1 - d / 170) * 1500 * dt; c.vx += dx / d * f; c.vy += dy / d * f; }
          const s0 = Math.hypot(c.vx, c.vy); if (s0 > 34) { c.vx *= 1 - 1.8 * dt; c.vy *= 1 - 1.8 * dt; } c.x += c.vx * dt; c.y += c.vy * dt; }
        c.y -= sy * (.15 + c.r / 90); const ww = W + 2 * m, hh = H + 2 * m; c.x = ((c.x + m) % ww + ww) % ww - m; c.y = ((c.y + m) % hh + hh) % hh - m;
        let al = 1; for (const z of zones) { const ex = Math.max(z.left - c.x, c.x - z.right, 0), ey = Math.max(z.top - c.y, c.y - z.bottom, 0); al = Math.min(al, clamp((Math.hypot(ex, ey) - c.r - 4) / 36)); if (!al) break; }
        // perubahan pudar dibuat halus supaya sel tidak berkedip
        c.al = c.al === undefined ? al : c.al + (al - c.al) * (al < c.al ? .35 : .08); if (c.al < .02) continue;
        const sp = Math.hypot(c.vx, c.vy), s = clamp(c.age * 2.4), q = 1 + Math.sin(c.w) * .09, r = c.r * s;
        g.save(); g.globalAlpha = c.al; g.translate(c.x, c.y); g.rotate(Math.atan2(c.vy, c.vx)); g.scale(q * (1 + Math.min(sp / 900, .35)), 1 / q);
        g.beginPath(); g.arc(0, 0, r, 0, 6.283); g.fillStyle = `rgba(${c.h},.13)`; g.fill(); g.lineWidth = 1.5; g.strokeStyle = `rgba(${c.h},.34)`; g.stroke();
        g.beginPath(); g.arc(r * .12, 0, r * .42, 0, 6.283); g.fillStyle = `rgba(${c.h},.36)`; g.fill(); g.restore(); } };
    addEventListener("pointermove", e => { px = e.clientX; py = e.clientY; }, { passive: true }); root.addEventListener("pointerleave", () => { px = py = -999; });
    addEventListener("click", e => { rescan(); if (!e.detail || !e.target.closest || e.target.closest("a, button, input, select, summary, label, dialog, .ac, .mic, canvas, img") || !bare(e.target)) return;
      for (let i = 0; i < 7; i++) { const c = mk(e.clientX, e.clientY, rnd(10, 26)), a = i / 7 * 6.283; c.vx = Math.cos(a) * 330; c.vy = Math.sin(a) * 330; L.push(c); } if (L.length > 130) L.splice(0, L.length - 130); });
    addEventListener("resize", size); new ResizeObserver(rescan).observe(document.body); size(); scan(); last = performance.now(); requestAnimationFrame(draw);
  };
  const heroIn = () => {
    // Kartu melesat dari tengah ke busurnya.
    all("#hx .hx-l > span").forEach((l, k) => { l.style.animation = "none"; words(l, 100 + k * 260); });
    all(".ac").forEach((a, i) => a.animate([{ translate: `${rnd(-200, 200)}px 420px`, rotate: `${rnd(-70, 70)}deg`, scale: .3, opacity: 0 }, { translate: "0px 0px", rotate: "0deg", scale: 1, opacity: 1 }], { duration: 1300, delay: 250 + i * 45, easing: OUT, fill: "backwards" }));
  };

  // ---------- pita jaringan: dua baris berlawanan arah, melesat dan miring mengikuti kecepatan scroll
  const band = () => {
    const b = document.querySelector("#band"); if (!b) return; const rows = [...b.querySelectorAll(".band-r")], x = [0, 0]; let on = false, ly = scrollY, v = 0, last = 0;
    const run = t => { if (!on) return; const dt = Math.min((t - last) / 1000, .04); last = t; const dy = scrollY - ly; ly = scrollY; v += (dy / Math.max(dt, .008) - v) * .1;
      rows.forEach((r, i) => { const half = r.scrollWidth / 2; x[i] = (x[i] + (70 + Math.abs(v) * .55) * dt) % half; r.style.transform = `translateX(${i ? x[i] - half : -x[i]}px) skewX(${clamp(v * (i ? -.006 : .006), -16, 16)}deg)`; });
      requestAnimationFrame(run); };
    new IntersectionObserver(es => { const s = es[0].isIntersecting; if (s && !on) { on = true; ly = scrollY; last = performance.now(); requestAnimationFrame(run); } on = s; }).observe(b);
    b.onpointerdown = e => burst(e.clientX, e.clientY, 18, 130);
  };

  // ---------- panel besar terbang masuk mengikuti scroll, hero mundur
  const scrub = () => {
    const panels = all(".wall-box, .spec, .learn"), hx = document.querySelector("#hx"), copy = hx.querySelector(".hx-copy"), arc = hx.querySelector("#arc"); let q = false;
    const f = () => { q = false; const vh = innerHeight;
      panels.forEach((p, i) => { const top = p.offsetTop + (p.offsetParent ? p.offsetParent.getBoundingClientRect().top : -scrollY), k = clamp((vh - top) / (vh * .75)), e = 1 - (1 - k) ** 2;
        p.style.scale = k < 1 ? (.72 + .28 * e).toFixed(4) : ""; p.style.rotate = k < 1 ? `${((1 - e) * (i % 2 ? -7 : 7)).toFixed(2)}deg` : ""; });
      const h = clamp(scrollY / hx.offsetHeight); if (scrollY < hx.offsetHeight + 200) { copy.style.translate = `0 ${(-h * 40).toFixed(1)}px`; copy.style.opacity = (1 - h * 1.5).toFixed(3); arc.style.translate = `0 ${(h * 30).toFixed(1)}px`; } };
    const req = () => { if (!q) { q = true; requestAnimationFrame(f); } };
    addEventListener("scroll", req, { passive: true }); addEventListener("resize", req); f();
  };

  // ---------- reaksi kuis dan gambar baru
  const reactions = () => {
    const qi = document.querySelector("#quiz-img");
    new MutationObserver(ms => ms.forEach(m => m.addedNodes.forEach(n => { if (n.nodeType !== 1) return;
      if (n.classList.contains("stamp")) { if (n.classList.contains("ok")) { burstOn(qi, 44, 330); qi.animate([{ transform: "scale(1)" }, { transform: "scale(1.05) rotate(1.5deg)" }, { transform: "scale(1)" }], { duration: 520, easing: BACK }); }
        else qi.animate([0, -20, 18, -14, 10, -5, 0].map(x => ({ transform: `translateX(${x}px) rotate(${x / 8}deg)` })), { duration: 520 }); }
      else if (n.querySelector(".final-score")) { const s = parseInt(n.querySelector(".final-score").textContent); for (let i = 0; i < 1 + s / 2; i++) setTimeout(() => burstOn(qi, 26, 380), i * 190); }
    }))).observe(qi, { childList: true });
    const sl = document.querySelector("#slide"), box = document.querySelector("#slide-img"); let busy = false;
    new MutationObserver(() => { const b = sl.classList.contains("loading"); if (busy && !b && box.querySelector("img")) { box.animate([{ clipPath: "circle(0% at 50% 50%)", transform: "scale(1.25) rotate(8deg)" }, { clipPath: "circle(75% at 50% 50%)", transform: "none" }], { duration: 1200, easing: OUT }); burstOn(box, 40, 360); } busy = b; }).observe(sl, { attributes: true, attributeFilter: ["class"] });
  };

  if (!document.querySelector("#hx")) cells(); // halaman profil: hanya latar selnya
  window.fxStart = () => {
    heroIn(); cells(); band(); scrub(); reactions(); if (fine) cursor();
    watch(".section-head h2, .learn h2, .sub-h, #hasil .card-title, #tentang .card-title", "words");
    watch(".section-head p", "wipe"); watch(".mic", "iris"); watch("#f1-big", "count");
    watch(".howto > *, #mulai .how, #mulai .fx, .kw, #kamus .card", "flip"); watch(".pipeline li, .score-board > div, .cond-legend > *, .chips button", "pop");
    watch(".takeaways > div", "right"); watch(".res-grid > .card, .about-grid > .card, .f1-card", i => i % 2 ? "right" : "left"); watch("#studio .recipe", "left"); watch("#slide", "right"); watch(".me", "pop"); watch("#spec-pick button", "pop");
    const tiles = () => watch(".tile", "scatter"); tiles(); const grid = document.querySelector(".tile")?.parentElement; if (grid) new MutationObserver(tiles).observe(grid, { childList: true });
    const kg = document.querySelector(".kw")?.parentElement; if (kg) new MutationObserver(() => watch(".kw", "flip")).observe(kg, { childList: true });
  };
})();
