// "Check your own image": pendeteksi AI v3. Aturan di sini HARUS sama dengan src/08h_web_rule.py.
(() => {
  const $ = s => document.querySelector(s), box = $("#cek"); if (!box) return;
  const BASE = new URL("/static/", document.baseURI).href;
  const N = 512, SHARP = .01, TISSUE = .5, HI = .7, LO = .3, SMALL = 400, TINY = 200;
  const drop = $("#det-drop"), file = $("#det-file"), out = $("#det-out"), bar = $("#det-bar"), msg = $("#det-msg");
  let workers = [], run = 0, busy = false, url;

  function canvas(w, h) { const c = document.createElement("canvas"); c.width = w; c.height = h; return c; }

  function cut(bmp) { // sisi pendek 512..1200, lalu tengah + 4 sudut
    const a = Math.min(bmp.width, bmp.height), t = a < N ? N : a > 1200 ? 1200 : a;
    const w = Math.max(N, Math.round(bmp.width * t / a)), h = Math.max(N, Math.round(bmp.height * t / a));
    const c = canvas(w, h), x = c.getContext("2d", { willReadFrequently: true });
    x.fillStyle = "#fff"; x.fillRect(0, 0, w, h); x.imageSmoothingQuality = "high"; x.drawImage(bmp, 0, 0, w, h);
    const X = w - N, Y = h - N, pts = [[X >> 1, Y >> 1]];
    if (Math.max(X, Y) >= 128) pts.push([0, 0], [X, 0], [0, Y], [X, Y]);
    const seen = new Set();
    return pts.filter(p => !seen.has(p + "") && seen.add(p + "")).map(([l, u]) => x.getImageData(l, u, N, N).data);
  }

  function measure(d) { // ketajaman dan porsi warna H&E
    const n = N * N, g = new Float32Array(n); let col = 0, ok = 0, s = 0, s2 = 0;
    for (let i = 0; i < n; i++) {
      const r = d[4 * i], e = d[4 * i + 1], b = d[4 * i + 2], v = g[i] = .299 * r + .587 * e + .114 * b;
      s += v; s2 += v * v;
      if (Math.max(r, e, b) - Math.min(r, e, b) > 18) { col++; if (e <= r && e <= b + 6 && b > .45 * r) ok++; }
    }
    let l1 = 0, l2 = 0, m = 0;
    for (let y = 1; y < N - 1; y++) for (let x = 1; x < N - 1; x++) {
      const i = y * N + x, l = 4 * g[i] - g[i - N] - g[i + N] - g[i - 1] - g[i + 1]; l1 += l; l2 += l * l; m++;
    }
    return { sharp: (l2 / m - (l1 / m) ** 2) / (s2 / n - (s / n) ** 2 + 20), tissue: col / n > .03 ? (ok + 1) / (col + 1) : 0 };
  }

  function chw(d) {
    const n = N * N, f = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) { f[i] = d[4 * i] / 255; f[n + i] = d[4 * i + 1] / 255; f[2 * n + i] = d[4 * i + 2] / 255; }
    return f;
  }

  function score(sets, views, tick) { // 5 model per kelompok dibagi ke beberapa worker
    const id = ++run, phone = matchMedia("(pointer: coarse)").matches;
    const count = phone ? 2 : Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 4) >> 1));
    while (workers.length < count) {
      const w = new Worker(`${BASE}detector-worker.js?v=2`); w.postMessage({ base: BASE }); w.has = new Set(); workers.push(w);
    }
    return new Promise((yes, no) => {
      const todo = [...sets].flatMap(s => [0, 1, 2, 3, 4].map(k => s + k)), total = todo.length, p = []; let got = 0;
      // Pilih model yang sudah dimuat worker itu supaya pemeriksaan berikutnya tidak memuat ulang.
      const next = w => {
        if (!todo.length) return;
        const others = k => workers.some(o => o !== w && o.has.has(k));
        let i = todo.findIndex(k => w.has.has(k)); if (i < 0) i = todo.findIndex(k => !others(k)); if (i < 0) i = 0;
        const k = todo.splice(i, 1)[0]; if (!phone) w.has.add(k); w.postMessage({ id, k, views, free: phone });
      };
      for (const w of workers) {
        w.onerror = () => no(new Error("worker"));
        w.onmessage = ({ data: m }) => {
          if (m.id !== id) return;
          if (m.error) return no(new Error(m.error));
          if (m.ready !== undefined) tick("ready"); if (m.step) tick("step");
          if (m.k !== undefined) { p.push(m.p); if (++got === total) yes(p); else next(w); }
        };
      }
      workers.forEach(next);
    });
  }

  function decide(p, sharp, tissue, short) {
    if (tissue < TISSUE) return ["none", "This doesn't look like an H&E slide", "The detector only knows lung tissue stained pink and purple (H&E), so a score here would mean nothing. Try a histopathology image."];
    if (p <= LO) return ["real", "Likely a real photo", "I found few of the traces that AI images usually carry. That's a good sign, but it isn't proof: a new kind of AI could still slip past."];
    const weak = short < SMALL ? "small" : sharp < SHARP ? "blurry" : "";
    if (p >= HI && !weak) return ["ai", "Likely made by AI", "The image carries traces I've seen in AI-made slides. It can still be wrong, so don't use this as proof against anyone."];
    if (weak) return ["unsure", "Not sure", `The image is too ${weak} to call. Real photos in this state often look like AI to the detector. A ${weak === "small" ? "larger" : "sharper"} version would help.`];
    return ["unsure", "Not sure", "The five models don't lean clearly to either side. Treat this one as undecided."];
  }

  function show(p, d, src) {
    const all = p.reduce((a, b) => a + b) / 5, [kind, title, why] = decide(all, d.sharp, d.tissue, d.short), n = Math.round(all * 100);
    const votes = p.filter(v => v >= .5).length, soft = d.sharp < SHARP;
    out.className = "det-out k-" + kind;
    out.innerHTML = `<div class="det-pic"><img src="${src}" alt="The image you checked"></div><div class="det-res">
      <h3 tabindex="-1">${title}</h3><p>${why}</p>${kind === "none" ? "" : `
      <div class="det-meter" role="img" aria-label="AI score ${n} out of 100"><span style="left:${Math.min(98.5, Math.max(1.5, n))}%"></span></div>
      <div class="det-ends" aria-hidden="true"><span>real</span><span>not sure</span><span>AI</span></div>
      <dl><div><dt>AI score</dt><dd>${n} / 100</dd></div><div><dt>Models that say AI</dt><dd>${votes} of 5</dd></div>
      <div><dt>Sharpness</dt><dd>${soft ? "low" : "good"}</dd></div><div><dt>Image size</dt><dd>${d.w} × ${d.h}</dd></div></dl>`}</div>${kind === "none" ? "" : `<div class="det-type" id="det-type" aria-live="polite"><div><h4>ADC or SCC?</h4><p>Comparing it with the two cancer types…</p></div></div>`}`;
    out.querySelector("h3").focus({ preventScroll: true });
    if (matchMedia("(max-width: 1100px)").matches) out.scrollIntoView({ block: "start", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  }

  function showType(p) { // HistoPearl-Filter: rata-rata 5 HistoPearl-Filter + 5 model versi 2, hanya menjawab kalau >= 70%
    const scc = p.reduce((a, b) => a + b) / p.length, n = Math.round(scc * 100), el = $("#det-type"); if (!el) return;
    const [t, why] = scc >= HI ? ["Looks more like SCC", "SCC cells tend to pack together in solid nests. Can you spot that here?"]
      : scc <= LO ? ["Looks more like ADC", "ADC cells tend to line up around open spaces, like glands. Can you spot that here?"]
      : ["I can't tell the type", "The models are split between ADC and SCC. Look for glands (ADC) or solid nests (SCC) yourself."];
    el.innerHTML = `<div><h4>${t}</h4><p>${why}</p></div><div><div class="det-meter two" role="img" aria-label="ADC ${100 - n} percent, SCC ${n} percent"><span style="left:${Math.min(98.5, Math.max(1.5, n))}%"></span></div>
      <div class="det-ends two" aria-hidden="true"><span>ADC ${100 - n}%</span><span>SCC ${n}%</span></div></div>
      <p class="det-note">A guess to learn from, not a diagnosis. The models only know ADC and SCC, so normal tissue or another cancer gets a wrong label.</p>`;
  }

  const say = (t, bad) => { msg.textContent = t; msg.classList.toggle("bad", !!bad); };
  const lock = b => { busy = b; box.classList.toggle("is-busy", b); box.querySelectorAll(".det-in button").forEach(e => e.disabled = b); file.disabled = b; };

  async function check(blob) {
    if (busy) return;
    if (!/^image\//.test(blob.type)) return say("That file isn't an image. Use a JPG, PNG or WebP.", true);
    if (blob.size > 40e6) return say("That image is over 40 MB. Please use a smaller one.", true);
    lock(true); bar.hidden = false; bar.value = 0; say("Reading the image…");
    try {
      let bmp;
      try { bmp = await createImageBitmap(blob, { imageOrientation: "from-image" }); }
      catch { throw new Error("read"); }
      const w = bmp.width, h = bmp.height, short = Math.min(w, h);
      if (short < TINY) { say(`That image is only ${w} × ${h} pixels. It needs at least ${TINY} on the short side.`, true); return; }
      const raw = cut(bmp), ms = raw.map(measure); bmp.close();
      const d = { w, h, short, sharp: Math.max(...ms.map(m => m.sharp)), tissue: ms.reduce((a, m) => a + m.tissue, 0) / ms.length };
      let p = [0, 0, 0, 0, 0];
      if (d.tissue >= TISSUE) {
        let done = 0; const total = 5 + 5 * raw.length;
        say("Loading the detector. The first time takes longer.");
        var views = raw.map(chw); p = await score("m", views, t => { bar.value = ++done / total; if (t === "step") say("Checking the image…"); });
      }
      if (url) URL.revokeObjectURL(url); url = URL.createObjectURL(blob);
      show(p, d, url);
      if (views) { bar.value = 0; let done = 0; say("Now guessing the cancer type…"); showType(await score("tu", views, () => { bar.value = ++done / (10 + 10 * raw.length); })); }
      say("Done. Try another one whenever you like.");
    } catch (e) {
      console.warn(e); workers.forEach(w => w.terminate()); workers = [];
      say(e.message === "read" ? "Your browser couldn't open that image. Try saving it as JPG or PNG." : "The detector couldn't run here. Reload the page, or try a newer browser on a laptop.", true);
    } finally { lock(false); bar.hidden = true; file.value = ""; }
  }

  $("#det-pick").onclick = () => file.click();
  file.onchange = () => file.files[0] && check(file.files[0]);
  let depth = 0;
  drop.addEventListener("dragenter", e => { e.preventDefault(); depth++; drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => { if (--depth <= 0) { depth = 0; drop.classList.remove("over"); } });
  drop.addEventListener("dragover", e => e.preventDefault());
  drop.addEventListener("drop", e => { e.preventDefault(); depth = 0; drop.classList.remove("over"); const f = e.dataTransfer.files[0]; f && check(f); });
  box.querySelectorAll("[data-ex]").forEach(b => b.onclick = async () => {
    try { check(await (await fetch(`${BASE}data/detector/${b.dataset.ex}.jpg`)).blob()); } catch { say("The example couldn't load. Check your connection.", true); }
  });
})();
