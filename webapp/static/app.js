// Pearlyaradja Lung Lab: logika halaman (tanpa framework).
// Prinsip teks: istilah teknis TETAP ditulis (supaya pembaca belajar istilahnya),
// tapi selalu disertai penjelasan awam (KAMUS di bawah, bisa diklik di halaman).
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const D = "/static/data/";
const fmt = (v, d = 3) => Number(v).toFixed(d);
const pct = v => Math.round(v * 100) + "%";
const CLS = { adc: "ADC", scc: "SCC" };
const FOLDNAME = f => `fold ${+f + 1}`; // tampil 1-5 (di kode/paper: fold 0-4)
let META, GAL = [], QUIZ = [], RES;
// Versi gratis (tanpa server): build_static.py menyetel LAB_STATIC, dan LIB berisi 200 gambar yang sudah
// dibuat model kita beserta skor aslinya. Di laptop LIB kosong dan gambar dibuat langsung oleh server.
let LIB = null;

// ------------------------------------------------------------------ kamus
const KAMUS = {
  sintetis: ["Synthetic image", "An image made by AI rather than photographed from a patient's slide. Think of it as a \"digital slide\"."],
  sd: ["Stable Diffusion", "A general-purpose AI that can make almost any image from a text description. In this study it got extra training so it could make lung histopathology images."],
  lora: ["LoRA (Low-Rank Adaptation)", "A cheap way to give a big AI extra training: only a small set of its \"settings\" gets changed. A bit like a general practitioner taking a short course in one specialty. There's one LoRA for ADC and one for SCC."],
  difusi: ["Diffusion model", "How the AI makes an image. It starts from pure random noise (like TV static) and cleans it up step by step until tissue appears."],
  seed: ["Seed (image number)", "The starting number for the random noise. The same seed with the same settings always gives exactly the same image, so results can be reproduced."],
  fold: ["Fold (model version)", "The patients were split into 5 groups. Each fold is one round where the AI learns from some patients and is tested on patients it hasn't seen. That gives 5 model versions, each trained on a different set of patients. The technique is called cross-validation. The paper numbers folds 0 to 4; this site shows them as 1 to 5."],
  prompt: ["Prompt", "The text instruction given to the image AI, for example \"H&E stained lung histopathology, adenocarcinoma, 20x magnification\"."],
  guidance: ["Guidance scale", "How closely the AI sticks to the prompt. Low values give it more freedom. High values make it follow more closely, but the colors can get oversaturated. 4.5 worked best in this study."],
  steps: ["Denoising steps", "How many times the AI cleans up the noise. More steps give a smoother image but take longer. The study used 25."],
  pemeriksa: ["Classifier (checker AI)", "An AI that sorts images into groups, here ADC or SCC. This one is an EfficientNet-B0 trained on real microscope photos. It runs check 1, and the way it \"sees\" images is also used to measure checks 2 and 3."],
  confidence: ["Confidence", "How sure the checker AI is about its answer, from 0 to 100%. Picture how sure a resident feels while reading a slide."],
  jarak: ["Feature distance (realism)", "The checker AI turns an image into a list of numbers that describe it (its features). A small distance means the image's features are close to real photos. Check 2 uses the average distance to the 5 closest real photos."],
  kemiripan: ["Similarity", "How alike two images are according to the checker AI (cosine similarity), from 0 to 100%. It compares tissue features, not individual pixels, so two images that look different can still score high."],
  ambang: ["Threshold", "The pass/fail cutoff. Here each cutoff was measured on real patient photos that weren't used for training. For check 2, an AI image can't look stranger than 95% of real photos."],
  training: ["Training data vs test data", "Training data are the photos the AI learns from. Test data are photos from other patients, kept aside for the exam. No patient appears in both, the same way exam questions shouldn't leak."],
  f1: ["Macro-F1", "One number (0 to 1) that sums up how precisely and how completely the AI recognizes each class, averaged over ADC and SCC. Higher is better."],
  auc: ["AUC (area under the ROC curve)", "The same AUC you know from ROC curves in diagnostic tests: how well two groups are separated across every cutoff. 0.5 is a coin flip, 1.0 is perfect."],
  recall: ["Recall (= sensitivity)", "Of all the real ADC cases, the share the AI correctly called ADC. It's the same thing as sensitivity in a diagnostic test."],
  p: ["p-value (Holm correction)", "The chance of seeing a difference this big if there were really no difference. Below 0.05 counts as significant. The Holm correction is used because many comparisons are made at once, which makes lucky findings easier to stumble on."],
  ci: ["95% confidence interval", "The range where the true value probably lies. It comes from a cluster bootstrap: patients are resampled thousands of times to see how stable the result is."],
  warna: ["Color normalization", "Matching the colors of AI images to the average color of real photos, a bit like standardizing H&E staining across labs. It tests whether the classifier learns from tissue shape or just from color."],
  kondisi: ["Setups C0 to C4", "Five data recipes for training the classifier. C0: real photos only. C1: plus unchecked AI images. C2: plus AI images that passed check 2. C3: plus images that passed checks 1 and 3. C4: plus images that passed all three. C1 to C4 each add 200 AI images per class per fold."],
};

// Tiga pemeriksaan. "good" = arah skor yang lolos.
const FILTERS = {
  a: { name: "Check 1 · Class consistency", plain: "Right cancer type?", color: "var(--fa)", lo: 0, hi: 1, good: "high",
       ends: ["0%", "100%"], show: pct,
       desc: (s, cls, t) => `The checker AI is <b>${pct(s)}</b> sure this is ${CLS[cls]} (confidence). It needs at least ${pct(t)} to pass.` },
  b: { name: "Check 2 · Realism", plain: "Does it look normal?", color: "var(--fb)", lo: 0.2, hi: 0.8, good: "low",
       ends: ["like real", "strange"], show: v => fmt(v, 2),
       desc: (s, cls, t) => `Distance to the 5 closest real photos: <b>${fmt(s, 2)}</b>. Lower looks more normal. The limit is ${fmt(t, 2)}.` },
  c: { name: "Check 3 · Memorization", plain: "Is it a copy?", color: "var(--fc)", lo: 0.5, hi: 1, good: "low",
       ends: ["50%", "100% (identical)"], show: pct,
       desc: (s, cls, t) => `At most <b>${pct(s)}</b> similar to any one photo the AI trained on. The limit is ${pct(t)}.` },
};

const GRADES = {
  terbaik: { label: `<svg class="gi" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 1.8l1.9 3.9 4.3.6-3.1 3 .7 4.3L8 11.6l-3.8 2 .7-4.3-3.1-3 4.3-.6z"/></svg>Best`, cls: "g-terbaik", say: "Passed all three checks and was used in the study." },
  bagus:   { label: `<svg class="gi" viewBox="0 0 16 16" aria-hidden="true"><path d="M3 8.5l3.2 3L13 4.5"/></svg>Good`, cls: "g-bagus", say: "Passed all three checks, so it's fit to use." },
  cek:     { label: `<svg class="gi" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 3v6.5M8 12.6v.4"/></svg>Borderline`, cls: "g-cek", say: "Failed one check." },
  buruk:   { label: `<svg class="gi" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8"/></svg>Poor`, cls: "g-buruk", say: "Failed two checks or more, so it was rejected." },
};
function gradeOf(pa, pb, pc, sel = []) {
  const fails = [pa, pb, pc].filter(v => !v).length;
  if (fails === 0) return sel.includes("C4") ? "terbaik" : "bagus";
  return fails === 1 ? "cek" : "buruk";
}

async function getJSON(f) { const r = await fetch(D + f); return r.json(); }

// ------------------------------------------------------------------ init
async function init() {
  setupNav(); setupKamus();
  [META, GAL, QUIZ, RES] = await Promise.all(
    ["meta.json", "gallery.json", "quiz.json", "results.json"].map(getJSON));
  if (window.LAB_STATIC) LIB = await getJSON("made.json");
  GAL.sort(() => Math.random() - .5); // tampilan "Semua" tercampur antar fold/kategori
  GAL.forEach(g => g.grade = gradeOf(g.pa, g.pb, g.pc, g.sel));
  setupStatus(); setupArc(); setupLearn(); setupFacts(); setupStory(); setupStudio(); setupGallery(); setupQuiz(); setupResults(); setupPath(); setupBand(); window.fxStart?.();
}

// ------------------------------------------------------------------ navigasi
// Menu HP + penanda bagian aktif: mahasiswa tahu sedang di bagian mana pada halaman yang panjang.
function setupNav() {
  const btn = $("#menu-btn"), nav = $("#site-nav");
  const set = open => { document.body.classList.toggle("nav-open", open); btn.setAttribute("aria-expanded", open); btn.textContent = open ? "Close" : "Menu"; };
  btn.onclick = () => set(!document.body.classList.contains("nav-open"));
  nav.addEventListener("click", e => { if (e.target.closest("a")) set(false); });
  document.addEventListener("keydown", e => { if (e.key === "Escape" && document.body.classList.contains("nav-open")) { set(false); btn.focus(); } });
  const links = new Map([...nav.querySelectorAll('a[href^="#"]')].map(a => [a.getAttribute("href").slice(1), a]));
  const io = new IntersectionObserver(es => es.forEach(e => {
    if (!e.isIntersecting) return;
    links.forEach(a => { a.classList.remove("on"); a.removeAttribute("aria-current"); });
    const a = links.get(e.target.id); if (a) { a.classList.add("on"); a.setAttribute("aria-current", "true"); }
  }), { rootMargin: "-45% 0px -50% 0px" });
  links.forEach((_, id) => { const sec = document.getElementById(id); if (sec) io.observe(sec); });
}

async function setupStatus() {
  const pill = $("#device-pill");
  if (!pill) return; // label status server dihapus dari header atas permintaan user
  try {
    const s = await (await fetch("/api/status")).json();
    if (s.device === "cuda") { pill.textContent = "● Ready · fast"; pill.title = "Server is using a GPU: " + s.gpu; pill.className = "pill pill-ok"; }
    else { pill.textContent = "● Ready · slow"; pill.title = "No GPU on the server: an image can take a few minutes"; pill.className = "pill pill-warn"; }
  } catch { pill.textContent = "● Server offline"; }
}

// ------------------------------------------------------------------ istilah (popover + kamus)
// kategori & tempat istilah muncul di web (untuk kartu glosarium)
const KCAT = {
  sintetis: ["Image making", "#galeri"], sd: ["Image making", "#tentang"], lora: ["Image making", "#tentang"],
  difusi: ["Image making", "#studio"], seed: ["Image making", "#studio"], prompt: ["Image making", "#studio"],
  guidance: ["Image making", "#studio"], steps: ["Image making", "#studio"],
  pemeriksa: ["Checks", "#mulai"], confidence: ["Checks", "#galeri"], jarak: ["Checks", "#galeri"],
  kemiripan: ["Checks", "#galeri"], ambang: ["Checks", "#mulai"],
  f1: ["Statistics", "#hasil"], auc: ["Statistics", "#hasil"], recall: ["Statistics", "#hasil"],
  p: ["Statistics", "#hasil"], ci: ["Statistics", "#hasil"],
  fold: ["Study design", "#studio"], training: ["Study design", "#tentang"], warna: ["Study design", "#hasil"],
  kondisi: ["Study design", "#hasil"],
};
const SECNAME = { "#studio": "Make an image", "#galeri": "Gallery", "#hasil": "Results", "#tentang": "How the study was done", "#mulai": "How this site works" };
const KCLS = { "Image making": "kc-img", "Checks": "kc-chk", "Statistics": "kc-stat", "Study design": "kc-des" };

function setupKamus() {
  const list = $("#kamus-list"), search = $("#kamus-search"), cats = $("#kamus-cats");
  let cat = "All", all = false;
  const more = $("#kamus-more"), FEW = 8;
  const abbr = t => t.replace(/\(.*?\)/g, "").trim().split(/[\s-]+/).filter(w => /^[A-Za-z0-9]/.test(w)).slice(0, 2).map(w => w[0]).join("").toUpperCase();
  const draw = () => {
    const q = (search.value || "").toLowerCase();
    const names = ["All", ...Object.keys(KCLS)];
    cats.innerHTML = names.map(n => `<button data-v="${n}" class="${n === cat ? "on" : ""}">${n}<span class="n">${n === "All" ? Object.keys(KAMUS).length : Object.values(KCAT).filter(c => c[0] === n).length}</span></button>`).join("");
    const hits = Object.entries(KAMUS)
      .filter(([k, [t, d]]) => (cat === "All" || KCAT[k][0] === cat) && (!q || (t + " " + d).toLowerCase().includes(q)));
    // Daftar dipendekkan hanya di tampilan awal (Semua, tanpa pencarian): 23 kartu sekaligus terlalu panjang di HP.
    const cut = !all && cat === "All" && !q && hits.length > FEW;
    more.hidden = !cut; more.textContent = `Show all ${hits.length} terms`;
    list.innerHTML = (cut ? hits.slice(0, FEW) : hits)
      .map(([k, [t, d]]) => {
        const [c, sec] = KCAT[k];
        return `<div class="kw ${KCLS[c]}" id="kw-${k}">
          <div class="kw-head"><span class="kw-ico">${abbr(t)}</span><b>${t}</b><span class="kw-cat">${c}</span></div>
          <p>${d}</p>
          <div class="kw-foot"><span>You'll see it in</span><a href="${sec}">${SECNAME[sec]} →</a></div>
        </div>`;
      }).join("") || `<p class="micro">No matching terms.</p>`;
  };
  search.oninput = draw;
  more.onclick = () => { all = true; draw(); };
  cats.onclick = e => { const b = e.target.closest("button"); if (b) { cat = b.dataset.v; draw(); } };
  draw();

  const pop = $("#pop");
  document.addEventListener("click", e => {
    const t = e.target.closest(".term");
    if (!t) { if (!e.target.closest("#pop")) pop.hidden = true; return; }
    e.preventDefault(); e.stopPropagation();
    const [title, def] = KAMUS[t.dataset.t] || ["?", ""];
    $("#pop-t").textContent = title; $("#pop-d").textContent = def;
    $("#pop-more").href = "#kw-" + t.dataset.t;
    pop.hidden = false;
    const r = t.getBoundingClientRect(), w = pop.offsetWidth;
    pop.style.left = Math.max(10, Math.min(window.innerWidth - w - 10, r.left + r.width / 2 - w / 2)) + "px";
    const below = r.bottom + 10 + pop.offsetHeight < window.innerHeight;
    pop.style.top = (below ? r.bottom + 10 : r.top - pop.offsetHeight - 10) + window.scrollY + "px";
  });
  document.addEventListener("keydown", e => { if (e.key === "Escape") pop.hidden = true; });
}

const CALM = matchMedia("(prefers-reduced-motion: reduce)");
const byGrade = (grade, cls) => GAL.filter(g => g.grade === grade && (!cls || g.cls === cls));
const galImg = g => `${D}gallery/${g.id}.jpg`;

// ------------------------------------------------------------------ hero: deretan slide melengkung
// Kartu ditempatkan di sisi dalam silinder (tepi lebih dekat ke mata). Geser = memutar silinder.
function setupArc() {
  const arc = $("#arc"), pause = $("#arc-pause");
  const adc = byGrade("terbaik", "adc"), scc = byGrade("terbaik", "scc"), bad = byGrade("buruk");
  const pics = [adc[0], scc[0], bad[0], adc[1], scc[1], adc[2], bad[1], scc[2]].filter(Boolean);
  const pic = g => `<button type="button" class="ac ac-pic" data-id="${g.id}" aria-label="${CLS[g.cls]} image made by AI, open its report"><img src="${galImg(g)}" alt="" draggable="false"><span class="gbadge ${GRADES[g.grade].cls}">${GRADES[g.grade].label}</span><b>${CLS[g.cls]}, made by AI</b></button>`;
  const f1 = Object.fromEntries(RES.metrics.filter(m => m.metric === "macro_f1").map(m => [m.cond, m.estimate]));
  const bars = Object.entries(f1).map(([c, v]) => `<i class="${c === "C2" ? "best" : ""}" style="height:${((v - .68) / .1 * 100).toFixed(0)}%"><em>${c}</em></i>`).join("");
  const info = [
    `<a class="ac ac-quiz" href="#kuis" draggable="false"><b>Real or AI?</b><span>10 images. Trust your eye.</span><i aria-hidden="true">?</i></a>`,
    `<a class="ac ac-f1" href="#hasil" draggable="false"><span>Best Macro-F1</span><b>${fmt(f1.C2, 3)}</b><div aria-hidden="true">${bars}</div></a>`,
    `<a class="ac ac-num" href="#galeri" draggable="false"><b>10,000</b><span>AI images made for the study</span></a>`,
    `<a class="ac ac-list" href="#story" draggable="false"><b>Three checks</b><span>Right type?</span><span>Looks normal?</span><span>Not a copy?</span></a>`,
  ];
  const order = []; // 2 foto, 1 kartu info, dst.
  for (let k = 0; k < 4; k++) order.push(...pics.slice(k * 2, k * 2 + 2).map(pic), info[k]);
  arc.innerHTML = order.join("");
  const cards = [...arc.children], N = cards.length, STEP = 13.5, SPAN = N * STEP;
  let off = 0, vel = 0, R = 900, held = false, over = false, stopped = CALM.matches, seen = true, target = null, last = 0, moved = 0;
  const size = () => { R = cards[0].offsetWidth * 4.75; place(); };
  const place = () => cards.forEach((c, i) => {
    let a = ((i * STEP + off + SPAN / 2) % SPAN + SPAN) % SPAN - SPAN / 2;
    const edge = Math.abs(a);
    c.style.transform = `translateZ(${R}px) rotateY(${-a}deg) translateZ(${-R}px)`;
    c.style.opacity = edge > 66 ? 0 : edge > 56 ? (66 - edge) / 10 : 1;
    c.style.visibility = edge > 66 ? "hidden" : "visible";
    c._a = a;
  });
  const tick = t => {
    const dt = Math.min((t - last) / 1000, .05); last = t;
    if (seen && !document.hidden && !held) {
      if (target !== null) { const d = target - off; off += d * Math.min(1, dt * 7); if (Math.abs(d) < .05) target = null; }
      else {
        const idle = stopped || over ? 0 : -3; // derajat per detik
        vel += (idle - vel) * Math.min(1, dt * 2.6); off += vel * dt;
      }
      place();
    }
    requestAnimationFrame(tick);
  };
  let x0 = 0, tx = 0;
  arc.onpointerdown = e => { if (e.button) return; held = true; target = null; moved = 0; x0 = e.clientX; tx = performance.now(); vel = 0; };
  addEventListener("pointermove", e => {
    if (!held) return;
    const dx = e.clientX - x0, now = performance.now(); x0 = e.clientX; moved += Math.abs(dx);
    if (moved > 6) arc.classList.add("drag");
    const deg = dx / R * 57.3; off += deg; vel = Math.max(-90, Math.min(90, deg / Math.max(.008, (now - tx) / 1000))); tx = now; place();
  });
  const drop = () => { if (!held) return; held = false; if (performance.now() - tx > 90) vel = 0; arc.classList.remove("drag"); };
  addEventListener("pointerup", drop); addEventListener("pointercancel", drop);
  arc.addEventListener("click", e => {
    if (moved > 6) { e.preventDefault(); moved = 0; return; }
    const c = e.target.closest(".ac-pic"); if (c) openDetail(GAL.find(g => g.id === c.dataset.id));
  });
  arc.onpointerenter = e => { if (e.pointerType === "mouse") over = true; };
  arc.onpointerleave = () => { over = false; };
  // Keyboard: kartu yang difokus diputar ke tengah.
  arc.addEventListener("focusin", e => { const c = e.target.closest(".ac"); if (c && c.matches(":focus-visible")) { over = true; target = off - c._a; } });
  arc.addEventListener("focusout", () => { over = false; });
  const label = () => { pause.textContent = stopped ? "Play" : "Pause"; pause.setAttribute("aria-pressed", stopped); };
  pause.onclick = () => { stopped = !stopped; label(); }; label();
  new IntersectionObserver(es => { seen = es[0].isIntersecting; }).observe(arc);
  addEventListener("resize", size); size();
  arc.classList.add("ready"); requestAnimationFrame(t => { last = t; tick(t); });
}

// ------------------------------------------------------------------ jalur belajar (bar bawah)
// Lima langkah; dicentang saat pembaca benar-benar melakukannya. Disimpan di browser pembaca saja.
const PATH = [
  { id: "studio", name: "Make an image", todo: "press the button once" },
  { id: "galeri", name: "Read a report", todo: "open any image" },
  { id: "belajar", name: "Tell ADC from SCC", todo: "answer the 6 cases" },
  { id: "kuis", name: "Real or AI", todo: "finish one round" },
  { id: "hasil", name: "See the results", todo: "read the first chart" },
];
const pathStore = { get(k) { try { return JSON.parse(localStorage.getItem(k)); } catch { return null; } }, set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* mode privat */ } } };
const pathDone = new Set(pathStore.get("lab-path") || []);
let drawPath = () => {};
function markStep(id) { if (pathDone.has(id)) return; pathDone.add(id); pathStore.set("lab-path", [...pathDone]); drawPath(id); }

function setupBand() {
  $$("#band .band-r").forEach((r, i) => { const s = GAL.slice(i * 14 + 20, i * 14 + 34).map(g => `<img src="${galImg(g)}" alt="" loading="lazy" draggable="false">`).join(""); r.innerHTML = s + s; });
}
function setupPath() {
  const bar = $("#path"), list = $("#path-steps"), fill = $("#path-fill"), count = $("#path-count"), next = $("#path-next");
  const secs = PATH.map(p => document.getElementById(p.id));
  const goTo = id => document.getElementById(id).scrollIntoView({ behavior: CALM.matches ? "auto" : "smooth" });
  list.innerHTML = PATH.map(p => `<li><button type="button" data-id="${p.id}"><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 8.5l3.2 3L13 4.5"/></svg>${p.name}</button></li>`).join("");
  const btns = $$("button", list);
  let at = -1;
  list.onclick = e => { const b = e.target.closest("button"); if (b) goTo(b.dataset.id); };
  drawPath = () => {
    btns.forEach(b => { const d = pathDone.has(b.dataset.id); b.classList.toggle("done", d);
      b.setAttribute("aria-label", PATH.find(p => p.id === b.dataset.id).name + (d ? ", done" : "")); });
    // Tombol menunjuk langkah belum selesai SESUDAH posisi baca; kalau tidak ada, yang terlewat sebelumnya.
    const after = PATH.find((p, i) => i > at && !pathDone.has(p.id)), n = after || PATH.find((p, i) => i !== at && !pathDone.has(p.id)) || PATH.find(p => !pathDone.has(p.id));
    const word = after ? "Next" : "Still to do";
    count.textContent = `${pathDone.size} of 5 done`;
    next.innerHTML = n ? `${word}<span>: ${n.name}</span>` : "Start over";
    next.setAttribute("aria-label", n ? `${word}: ${n.name}. To finish it, ${n.todo}` : "Start over");
    next.title = n ? `To finish this step, ${n.todo}` : "";
    next.onclick = () => { if (n) return goTo(n.id); pathDone.clear(); pathStore.set("lab-path", []); drawPath(); goTo(PATH[0].id); };
  };
  // Garis tipis di tepi atas = seberapa jauh halaman sudah dibaca, dari langkah pertama sampai terakhir.
  const move = () => {
    const y = innerHeight * .45, tops = secs.map(s => s.getBoundingClientRect().top);
    let i = 0; tops.forEach((t, k) => { if (t <= y) i = k; });
    fill.style.transform = `scaleX(${Math.max(0, Math.min(1, (y - tops[0]) / (secs[4].getBoundingClientRect().bottom - tops[0])))})`;
    btns.forEach((b, k) => { b.classList.toggle("here", k === i); k === i ? b.setAttribute("aria-current", "step") : b.removeAttribute("aria-current"); });
    const now = tops[0] > y ? -1 : i; if (now !== at) { at = now; drawPath(); }
    bar.classList.toggle("show", scrollY > innerHeight * .5);
  };
  let q = false; const req = () => { if (!q) { q = true; requestAnimationFrame(() => { q = false; move(); }); } };
  addEventListener("scroll", req, { passive: true }); addEventListener("resize", req);
  new IntersectionObserver((es, io) => { if (es.some(e => e.isIntersecting)) { markStep("hasil"); io.disconnect(); } }, { threshold: .6 }).observe($(".f1-card") || secs[4]);
  drawPath(); move();
}

// ------------------------------------------------------------------ mikroskop: belajar ADC vs SCC dari foto pasien asli
// Label = diagnosis di metadata LungHist700 (bukan tebakan AI).
const LEARN = {
  study: { adc: ["adc-1", "adc-2", "adc-3"], scc: ["scc-1", "scc-2", "scc-3"] },
  test: [["adc-4", "well"], ["adc-5", "well"], ["adc-6", "moderately"], ["scc-4", "moderately"], ["scc-5", "well"], ["scc-6", "moderately"]],
  text: {
    adc: ["Adenocarcinoma", ["Cells line up around open spaces, forming glands.", "There can be mucus inside the cells or the spaces.", "It often starts near the edge of the lung."], "The cells line up around open spaces."],
    scc: ["Squamous cell carcinoma", ["Cells pack into solid nests or sheets.", "Look for bright pink keratin, sometimes rolled into round pearls.", "Zoomed in, thin bridges can join neighboring cells."], "The cells pack into solid nests."],
  },
};
const START = { "scc-1": 9999 }; // mulai dari tepi kiri, tempat bulatan keratinnya terlihat
function setupLearn() {
  const view = $("#mic"), zoom = $("#mic-zoom"), panel = $("#mic-panel");
  let img = null, x = 0, y = 0, z = 1, w = 0, h = 0, D = 0;
  const fit = () => { D = view.clientWidth; h = D * 1.12 * z; w = h * 4 / 3; };
  const place = () => { const mx = (w - D) / 2, my = (h - D) / 2; x = Math.max(-mx, Math.min(mx, x)); y = Math.max(-my, Math.min(my, y));
    if (img) { img.style.width = w + "px"; img.style.height = h + "px"; img.style.transform = `translate(calc(-50% + ${x}px), calc(-50% + ${y}px))`; } };
  const setZoom = v => { const k = v / z; z = v; x *= k; y *= k; fit(); place(); zoom.value = v; view.style.touchAction = z > 1.05 ? "none" : "pan-y"; };
  zoom.oninput = () => setZoom(+zoom.value);
  let p = null;
  view.onpointerdown = e => { if (e.button) return; p = { id: e.pointerId, x: e.clientX, y: e.clientY }; view.setPointerCapture(e.pointerId); view.classList.add("grab"); };
  view.onpointermove = e => { if (!p || e.pointerId !== p.id) return; x += e.clientX - p.x; y += e.clientY - p.y; p.x = e.clientX; p.y = e.clientY; place(); };
  view.onpointerup = view.onpointercancel = () => { p = null; view.classList.remove("grab"); };
  view.onkeydown = e => { const m = { ArrowLeft: [40, 0], ArrowRight: [-40, 0], ArrowUp: [0, 40], ArrowDown: [0, -40] }[e.key]; if (!m) return; e.preventDefault(); e.stopPropagation(); x += m[0]; y += m[1]; place(); };
  addEventListener("resize", () => { fit(); place(); });

  // Ganti preparat: yang lama digeser keluar dari meja mikroskop, yang baru masuk.
  const load = (name, alt) => {
    const old = view.querySelector(".mic-slide:not(.out)"), s = document.createElement("div");
    s.className = "mic-slide in"; s.innerHTML = `<img src="/static/img/learn/${name}.jpg" alt="${alt}" draggable="false">`;
    img = s.firstChild; x = START[name] || 0; y = 0; z = 1; setZoom(1); view.append(s);
    const start = () => { s.getBoundingClientRect(); s.classList.remove("in"); if (old) { old.classList.add("out"); setTimeout(() => old.remove(), 520); } };
    img.complete ? start() : (img.onload = img.onerror = start);
  };

  let cls = "adc", n = { adc: 0, scc: 0 };
  const study = () => {
    const [full, list] = LEARN.text[cls];
    panel.innerHTML = `<div class="mic-tabs" role="group" aria-label="Cancer type"><button type="button" data-c="adc" aria-pressed="${cls === "adc"}">ADC</button><button type="button" data-c="scc" aria-pressed="${cls === "scc"}">SCC</button></div>
      <h3>${full}</h3><ul>${list.map(t => `<li>${t}</li>`).join("")}</ul>
      <div class="mic-act"><button type="button" class="hx-btn mic-main" data-do="test">Test me on 6 cases</button><button type="button" class="hx-btn hx-btn-2" data-do="more">Another ${CLS[cls]} photo</button></div>
      <p class="mic-note">Tumors that are poorly differentiated may show none of these. Pathologists then rely on special stains.</p>`;
  };
  const openStudy = c => { cls = c; load(LEARN.study[c][n[c]], `Real patient photo of ${CLS[c]}`); study(); };

  let cases, i, right;
  const ask = () => {
    load(cases[i][0], `Case ${i + 1}, real patient photo`);
    panel.innerHTML = `<p class="mic-count">Case ${i + 1} of ${cases.length}</p><h3>Is this ADC or SCC?</h3><p>Zoom in and move the slide around before you answer.</p>
      <div class="mic-act"><button type="button" class="hx-btn mic-main" data-a="adc">ADC</button><button type="button" class="hx-btn mic-main" data-a="scc">SCC</button></div>
      <button type="button" class="mic-link" data-do="study">Back to studying</button>`;
  };
  const answer = a => {
    const [name, grade] = cases[i], t = name.slice(0, 3), ok = a === t, last = i === cases.length - 1; right += ok;
    panel.innerHTML = `<p class="mic-count">Case ${i + 1} of ${cases.length}, ${right} right so far</p><h3>${ok ? "Right" : "Not this time"}, it's ${CLS[t]}.</h3>
      <p>${LEARN.text[t][2]} The dataset lists this one as ${grade} differentiated.</p>
      <div class="mic-act"><button type="button" class="hx-btn mic-main" data-do="${last ? "end" : "next"}">${last ? "See my score" : "Next case"}</button></div>`;
    panel.querySelector("button").focus({ preventScroll: true });
  };
  const end = () => {
    markStep("belajar");
    panel.innerHTML = `<p class="mic-count">Finished</p><h3>You got ${right} of ${cases.length} right.</h3><p>${right >= 5 ? "You're ready to judge what the AI makes." : "These are hard at first. Go back over the photos and try again."}</p>
      <div class="mic-act"><a class="hx-btn mic-main" href="#studio">Make an AI image</a><button type="button" class="hx-btn hx-btn-2" data-do="test">Try again</button></div>
      <button type="button" class="mic-link" data-do="study">Back to studying</button>`;
  };
  panel.onclick = e => {
    const b = e.target.closest("button"); if (!b) return;
    if (b.dataset.c) { if (b.dataset.c !== cls) { openStudy(b.dataset.c); panel.querySelector(`[data-c=${cls}]`).focus({ preventScroll: true }); } }
    else if (b.dataset.a) answer(b.dataset.a);
    else ({ more: () => { n[cls] = (n[cls] + 1) % 3; load(LEARN.study[cls][n[cls]], `Real patient photo of ${CLS[cls]}`); },
      test: () => { cases = [...LEARN.test].sort(() => Math.random() - .5); i = right = 0; ask(); }, next: () => { i++; ask(); }, end, study: () => openStudy(cls) })[b.dataset.do]?.();
  };
  openStudy("adc");
}

// ------------------------------------------------------------------ fakta: kalimat, tebakan, penjelajah spesimen
function setupFacts() {
  // Dinding jaringan: foto asli berbalik jadi gambar AI, lalu disaring. Tiap ubin = gambar galeri + foto asli terdekatnya.
  const wall = $("#wall"), txt = $("#wall-txt"), ctl = $("#wall-ctl"), tabs = $("#wall-tabs");
  const seenNN = new Set(), quota = { ttt: 60, ftt: 13, tft: 9, fft: 4, ftf: 2 }, T = [];
  for (const g of GAL) { const k = [g.pa, g.pb, g.pc].map(v => v ? "t" : "f").join(""); if (!quota[k] || seenNN.has(g.nn)) continue; quota[k]--; seenNN.add(g.nn); T.push(g); if (T.length === 72) break; }
  for (let i = T.length - 1, r = 7; i > 0; i--) { r = (r * 16807) % 2147483647; const j = r % (i + 1); [T[i], T[j]] = [T[j], T[i]]; } // acak tetap
  wall.innerHTML = T.map(g => `<div class="wt" data-id="${g.id}"><div><img src="${D}thumbs/${g.nn}.jpg" alt="" loading="lazy" draggable="false"><img src="${galImg(g)}" alt="" loading="lazy" draggable="false"></div></div>`).join("");
  const tiles = [...wall.children], on = { a: false, b: false, c: false }, NAMES = { a: "Right type", b: "Looks real", c: "Not a copy" };
  let stage = 0, guessed = false, from = null;
  // Semua perubahan menyebar seperti gelombang dari titik yang terakhir disentuh.
  const wave = () => { const W = wall.clientWidth, H = wall.clientHeight, p = from || { x: 0, y: H / 2 };
    tiles.forEach(t => t.style.setProperty("--d", Math.round(Math.hypot(t.offsetLeft + t.offsetWidth / 2 - p.x, t.offsetTop + t.offsetHeight / 2 - p.y) / Math.hypot(W, H) * 620) + "ms")); };
  const visible = () => tiles.filter(t => t.offsetParent !== null);
  const paint = () => { wave(); const vis = visible(); const ok = vis.filter(t => { const g = T[tiles.indexOf(t)]; return g.pa && g.pb && g.pc; }), need = Math.round(vis.length / 5), kept = new Set(Array.from({ length: need }, (_, i) => ok[Math.floor(i * ok.length / need)]));
    tiles.forEach((t, i) => { const g = T[i], fail = ["a", "b", "c"].some(k => on[k] && !g["p" + k]);
      t.classList.toggle("ai", stage > 0); t.classList.toggle("drop", stage === 2 && fail);
      t.classList.toggle("dim", stage === 3 && guessed && !kept.has(t)); });
    return vis; };
  const COPY = [
    () => ["It began with real photos from 40 patients", "Press any photo to see an AI image that resembles it."],
    () => ["Then the AI made 10,000 images of its own", "Every photo has turned into an AI image. Press one to open its report."],
    vis => { const left = vis.filter(t => !t.classList.contains("drop")).length, any = on.a || on.b || on.c;
      return ["You run the checks", any ? `${left} of these ${vis.length} images are still in.` : "Switch on a check and watch which images fall."]; },
    () => guessed ? ["Only 200 made it", "The other 800, four in every five, were left out."] : ["In each round, the AI made 1,000 images per cancer type", "How many went on to train the classifier?"],
  ];
  const render = () => { const vis = paint(), [h, p] = COPY[stage](vis);
    txt.innerHTML = `<h2>${h}</h2><p>${p}</p>`; window.fxWords?.(txt.firstChild); [...tabs.children].forEach((b, i) => b.setAttribute("aria-pressed", i === stage)); };
  const controls = () => {
    ctl.innerHTML = stage === 0 ? `<button type="button" class="hx-btn mic-main" data-go="1">Let the AI learn</button>`
      : stage === 1 ? `<button type="button" class="hx-btn mic-main" data-go="2">Check them</button>`
      : stage === 2 ? ["a", "b", "c"].map(k => `<button type="button" class="wall-sw" role="switch" aria-checked="${on[k]}" data-k="${k}"><i></i>${NAMES[k]}</button>`).join("") + `<button type="button" class="hx-btn mic-main" data-go="3">See what was kept</button>`
      : guessed ? `<button type="button" class="hx-btn mic-main" data-go="0">Start again</button>` : [200, 500, 900].map(v => `<button type="button" class="hx-btn wall-g" data-g="${v}">${v}</button>`).join(""); };
  const go = s => { stage = s; if (s === 0) { guessed = false; on.a = on.b = on.c = false; } tiles.forEach(t => t.classList.remove("solo")); controls(); render(); };
  ctl.onclick = e => { const b = e.target.closest("button"); if (!b) return; from = null;
    if (b.dataset.go) { go(+b.dataset.go); ctl.querySelector("button").focus({ preventScroll: true }); }
    else if (b.dataset.k) { const k = b.dataset.k; on[k] = !on[k]; b.setAttribute("aria-checked", on[k]); render(); }
    else { guessed = true; const g = +b.dataset.g; controls(); render(); if (g !== 200) txt.querySelector("p").textContent = `You said ${g}. The other 800, four in every five, were left out.`; ctl.querySelector("button").focus({ preventScroll: true }); } };
  tabs.onclick = e => { const b = e.target.closest("button"); if (b) { from = null; go([...tabs.children].indexOf(b)); } };
  wall.onclick = e => { const t = e.target.closest(".wt"); if (!t || t.classList.contains("drop")) return;
    if (stage === 0) { t.style.setProperty("--d", "0ms"); t.classList.toggle("solo"); } else openDetail(GAL.find(g => g.id === t.dataset.id)); };
  // Kaca pembesar: ubin di dekat kursor membesar.
  if (matchMedia("(hover: hover) and (pointer: fine)").matches && !CALM.matches) { let ev = null;
    wall.onpointermove = e => { if (!ev) requestAnimationFrame(() => { const r = wall.getBoundingClientRect(), x = ev.clientX - r.left, y = ev.clientY - r.top; ev = null; from = { x, y };
      tiles.forEach(t => { const s = t.offsetWidth, dx = t.offsetLeft + s / 2 - x, dy = t.offsetTop + s / 2 - y, k = Math.max(0, 1 - Math.hypot(dx, dy) / (s * 2.1));
        t.style.transform = k ? `translate(${dx * k * .35}px, ${dy * k * .35}px) scale(${1 + k * .6})` : ""; t.style.zIndex = Math.round(k * 10); }); }); ev = e; };
    wall.onpointerleave = () => tiles.forEach(t => { t.style.transform = ""; t.style.zIndex = ""; }); }
  let rs; addEventListener("resize", () => { clearTimeout(rs); rs = setTimeout(render, 200); });
  go(0);
  new IntersectionObserver((es, io) => { if (es.some(x => x.isIntersecting)) { wave(); wall.classList.add("in"); io.disconnect(); } }, { threshold: .2 }).observe(wall);

  // F3: penjelajah spesimen. Contoh nyata dari galeri, skor dan batasnya asli.
  const find = (a, b, c) => GAL.find(g => g.pa === a && g.pb === b && g.pc === c);
  const set = [[byGrade("terbaik", "adc")[3], "It passed all three", "The checker AI recognizes the cancer type, the tissue looks normal, and it isn't a copy. This one could be used."],
    [find(false, true, true), "Wrong cancer type", "The tissue looks normal, but the checker AI isn't sure enough that it's the type we asked for. Rejected."],
    [find(true, false, true), "It looks too strange", "The cancer type is right, but the image sits too far from real photos. Rejected."],
    [find(false, true, false), "Too close to a real photo", "It resembles a training photo too much, and the cancer type isn't clear either. Rejected."]].filter(x => x[0]);
  const pics = $("#spec-pick"), view = $("#spec-view"), rows = $("#spec-rows"), K = ["a", "b", "c"];
  pics.innerHTML = set.map(([g], i) => `<button type="button" aria-label="Image ${i + 1}"><img src="${galImg(g)}" alt=""></button>`).join("");
  rows.innerHTML = K.map(k => `<div><span>${FILTERS[k].plain}</span><b></b><i><s></s><u></u></i></div>`).join("");
  let cur = -1;
  const show = i => { if (i === cur) return; cur = i; const [g, h, t] = set[i], sc = galScores(g);
    [...pics.children].forEach((b, j) => b.setAttribute("aria-pressed", j === i));
    const old = view.querySelectorAll("img"); view.insertAdjacentHTML("afterbegin", `<img src="${galImg(g)}" alt="${CLS[g.cls]} tissue made by AI">`);
    if (old.length) view.append(view.firstChild); old.forEach(o => setTimeout(() => o.remove(), 520));
    $("#spec-tag").textContent = `${CLS[g.cls]}, made by AI`; $("#spec-h").textContent = h; $("#spec-t").textContent = t;
    $("#spec-cap").textContent = `In the picture: ${CLS[g.cls]} tissue made by AI, not taken from a patient.`;
    [...rows.children].forEach((r, j) => { const k = K[j], f = FILTERS[k], pos = v => Math.max(2, Math.min(100, (v - f.lo) / (f.hi - f.lo) * 100));
      r.classList.toggle("no", !sc[k].pass); r.querySelector("b").textContent = `${f.show(sc[k].score)}, ${sc[k].pass ? "pass" : "fail"}`;
      r.querySelector("s").style.transform = `scaleX(${pos(sc[k].score) / 100})`; r.querySelector("u").style.left = pos(sc[k].thr) + "%"; });
    $("#spec-open").onclick = () => openDetail(g); };
  pics.onclick = e => { const b = e.target.closest("button"); if (b) show([...pics.children].indexOf(b)); };
  show(0);
}

// ------------------------------------------------------------------ cerita scroll: noise -> jaringan -> 3 cek -> dipakai
// Frame & skor asli dari model (webapp/make_story_frames.py). Posisi scroll = posisi cerita, scroll tidak dibajak.
// Ornamen bertema: kelenjar ADC (sel berbaris mengelilingi rongga) dan keratin pearl SCC (lingkaran berlapis), digambar dari kode.
const wob = (i, k) => Math.sin(i * 12.9898 + k * 78.233) * .5 + .5; // variasi tetap, supaya bentuknya organik tapi tidak berubah tiap dibuka
function glandSVG(n = 34) {
  let s = ""; for (let i = 0; i < n; i++) { const h = 74 + wob(i, 1) * 26, w = 300 * 2 * Math.PI / n * .93, y = -300 - h + wob(i, 2) * 10;
    s += `<g class="gc" transform="rotate(${(i * 360 / n).toFixed(1)})"><rect x="${(-w / 2).toFixed(1)}" y="${y.toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" rx="19"/><ellipse cx="0" cy="${(y + 28 + wob(i, 3) * 9).toFixed(1)}" rx="${(11 + wob(i, 4) * 4).toFixed(1)}" ry="${(15 + wob(i, 5) * 5).toFixed(1)}"/></g>`; }
  return `<svg viewBox="-410 -410 820 820">${s}</svg>`;
}
function pearlSVG() {
  let s = ""; for (let k = 0; k < 8; k++) { const R = 26 + k * 21, pts = Array.from({ length: 48 }, (_, i) => { const a = i / 48 * 2 * Math.PI, q = R * (1 + .05 * Math.sin(a * 3 + k) + .04 * Math.sin(a * 5 - k * 2)); return `${(Math.cos(a) * q).toFixed(1)} ${(Math.sin(a) * q).toFixed(1)}`; });
    s += `<path d="M${pts.join("L")}Z"/>`;
    if (k > 1) for (let i = 0; i < k + 1; i++) { const d = i * 360 / (k + 1) + k * 37; s += `<ellipse cx="0" cy="${-R - 10}" rx="11" ry="4.5" transform="rotate(${d})"/>`; } }
  return `<svg viewBox="-200 -200 400 400">${s}</svg>`;
}
async function setupStory() {
  const root = $("#story"), main = $("#story-main"), S = "/static/img/story/";
  const st = await (await fetch(S + "story.json")).json();
  main.innerHTML = st.steps.map((_, i) => `<img src="${S}${String(i).padStart(2, "0")}.jpg" alt="">`).join("");
  $("#story-ring").innerHTML = glandSVG(); $("#story-strip").innerHTML = main.innerHTML;
  const LOOSE = [[7, 17, 64], [31, 9, 40], [41, 88, 56], [20, 92, 34], [95, 14, 48], [97, 82, 70], [3, 62, 30]]; // x%, y%, ukuran
  $("#story-orn").innerHTML = `<div class="orn-pearl">${pearlSVG()}</div>` + LOOSE.map(([x, y, s]) => `<i style="left:${x}%;top:${y}%;width:${s}px;height:${s}px"></i>`).join("");
  const ring = $("#story-ring svg"), ringCells = $$(".gc", ring), pearl = $(".orn-pearl svg"), loose = $$("#story-orn i"), strip = [...$("#story-strip").children];
  const frames = [...main.children], steps = $$(".st", root), n = frames.length;
  const good = byGrade("terbaik").slice(6, 11), bad = byGrade("buruk").slice(2, 5);
  const cells = [good[0], bad[0], good[1], good[2], null, bad[1], bad[2], good[3], good[4]];
  $("#story-grid").innerHTML = cells.map(g => g
    ? `<div class="${g.grade === "buruk" ? "no" : "yes"}"><img src="${galImg(g)}" alt="" loading="lazy">${g.grade === "buruk" ? GRADES.buruk.label.split("</svg>")[0] : GRADES.bagus.label.split("</svg>")[0]}</svg></div>` : `<div class="yes mid"><svg viewBox="0 0 16 16"><path d="M3 8.5l3.2 3L13 4.5"/></svg></div>`).join("");
  const pos = (k, v) => (v - FILTERS[k].lo) / (FILTERS[k].hi - FILTERS[k].lo) * 100;
  $("#story-checks").innerHTML = ["a", "b", "c"].map(k => { const f = FILTERS[k], s = st.scores[k];
    return `<div class="sc"><span>${f.plain}</span><b>${f.show(s.score)}</b><div><i style="--w:${Math.max(3, Math.min(100, pos(k, s.score)))}%"></i><u style="left:${pos(k, s.thr)}%"></u></div><small>${f.good === "high" ? "needs at least" : "limit"} ${f.show(s.thr)}</small></div>`; }).join("");
  const rows = $$(".sc", root), cap = $("#story-cap"), stage = $("#story-stage"), clamp = v => Math.max(0, Math.min(1, v));
  const paint = p => {
    const fi = Math.round(clamp(p / .34) * (n - 1));
    frames.forEach((f, i) => f.classList.toggle("on", i === fi));
    strip.forEach((f, i) => { f.classList.toggle("seen", i <= fi); f.classList.toggle("cur", i === fi); });
    ringCells.forEach((c, i) => c.classList.toggle("lit", i < p * ringCells.length));
    if (document.documentElement.classList.contains("fx-on")) { ring.style.transform = `rotate(${p * 150}deg)`; pearl.style.transform = `rotate(${-p * 200}deg)`;
      loose.forEach((c, i) => c.style.translate = `0 ${((.5 - p) * (70 + i % 3 * 90)).toFixed(1)}px`); }
    const c = clamp((p - .4) / .26), g = clamp((p - .74) / .16), ease = 1 - Math.pow(1 - g, 3);
    rows.forEach((r, i) => r.classList.toggle("on", c > i / 3 + .02));
    stage.classList.toggle("checking", p > .38 && p < .73);
    stage.classList.toggle("sorted", g > .85);
    main.style.transform = `scale(${1 - ease * (1 - .322)})`;
    main.style.borderRadius = `${18 + ease * 16}px`;
    $("#story-grid").style.opacity = g;
    const k = p < .38 ? 0 : p < .73 ? 1 : 2;
    steps.forEach((s, i) => { s.classList.toggle("on", i === k); s.setAttribute("aria-current", i === k ? "step" : "false"); });
    $("#story-bar").style.transform = `scaleY(${p})`;
    cap.textContent = k === 0 ? `Step ${st.steps[fi]} of 25` : k === 1 ? "Passed all three" : "6 kept, 3 left out";
    cap.classList.toggle("hide", k === 1 && c < .72);
  };
  const range = () => root.offsetHeight - $(".story-pin").offsetHeight;
  const TOP = 64;
  const onScroll = () => paint(clamp((TOP - root.getBoundingClientRect().top) / Math.max(1, range())));
  let q = false; addEventListener("scroll", () => { if (!q) { q = true; requestAnimationFrame(() => { q = false; onScroll(); }); } }, { passive: true });
  addEventListener("resize", onScroll); onScroll();
  const jump = at => scrollTo({ top: root.getBoundingClientRect().top + scrollY - TOP + range() * at, behavior: CALM.matches ? "auto" : "smooth" });
  steps.forEach(s => s.onclick = () => jump(+s.dataset.at));
  strip.forEach((f, i) => f.onclick = () => jump(.34 * i / (n - 1)));
}

// ------------------------------------------------------------------ studio
function segValue(name) { return $(`.seg[data-name=${name}] button.on`).dataset.v; }
function setSeg(name, v) { $$(`.seg[data-name=${name}] button`).forEach(b => { const on = b.dataset.v === String(v); b.classList.toggle("on", on); b.setAttribute("aria-pressed", on); });
  if (name === "cls") { if (!$("#go").disabled) goLabel(); playShape(v); } }
function goLabel() { $("#go").textContent = `${LIB ? "Show me" : "Make"} an ${CLS[segValue("cls")]} image`; }

// ------------------------------------------------------------------ area tunggu: sel yang menyusun diri sesuai jenis kanker
// ADC = sel berbaris mengelilingi rongga; SCC = sel menggerombol padat. Kursor/jari mendorong sel; saat gambar dibuat, sel berpusar.
let playShape = () => {}, playShake = () => {};
function setupPlay() {
  const box = $("#play"), cv = $("canvas", box), g = cv.getContext("2d"), live = document.documentElement.classList.contains("fx-on"), slide = $("#slide");
  const TXT = { adc: ["ADC cells line up around open spaces", 1.3, .92, "#e6c6e4", "#b98cc4"], scc: ["SCC cells pack together in solid nests", 1.08, 1, "#f1c3d3", "#cf8ba6"] };
  let W = 0, H = 0, r = 12, cls = segValue("cls"), C = [], seen = false, last = 0, px = -999, py = -999, grab = 0;
  const targets = () => { const h = H - $(".play-txt", box).offsetHeight - 40, m = Math.min(W, h), T = [];
    r = Math.max(8, Math.min(15, m / 34));
    const glands = [[.27, .3, .17], [.7, .34, .23], [.4, .76, .2], [.83, .8, .13]].map(([x, y, q]) => [x * W, 14 + y * h, q * m]);
    const adc = glands.flatMap(([x, y, R]) => { const n = Math.floor(2 * Math.PI * R / (r * 2)); return Array.from({ length: n }, (_, i) => { const a = i / n * 2 * Math.PI, q = R * (1 + .07 * Math.sin(a * 3 + x)); return [x + Math.cos(a) * q, y + Math.sin(a) * q, a]; }); });
    if (cls === "adc") return adc;
    const n = adc.length, nests = [[.33, .36, .56], [.72, .68, .44]]; // dua sarang padat, susunan sarang lebah
    nests.forEach(([x, y, f], k) => { const need = k ? n - T.length : Math.round(n * f), P = []; for (let a = -14; a < 15; a++) for (let b = -14; b < 15; b++) { const X = (a + (b & 1) / 2) * r * 2.12, Y = b * r * 1.86; P.push([X, Y, Math.hypot(X * .86, Y) + 9 * Math.sin(Math.atan2(Y, X) * 3)]); }
      P.sort((p, q) => p[2] - q[2]).slice(0, need).forEach(([X, Y]) => T.push([x * W + X, 14 + y * h + Y, wob(X, Y) * 6])); });
    return T; };
  const aim = () => { const T = targets(); C = T.map((t, i) => ({ x: t[0], y: t[1], a: t[2], vx: 0, vy: 0, w: wob(i, 7) * 6.28, ...(C[i] && { x: C[i].x, y: C[i].y, vx: C[i].vx, vy: C[i].vy, a: C[i].a }), tx: t[0], ty: t[1], ta: t[2] })); };
  const draw = () => { const [, ex, ey, fill, line] = TXT[cls]; g.clearRect(0, 0, W, H); g.lineWidth = 1.4;
    for (const c of C) { g.save(); g.translate(c.x, c.y); g.rotate(c.a); g.beginPath(); g.ellipse(0, 0, r * ex, r * ey, 0, 0, 6.283); g.fillStyle = fill; g.fill(); g.strokeStyle = line; g.stroke();
      g.beginPath(); g.ellipse(cls === "adc" ? r * .35 : 0, 0, r * .46, r * .4, 0, 0, 6.283); g.fillStyle = "#4b2c7d"; g.fill(); g.restore(); } };
  const still = () => { C.forEach(c => { c.x = c.tx; c.y = c.ty; c.a = c.ta; }); draw(); };
  const tick = t => { if (!seen || !cv.isConnected) { last = 0; seen = false; return; } const dt = last ? Math.min((t - last) / 1000, .033) : .016; last = t; const spin = slide.classList.contains("loading"), cx = W / 2, cy = (H - 60) / 2;
    for (const c of C) { c.w += dt * 1.6;
      if (spin) { const dx = c.x - cx, dy = c.y - cy, d = Math.hypot(dx, dy) || 1, R = Math.min(W, H) * (.12 + .28 * (Math.sin(c.w * .7) * .5 + .5)); c.vx += (-dy / d * 520 - dx / d * (d - R) * 9) * dt; c.vy += (dx / d * 520 - dy / d * (d - R) * 9) * dt; c.a += dt * 5; }
      else { c.vx += (c.tx + Math.cos(c.w) * 2.5 - c.x) * 30 * dt; c.vy += (c.ty + Math.sin(c.w) * 2.5 - c.y) * 30 * dt; c.a += Math.atan2(Math.sin(c.ta - c.a), Math.cos(c.ta - c.a)) * Math.min(1, dt * 5); }
      const dx = c.x - px, dy = c.y - py, d = Math.hypot(dx, dy) || 1; if (d < 95) { const f = (1 - d / 95) * 5200 * dt; c.vx += dx / d * f; c.vy += dy / d * f; }
      const k = Math.exp(-dt * (spin ? 1.6 : 4.2)); c.vx *= k; c.vy *= k; c.x += c.vx * dt; c.y += c.vy * dt; }
    draw(); requestAnimationFrame(tick); };
  playShape = v => { if (!cv.isConnected) return; cls = v; $("b", box).textContent = TXT[v][0]; aim(); live ? playShake(260) : still(); };
  playShake = (f = 620) => { if (!cv.isConnected) return; C.forEach(c => { const a = Math.random() * 6.283; c.vx += Math.cos(a) * f * Math.random(); c.vy += Math.sin(a) * f * Math.random(); }); };
  if (!live) { playShake = () => {}; $("p", box).textContent = "Pick a type and see how its cells are arranged."; }
  const size = () => { if (!cv.isConnected || !box.clientWidth) return; const d = Math.min(devicePixelRatio || 1, 2); W = box.clientWidth; H = box.clientHeight; cv.width = W * d; cv.height = H * d; g.setTransform(d, 0, 0, d, 0, 0); aim(); live ? draw() : still(); };
  $("b", box).textContent = TXT[cls][0]; new ResizeObserver(size).observe(box); size(); if (!live) return;
  const at = e => { const q = box.getBoundingClientRect(); px = e.clientX - q.left; py = e.clientY - q.top; };
  box.onpointermove = at; box.onpointerdown = e => { at(e); C.forEach(c => { const dx = c.x - px, dy = c.y - py, d = Math.hypot(dx, dy) || 1, f = 900 * Math.max(0, 1 - d / 260); c.vx += dx / d * f; c.vy += dy / d * f; }); };
  box.onpointerleave = box.onpointercancel = () => { px = py = -999; };
  new IntersectionObserver(es => { const v = es[0].isIntersecting; if (v && !seen) { seen = true; requestAnimationFrame(tick); } seen = v; }).observe(box);
}

function setupStudio() {
  $$(".seg").forEach(seg => seg.addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b) return; setSeg(seg.dataset.name, b.dataset.v);
  }));
  if (LIB) return setupLibrary();
  for (const id of ["cfg", "steps"]) $("#" + id).addEventListener("input", e => $(`#${id}-out`).textContent = e.target.value);
  $("#dice").onclick = () => { $("#seed").value = Math.floor(Math.random() * 2_000_000_000); playShake(); };
  $("#go").onclick = runGenerate; setupPlay();
}

// Versi gratis: nomor gambar memilih salah satu gambar yang sudah jadi. Fold/magnification hanya
// membatasi pilihan kalau pengunjung memang menyentuhnya; selain itu mengikuti gambar yang terpilih.
function setupLibrary() {
  let fixed = false; const seed = $("#seed");
  const show = m => { seed.value = m.seed; setSeg("fold", m.fold); setSeg("mag", m.mag); };
  const pick = () => { const c = segValue("cls"), P = LIB.filter(m => m.cls === c && m.seed !== +seed.value && (!fixed || (m.fold === +segValue("fold") && m.mag === segValue("mag")))); if (P.length) show(P[Math.floor(Math.random() * P.length)]); };
  $$(".seg").forEach(g => g.addEventListener("click", e => { if (!e.target.closest("button")) return; if (g.dataset.name !== "cls") fixed = true; pick(); }));
  $("#dice").onclick = () => { pick(); playShake(); };
  show(LIB.find(m => m.seed === 1000000)); goLabel(); $("#go").onclick = runGenerate; setupPlay();
}
async function openMade(m) {
  const at = s => `${D}made/${m.seed}${s}.jpg`, out = { image: at(""), steps: m.steps, scores: m.scores, snaps: m.snaps.map(s => ({ step: s, image: at("_s" + s) })) };
  const load = src => new Promise((ok, no) => { const i = new Image(); i.onload = ok; i.onerror = () => no(new TypeError("img")); i.src = src; });
  await Promise.all([load(out.image), ...out.snaps.map(s => load(s.image)), new Promise(r => setTimeout(r, 1200))]);
  return out;
}

async function runGenerate() {
  const made = LIB && LIB.find(m => m.seed === +$("#seed").value);
  const body = made ? { ...made } : {
    fold: +segValue("fold"), cls: segValue("cls"), mag: segValue("mag"),
    seed: +$("#seed").value, cfg: +$("#cfg").value, steps: +$("#steps").value,
  };
  const btn = $("#go"), slide = $("#slide"), box = $("#slide-img");
  btn.disabled = true; btn.textContent = made ? "Opening the image…" : "Making the image…";
  slide.classList.add("loading"); box.dataset.msg = made ? "Opening the image…" : `Cleaning up the noise (${body.steps} steps)…`;
  if (!box.querySelector(".scan")) box.insertAdjacentHTML("beforeend", '<div class="scan"></div>');
  const t0 = performance.now();
  try {
    let out;
    if (made) out = await openMade(made);
    else {
      const r = await fetch("/api/generate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
      out = await r.json();
    }
    const sec = ((performance.now() - t0) / 1000).toFixed(0);
    box.innerHTML = `<img src="${out.image}" alt="AI-made image"><span class="im-tag">${CLS[body.cls]}, made by AI</span>`;
    $("#pic-cap").hidden = false; $("#pic-cap").textContent = `In the picture: ${CLS[body.cls]} tissue made by AI, not taken from a patient. Use it to learn, not to diagnose.`;
    $("#slide-meta").textContent = `${CLS[body.cls]} · ${FOLDNAME(body.fold)} · seed ${body.seed} · ${made ? "made earlier" : `done in ${sec} s`}`;
    $("#denoise").hidden = false;
    $("#strip").innerHTML = out.snaps.map(s => `<figure><img src="${s.image}" alt=""><figcaption>step ${s.step}</figcaption></figure>`).join("")
      + `<figure><img src="${out.image}" alt=""><figcaption>final (${out.steps})</figcaption></figure>`;
    const big = box.querySelector("img");
    $$("#strip figure").forEach(f => {
      f.tabIndex = 0;
      f.onpointerenter = f.onfocus = () => { big.src = f.querySelector("img").src; };
    });
    $("#strip").onpointerleave = $("#strip").onfocusout = () => { big.src = out.image; };
    renderReport(out.scores, body, out.image); markStep("studio");
    $("#go-note").textContent = "Press New number or switch cancer type, then compare the reports.";
    $("#report").scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (e) {
    // Pesan untuk orang awam: sebut masalahnya dan apa yang bisa dilakukan, bukan pesan teknis mentah.
    const offline = e instanceof TypeError;
    box.innerHTML = `<div class="placeholder"><p><b>The image couldn't be ${made ? "opened" : "made"}.</b><br>${made ? "Check your internet connection and press the button again." : offline
      ? "The image server isn't reachable right now. It runs on the author's laptop, so it may be switched off. You can still browse the gallery and take the quiz."
      : "Something went wrong on the server (" + e.message + "). Wait a moment and press the button again."}</p></div>`;
  } finally {
    btn.disabled = false; goLabel(); slide.classList.remove("loading");
  }
}

function filterCards(sc, cls) {
  return ["a", "b", "c"].map(k => {
    const f = FILTERS[k], s = sc[k];
    const pos = v => Math.max(0, Math.min(100, (v - f.lo) / (f.hi - f.lo) * 100));
    const t = pos(s.thr);
    const zone = f.good === "high" ? `left:${t}%;right:0` : `left:0;width:${t}%`;
    return `<div class="fcard" style="--fc-color:${f.color}">
      <div><span class="fc-name">${f.name}</span><h4>${f.plain}</h4></div>
      <span class="verdict ${s.pass ? "v-ok" : "v-bad"}">${s.pass ? "✓ Passed" : "✕ Failed"}</span>
      <p>${f.desc(s.score, cls, s.thr)}</p>
      <div class="gauge">
        <div class="track"><div class="zone" style="${zone}"></div></div>
        <div class="thr" style="left:${t}%"><span>limit ${f.show(s.thr)}</span></div>
        <div class="val ${s.pass ? "ok" : "bad"}" style="left:${pos(s.score)}%"></div>
        <span class="lo">${f.ends[0]}</span><span class="hi">${f.ends[1]}</span>
      </div></div>`;
  }).join("");
}

function compareHTML(syn, nn) {
  return `<div class="compare" style="--x:50%">
      <img src="${D}thumbs/${nn}.jpg" alt="real photo"><img class="top" src="${syn}" alt="AI image">
      <div class="handle"></div><span class="cl l">AI IMAGE</span><span class="cl r">CLOSEST REAL PHOTO</span>
      <input type="range" min="0" max="100" value="50" aria-label="drag to compare"
        oninput="this.parentNode.style.setProperty('--x', this.value + '%')">
    </div>`;
}

function simText(c, thr) {
  if (c > thr) return "Too close to one training photo, past the limit measured on other patients' photos. It counts as a likely copy, so check 3 failed.";
  if (c > thr - 0.1) return "Fairly close to one training photo, but still under the copy limit.";
  return "Similar kind of tissue, but not a copy of a training photo.";
}

function simBlock(src, nn, c, thr) {
  return `<p class="nn-title">Drag the white line to compare with the closest real photo</p>
    ${compareHTML(src, nn)}
    <div class="sim-meter"><span class="big">${pct(c)}</span>
      <p><b>Similarity</b> (<button class="term" data-t="kemiripan">what is this?</button>) to the closest training photo.<br>${simText(c, thr)}</p></div>`;
}

function renderReport(sc, req, src) {
  $("#report").hidden = false;
  const rep = $("#report"); rep.classList.remove("in"); void rep.offsetWidth; rep.classList.add("in");
  const g = gradeOf(sc.a.pass, sc.b.pass, sc.c.pass), gr = GRADES[g];
  $("#report .card-title").innerHTML = `Check report <span class="${gr.cls}" style="margin-left:8px"><span class="gbadge">${gr.label}</span></span>`;
  $("#report-sum").textContent = gr.say;
  $("#filters").innerHTML = filterCards(sc, req.cls);
  $("#nn").innerHTML = simBlock(src, sc.nn_patch, sc.c.score, sc.c.thr);
}

// ------------------------------------------------------------------ galeri
function galScores(g) {
  const t = META.folds[g.fold], tag = CLS[g.cls];
  return {
    a: { score: g.a, thr: t["a_conf_" + tag], pass: g.pa },
    b: { score: g.b, thr: t["b_knn_" + tag], pass: g.pb },
    c: { score: g.c, thr: t.c_maxsim, pass: g.pc },
  };
}

function miniStat(k, label, score, thr, pass) {
  const f = FILTERS[k], pos = v => Math.max(0, Math.min(100, (v - f.lo) / (f.hi - f.lo) * 100));
  return `<div class="ts ${pass ? "" : "x"}" title="${f.name} (${f.plain}): ${f.show(score)}, limit ${f.show(thr)}">
    <span>${label}</span><b>${f.show(score)}</b>
    <div class="minibar"><i style="width:${pos(score)}%"></i><u style="left:${pos(thr)}%"></u></div></div>`;
}

function tileHTML(g, i) {
  const gr = GRADES[g.grade], sc = galScores(g);
  const why = [["a", "type"], ["b", "realism"], ["c", "copy"]].filter(([k]) => !g["p" + k]).map(x => x[1]);
  const status = why.length ? `<span class="tf-k">Failed</span><b class="tf-bad">${why.join(", ")}</b>`
    : `<span class="tf-k">Passed</span><b class="tf-ok">3/3 checks</b>`;
  return `<button class="tile ${gr.cls}" data-id="${g.id}" style="--d:${i < 0 ? -1 : Math.min(i, 12) * 28}ms">
    <div class="tile-head">
      <div><span class="th-k">Cancer type</span><b>${CLS[g.cls]}</b></div>
      <div><span class="th-k">Model</span><b>Version ${+g.fold + 1}</b></div>
      <span class="gbadge">${gr.label}</span>
    </div>
    <div class="tile-media">
      <img class="syn" loading="lazy" src="${D}gallery/${g.id}.jpg" alt="AI-made image">
      <img class="nn" loading="lazy" src="${D}thumbs/${g.nn}.jpg" alt="closest real photo">
      <span class="im-tag">Made by AI</span>
      <span class="flip-lbl">Closest REAL photo · ${pct(g.c)} similar</span>
    </div>
    <div class="tile-stats">
      ${miniStat("a", "Class", g.a, sc.a.thr, g.pa)}
      ${miniStat("b", "Realism", g.b, sc.b.thr, g.pb)}
      ${miniStat("c", "Similar", g.c, sc.c.thr, g.pc)}
    </div>
    <div class="tile-foot"><div class="tf-status">${status}</div><span class="tile-btn">View details</span></div>
  </button>`;
}

function setupGallery() {
  // Halaman pertama dibuat pendek (24 di desktop, 12 di HP): 48 kartu sekaligus membuat galeri sepanjang ~30 layar di HP.
  const PAGE = matchMedia("(max-width: 700px)").matches ? 12 : 24;
  const state = { grade: "all", cls: "all", fold: "all", why: "all", sort: "mix", limit: PAGE };
  const ORDER = ["terbaik", "bagus", "cek", "buruk"];
  const base = () => GAL.filter(g => (state.cls === "all" || g.cls === state.cls)
    && (state.fold === "all" || g.fold === +state.fold) && (state.why === "all" || !g["p" + state.why]));
  const sorters = {
    mix: null,
    quality: (x, y) => ORDER.indexOf(x.grade) - ORDER.indexOf(y.grade) || y.a - x.a || x.b - y.b,
    sim_hi: (x, y) => y.c - x.c, sim_lo: (x, y) => x.c - y.c,
    conf: (x, y) => y.a - x.a, real: (x, y) => x.b - y.b,
  };
  const draw = (from = 0) => {
    const pool = base();
    const counts = Object.fromEntries(ORDER.map(k => [k, pool.filter(g => g.grade === k).length]));
    $("#gal-grade").innerHTML = `<button data-v="all" class="${state.grade === "all" ? "on" : ""}">All <span class="n">${pool.length}</span></button>` +
      ORDER.map(k => `<button data-v="${k}" class="gchip ${GRADES[k].cls} ${state.grade === k ? "on" : ""}">${GRADES[k].label} <span class="n">${counts[k]}</span></button>`).join("");
    $("#distbar").innerHTML = ORDER.filter(k => counts[k]).map(k =>
      `<button data-v="${k}" class="${GRADES[k].cls} ${state.grade !== "all" && state.grade !== k ? "dim" : ""}" style="flex-grow:${counts[k]}">${GRADES[k].label} · ${pct(counts[k] / pool.length)}</button>`).join("");
    // Kartu grade = filter: jumlah, persen, dan bar tipis di dalam kartu (menggantikan bar & chip terpisah).
    $$(".grade-legend .gl").forEach(el => { const k = el.dataset.v, n = counts[k] || 0, on = state.grade === k;
      el.classList.toggle("on", on); el.classList.toggle("dim", state.grade !== "all" && !on); el.setAttribute("aria-pressed", on);
      el.querySelector(".gl-stat").innerHTML = `<span class="gl-n">${n}<small>${pct(n / (pool.length || 1))}</small></span><i style="--w:${pool.length ? n / pool.length * 100 : 0}%"></i>`; });
    let items = pool.filter(g => state.grade === "all" || g.grade === state.grade);
    if (sorters[state.sort]) items = [...items].sort(sorters[state.sort]);
    // Stagger hanya untuk kartu yang baru muncul, dihitung dari 0, supaya "Show more" tidak menunggu 24 kartu lama.
    $("#grid").innerHTML = items.slice(0, state.limit).map((g, j) => tileHTML(g, j - from)).join("");
    $("#gal-more").hidden = items.length <= state.limit;
    $("#gal-more").textContent = `Show ${Math.min(PAGE, items.length - state.limit)} more`;
    $("#gal-count").textContent = `Showing ${Math.min(items.length, state.limit)} of ${items.length} images`;
  };
  const pick = v => { state.grade = state.grade === v && v !== "all" ? "all" : v; state.limit = PAGE; draw(); };
  $("#gal-grade").onclick = e => { const b = e.target.closest("button"); if (b) pick(b.dataset.v); };
  $("#distbar").onclick = e => { const b = e.target.closest("button"); if (b) pick(b.dataset.v); };
  $(".grade-legend").onclick = e => { const b = e.target.closest(".gl"); if (b) pick(b.dataset.v); };
  for (const k of ["cls", "fold", "why", "sort"]) $("#gal-" + k).onchange = e => { state[k] = e.target.value; state.limit = PAGE; draw(); };
  $("#gal-more").onclick = () => { const from = state.limit; state.limit += PAGE; draw(from); };
  $("#grid").onclick = e => { const t = e.target.closest(".tile"); if (t) openDetail(GAL.find(g => g.id === t.dataset.id)); };
  $("#detail-close").onclick = () => $("#detail").close();
  $("#detail").onclick = e => { if (e.target.id === "detail") $("#detail").close(); };
  draw();
}

function openDetail(g) {
  markStep("galeri");
  const src = `${D}gallery/${g.id}.jpg`, sc = galScores(g), gr = GRADES[g.grade];
  $("#detail-body").innerHTML = `
    <div>
      <div class="detail-head ${gr.cls}"><span class="gbadge">${gr.label}</span><span class="detail-say">${gr.say}</span></div>
      ${simBlock(src, g.nn, g.c, sc.c.thr)}
      <p class="detail-meta">${CLS[g.cls]} · ${FOLDNAME(g.fold)} · seed ${g.seed} · ${g.id}</p>
      <p class="micro">${g.sel.length ? `This image <b>was actually used</b> to train the classifier in the study (setup ${g.sel.join(", ")}, <button class="term" data-t="kondisi">what's that?</button>).` : "This image wasn't among the 200 used in the study."}</p>
      <button class="btn btn-eosin btn-block" id="remake" style="margin-top:12px">${LIB ? `See more ${CLS[g.cls]} images in the studio` : "Remake this image in the studio"}</button>
    </div>
    <div>
      <h3 class="card-title">Check report</h3>
      <div class="filters">${filterCards(sc, g.cls)}</div>
    </div>`;
  $("#remake").onclick = () => {
    if (LIB) { $(`.seg[data-name=cls] button[data-v=${g.cls}]`).click(); $("#detail").close(); location.hash = "#studio"; return; }
    setSeg("cls", g.cls); setSeg("fold", g.fold); setSeg("mag", g.mag);
    $("#seed").value = g.seed; $("#cfg").value = 4.5; $("#cfg-out").textContent = "4.5";
    $("#steps").value = 25; $("#steps-out").textContent = "25";
    $("#detail").close(); location.hash = "#studio";
  };
  $("#detail").showModal();
}

// ------------------------------------------------------------------ kuis
function setupQuiz() {
  const SUB = { bd: "well differentiated", md: "moderately differentiated", pd: "poorly differentiated" };
  let round, i, score, streak, results;
  const newRound = () => {
    const real = QUIZ.filter(q => q.real).sort(() => Math.random() - .5).slice(0, 5);
    const syn = QUIZ.filter(q => !q.real).sort(() => Math.random() - .5).slice(0, 5);
    round = [...real, ...syn].sort(() => Math.random() - .5);
    i = 0; score = 0; streak = 0; results = []; show();
  };
  const bar = () => $("#quiz-progress").innerHTML = round.map((_, j) =>
    `<i class="${results[j] === true ? "ok" : results[j] === false ? "bad" : j === i ? "cur" : ""}"></i>`).join("");
  const show = () => {
    const q = round[i];
    // Gambar baru masuk dengan transisi (blur + skala halus) setelah file selesai dimuat, supaya tidak "loncat".
    $("#quiz-img").innerHTML = `<img src="${D}quiz/${q.img}.jpg" alt="Quiz image ${i + 1} of 10" class="q-enter">`;
    const im = $("#quiz-img img"); const go = () => requestAnimationFrame(() => im.classList.add("in"));
    im.complete ? go() : im.addEventListener("load", go, { once: true });
    $("#q-num").textContent = `${i + 1}/10`; $("#q-score").textContent = score; $("#q-streak").textContent = streak;
    $("#quiz-actions").hidden = false; $("#quiz-reveal").hidden = true; bar();
  };
  const answer = ans => {
    const q = round[i], ok = (ans === "real") === q.real;
    score += ok; streak = ok ? streak + 1 : 0; results[i] = ok;
    $("#quiz-img").insertAdjacentHTML("beforeend", `<div class="stamp ${ok ? "ok" : "bad"}">${q.real ? "REAL PHOTO" : "AI IMAGE"}</div>`);
    const info = q.real
      ? `Real patient microscope photo (LungHist700): ${CLS[q.cls]}, ${SUB[q.sub] || ""}, ${q.mag} magnification.`
      : `Made by AI: ${CLS[q.cls]} model, ${FOLDNAME(q.fold)}, seed ${q.seed}.`;
    const last = i === 9;
    $("#quiz-reveal").innerHTML = `<h4>${ok ? "Correct." : "Not quite."}</h4><p>${info}</p>
      <button class="btn btn-ink btn-block" id="q-next">${last ? "See final score" : "Next image →"}</button>`;
    $("#quiz-actions").hidden = true; $("#quiz-reveal").hidden = false;
    $("#q-score").textContent = score; $("#q-streak").textContent = streak; bar();
    $("#q-next").onclick = () => last ? finish() : (i++, show());
  };
  const finish = () => {
    markStep("kuis");
    const msg = score >= 8 ? "High score. You have a good eye for AI images."
      : score >= 5 ? "Not bad. The AI images are more convincing than you'd expect, right?"
      : "Tough, isn't it? That's why the automatic checks exist.";
    $("#quiz-img").innerHTML = `<div class="placeholder" style="height:100%;display:grid;place-items:center"><div>
      <p class="final-score">${score}/10</p><p>${msg}</p></div></div>`;
    $("#quiz-reveal").innerHTML = `<button class="btn btn-eosin btn-block" id="q-again">Play again</button>`;
    $("#q-again").onclick = newRound;
  };
  const skip = () => { results[i] = null; if (i === 9) finish(); else { i++; show(); } };
  $("#quiz-actions").onclick = e => { const b = e.target.closest("button"); if (!b) return; b.dataset.ans === "skip" ? skip() : answer(b.dataset.ans); };
  // Keyboard: R = real, A = AI, panah kanan / Enter = gambar berikutnya. Hanya saat kuis terlihat dan tidak sedang mengetik.
  document.addEventListener("keydown", e => {
    if (e.target.closest?.("input, textarea, select, [contenteditable]") || e.metaKey || e.ctrlKey || e.altKey) return;
    const r = $("#kuis").getBoundingClientRect(); if (r.bottom < 120 || r.top > innerHeight - 120) return;
    const k = e.key.toLowerCase();
    if (!$("#quiz-actions").hidden && (k === "r" || k === "a")) { e.preventDefault(); answer(k === "r" ? "real" : "syn"); }
    else if (!$("#quiz-actions").hidden && k === "arrowright") { e.preventDefault(); skip(); }
    else if ($("#quiz-actions").hidden && (k === "arrowright" || k === "enter")) { const n = $("#q-next") || $("#q-again"); if (n) { e.preventDefault(); n.click(); } }
  });
  newRound();
}

// ------------------------------------------------------------------ hasil
const COND = {
  C0: "Real photos only",
  C1: "+ unchecked AI images",
  C2: "+ AI images that passed check 2 (realism)",
  C3: "+ AI images that passed checks 1 and 3",
  C4: "+ AI images that passed all three checks",
};
const CCOL = { C0: "#5f5868", C1: "#26222e", C2: "#a83a63", C3: "#4b3a92", C4: "#855309" };
const METRIC_TXT = {
  macro_f1: ["f1", "Macro-F1: one number that sums up how well both ADC and SCC are recognized."],
  auc: ["auc", "AUC: as with ROC curves for diagnostic tests. 0.5 is a coin flip, 1 is perfect."],
  recall_ADC: ["recall", "ADC recall (= sensitivity): of all the ADC cases, the share recognized as ADC."],
  recall_SCC: ["recall", "SCC recall (= sensitivity): of all the SCC cases, the share recognized as SCC."],
};

function dotChart(rows, { lo, hi, w = 430, rowH = 34, mark = [] }) {
  const L = 54, R = 16, top = 10, H = top + rows.length * rowH + 28;
  const x = v => L + (v - lo) / (hi - lo) * (w - L - R);
  const ticks = []; const step = (hi - lo) > .15 ? .05 : .02;
  for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-9; t += step) ticks.push(+t.toFixed(3));
  let s = `<svg viewBox="0 0 ${w} ${H}" role="img">`;
  ticks.forEach(t => s += `<line x1="${x(t)}" x2="${x(t)}" y1="${top}" y2="${H - 24}" stroke="#cbb9e3"/><text x="${x(t)}" y="${H - 8}" text-anchor="middle">${t.toFixed(2)}</text>`);
  mark.forEach(m => s += `<rect x="${x(m.a)}" y="${top}" width="${x(m.b) - x(m.a)}" height="${H - 24 - top}" fill="#8a8290" opacity=".14"/>`);
  rows.forEach((r, i) => {
    const y = top + i * rowH + rowH / 2;
    s += `<text x="0" y="${y + 4}" style="font-weight:600">${r.label}</text>`;
    if (r.low != null) s += `<line x1="${x(r.low)}" x2="${x(r.high)}" y1="${y}" y2="${y}" stroke="${r.color}" stroke-width="3" stroke-linecap="round" opacity=".45"/>`;
    s += r.shape === "diamond"
      ? `<rect x="${x(r.est) - 6}" y="${y - 6}" width="12" height="12" transform="rotate(45 ${x(r.est)} ${y})" fill="${r.color}"/>`
      : `<circle cx="${x(r.est)}" cy="${y}" r="7" fill="${r.color}" stroke="#fff" stroke-width="2"/>`;
    s += `<text x="${x(r.est)}" y="${y - 11}" text-anchor="middle">${fmt(r.est, 3)}</text>`;
  });
  return s + "</svg>";
}

function setupResults() {
  // Kartu grafik Macro-F1 per setup (gaya kartu CoinGecko): angka besar, selisih hijau, batang C0-C4.
  const conds = ["C0", "C1", "C2", "C3", "C4"];
  const f1 = conds.map(c => RES.metrics.find(r => r.cond === c && r.metric === "macro_f1").estimate);
  const lo = 0.68, hi = Math.max(...f1);
  $("#f1-big").textContent = f1[2].toFixed(3);
  $("#f1-delta").textContent = `+${(f1[2] - f1[0]).toFixed(3)} vs real photos only (C0)`;
  $("#f1-bars").innerHTML = conds.map((c, i) => {
    const h = 18 + (f1[i] - lo) / (hi - lo) * 72;
    return `<div class="f1-bar ${c === "C2" ? "best" : ""}" title="${COND[c]}: Macro-F1 ${f1[i].toFixed(3)}">
      <div class="f1-col"><i style="height:${h}%;--d:${i * 60}ms"></i><span style="bottom:calc(${h}% + 4px)">${f1[i].toFixed(2)}</span></div>
      <small>${c}</small></div>`;
  }).join("");
  // Batang tumbuh saat kartu pertama kali terlihat (sekali), bukan saat halaman dimuat di atas layar.
  new IntersectionObserver((es, io) => es.forEach(e => { if (e.isIntersecting) { e.target.classList.add("in"); io.disconnect(); } }), { threshold: .4 })
    .observe($(".f1-card"));
  $("#cond-legend").innerHTML = Object.entries(COND).map(([c, t]) => `<span><b style="color:${CCOL[c]}">${c}</b>${t}</span>`).join("")
    + `<span class="term-wrap"><button class="term" data-t="kondisi">Full explanation</button></span>`;

  const drawMetric = m => {
    const rows = RES.metrics.filter(r => r.metric === m).map(r => ({ label: r.cond, est: r.estimate, low: r.ci_low, high: r.ci_high, color: CCOL[r.cond] }));
    const lo = Math.floor(Math.min(...rows.map(r => r.low)) * 20) / 20, hi = Math.ceil(Math.max(...rows.map(r => r.high)) * 20) / 20;
    $("#chart-metrics").innerHTML = dotChart(rows, { lo, hi, rowH: 54 });
    const [k, txt] = METRIC_TXT[m];
    $("#metric-explain").innerHTML = `${txt} <button class="term" data-t="${k}">More</button>`;
  };
  $("#metric-tabs").onclick = e => { const b = e.target.closest("button"); if (!b) return;
    $$("#metric-tabs button").forEach(x => x.classList.toggle("on", x === b)); drawMetric(b.dataset.v); };
  drawMetric("macro_f1");

  const metrics = [["macro_f1", "Macro-F1"], ["auc", "AUC"], ["recall_ADC", "ADC recall"], ["recall_SCC", "SCC recall"]];
  const diffs = RES.diffs.filter(d => / - C0$/.test(d.comparison));
  const comps = [...new Set(diffs.map(d => d.comparison))];
  $("#table-diffs").innerHTML = `<table class="t"><tr><th></th>${metrics.map(m => `<th>${m[1]}</th>`).join("")}</tr>` +
    comps.map(c => `<tr><td><b style="color:${CCOL[c.slice(0, 2)]}">${c.slice(0, 2)}</b></td>` + metrics.map(([m]) => {
      const d = diffs.find(x => x.comparison === c && x.metric === m), sig = d.p_holm < .05;
      return `<td>${d.diff >= 0 ? "+" : ""}${fmt(d.diff, 3)}<br>${sig ? `<span class="sig-badge">significant</span>` : `<small class="unsure">not yet clear</small>`}<br><small class="pv">p = ${fmt(d.p_holm, 3)}</small></td>`;
    }).join("") + "</tr>").join("") + "</table>";

  const cn = RES.colornorm.filter(r => r.cond !== "C0");
  const cnRows = [];
  ["C1", "C2", "C3", "C4"].forEach(c => {
    const o = cn.find(r => r.cond === c && !r.colornorm), n = cn.find(r => r.cond === c && r.colornorm);
    cnRows.push({ label: c, est: o.macro_f1_mean, color: CCOL[c] });
    cnRows.push({ label: c + " ◆", est: n.macro_f1_mean, color: CCOL[c], shape: "diamond" });
  });
  $("#chart-colornorm").innerHTML = dotChart(cnRows, { lo: .72, hi: .78, rowH: 34 });

  const rd = RES.random_draws, rnd = rd.find(r => String(r.test_macro_f1).includes("/")).test_macro_f1.split("/").map(Number);
  const rdRows = rd.filter(r => /^C\d$/.test(r.cond)).map(r => ({ label: r.cond, est: r.test_macro_f1, color: CCOL[r.cond] }));
  rdRows.splice(1, 0, { label: "random", est: rnd[1], low: rnd[0], high: rnd[2], color: "#8a8290", shape: "diamond" });
  $("#chart-random").innerHTML = dotChart(rdRows, { lo: .70, hi: .80, rowH: 44, mark: [{ a: rnd[0], b: rnd[2] }] });

  const ret = RES.retention;
  const cell = v => `<td style="background:rgba(47,125,91,${(v / 1000 * .55).toFixed(2)})">${v}</td>`;
  $("#table-retention").innerHTML = `<table class="t heat"><tr><th>Fold</th><th>Type</th><th>Passed check 2</th><th>Passed checks 1 &amp; 3</th><th>Passed all three</th></tr>` +
    ret.map(r => `<tr><td>${+r.fold + 1}</td><td>${r.superclass === "aca" ? "ADC" : "SCC"}</td>${cell(r.C2)}${cell(r.C3)}${cell(r.C4)}</tr>`).join("") +
    `</table><p class="micro">Pass counts vary a lot between folds. Out of 1,000 SCC images in fold 1, only ${ret.find(r => r.fold === 0 && r.superclass === "scc").C4} passed all three checks. That's why the study took the top 200 images per type per fold, so C1 to C4 all use the same number of images.</p>`;
}

// Salin sitasi; kalau clipboard diblokir (mis. di dalam iframe), teksnya disorot supaya bisa disalin manual
$("#bib-copy")?.addEventListener("click", async e => {
  const b = e.currentTarget, pre = $("#bib");
  try { await navigator.clipboard.writeText(pre.textContent); b.textContent = "Copied"; }
  catch { getSelection().selectAllChildren(pre); b.textContent = "Selected, press Ctrl+C"; }
  setTimeout(() => { b.textContent = "Copy the citation"; }, 2500);
});

init();
