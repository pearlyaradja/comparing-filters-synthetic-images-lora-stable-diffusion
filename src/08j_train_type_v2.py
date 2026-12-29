"""TRAINING penebak ADC/SCC versi 2 untuk web (BUKAN bagian paper; HistoPearl-Filter & Tahap 1-6 tidak diubah).
EfficientNet-B0 baru per fold, init ImageNet lokal, seluruh bobot di-fine-tune (forward, loss, backward, optimizer.step).

Beda dari HistoPearl-Filter, dan KENAPA:
- potongan diambil acak dari foto utuh dengan perbesaran bervariasi: foto orang lain jarang sama perbesarannya
- warna pewarnaan, ketajaman dan kompresi diacak lebih kuat: tiap lab pewarnaannya beda
- peluang diambil merata per kelas lalu per pasien: pasien dengan banyak foto tidak mendominasi
- ditambah 200 gambar sintetis per kelas (seleksi C2, kondisi terbaik di Tahap 5), HANYA dari LoRA fold yang sama
- bobot rata-rata berjalan (EMA) supaya hasil tidak bergantung pada satu step
Model dipilih dari VAL (foto asli + salinan yang digeser warna/skalanya). TEST dan LC25000 tidak disentuh di sini.

  python src/08j_train_type_v2.py --fold 0 --steps 6 --eval_every 3 --tag smoke   # uji kecil
  python src/08j_train_type_v2.py                                                  # penuh, 5 fold, aman diulang
"""
import argparse, copy, csv, importlib.util, io, json, math, random, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from PIL import Image, ImageFilter
from safetensors.torch import save_file
from sklearn.metrics import f1_score, roc_auc_score
ROOT = Path(__file__).resolve().parent.parent
s = importlib.util.spec_from_file_location("rule", ROOT / "src/08h_web_rule.py")
R = importlib.util.module_from_spec(s); s.loader.exec_module(R); clf = R.det.clf4a


def load(p):
    return Image.open(ROOT / p).convert("RGB")


def jpeg(im, q):
    b = io.BytesIO(); im.save(b, "JPEG", quality=q); return Image.open(b).convert("RGB")


def augment(path, syn, rng):
    im = load(path); w, h = im.size
    if syn:
        side = rng.uniform(400, 512)
    else:  # separuh mendekati ukuran asli, separuh dari 400 px sampai hampir seluruh foto
        side = 512 * rng.uniform(.8, 1.25) if rng.random() < .5 else math.exp(rng.uniform(math.log(400), math.log(1200)))
    side = int(min(side, w, h)); x, y = rng.randint(0, w - side), rng.randint(0, h - side)
    im = im.crop((x, y, x + side, y + side)).resize((512, 512), Image.BICUBIC)
    if rng.random() < .3:  # foto lunak: dikecilkan lalu dibesarkan lagi
        t = rng.randint(224, 448); im = im.resize((t, t), Image.BILINEAR).resize((512, 512), Image.BICUBIC)
    if rng.random() < .3: im = im.filter(ImageFilter.GaussianBlur(rng.uniform(.3, 1.8)))
    if rng.random() < .5: im = jpeg(im, rng.randint(45, 95))
    t = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255
    if rng.random() < .5: t = t.flip(2)
    t = torch.rot90(t, rng.randint(0, 3), (1, 2))
    c = torch.ones(6)  # angka acak warna; dipakai di color() di GPU supaya CPU tidak jadi hambatan
    c[3:] = 0
    if rng.random() < .8: c = torch.tensor([rng.uniform(.85, 1.15) for _ in range(3)] + [rng.uniform(-.015, .015) for _ in range(3)])
    g = torch.tensor([rng.uniform(.85, 1.15) for _ in range(3)] + [rng.uniform(-.06, .06) for _ in range(3)])
    return t, torch.cat([c, g])


def color(x, c):
    """x (n,3,H,W) 0..1, c (n,12). Variasi pewarnaan H&E (rumus sama dengan clf.hed_jitter), lalu kontras & rona per kanal (pemindai beda)."""
    A, B = clf.HED_FROM_RGB.to(x), clf.RGB_FROM_HED.to(x); c = c.view(-1, 4, 3)
    st = torch.log(x.clamp_min(1e-6)) / clf.LOG_ADJUST
    st = torch.einsum("nchw,cd->ndhw", st, A) * c[:, 0, :, None, None] + c[:, 1, :, None, None]
    x = torch.exp(torch.einsum("nchw,cd->ndhw", st, B) * clf.LOG_ADJUST).clamp(0, 1); m = x.mean((2, 3), keepdim=True)
    return ((x - m) * c[:, 2, :, None, None] + m + c[:, 3, :, None, None]).clamp(0, 1).contiguous()  # einsum mengubah susunan memori; tanpa ini training 8x lebih lambat


def shifted(im):  # "foto dari lab lain" tiruan yang tetap, hanya untuk memilih model
    a = np.asarray(im.resize((round(im.width * .6), round(im.height * .6)), Image.BICUBIC), np.float32)
    return jpeg(Image.fromarray((a * np.float32([.96, .88, 1.]) + np.float32([8, 4, -4])).clip(0, 255).astype(np.uint8)), 75)


def tens(ims):
    return torch.from_numpy(np.stack([np.asarray(i) for i in ims])).permute(0, 3, 1, 2).float() / 255


def norm(x):
    return (x - clf.MEAN.to(x.device)) / clf.STD.to(x.device)


@torch.no_grad()
def predict(model, items):  # rata-rata potongan per foto, sama seperti di web
    model.eval(); out = []
    for v in items:
        with torch.autocast("cuda", dtype=torch.float16): q = model(norm(v.to("cuda").float() / 255))
        out.append(torch.softmax(q.float(), 1)[:, 1].mean().item())
    return np.array(out)


def score(y, p):
    q = np.clip(p, .01, .99)
    return dict(loss=float(-np.mean(np.where(y == 1, np.log(q), np.log(1 - q)))), f1=float(f1_score(y, p >= .5, average="macro")), auc=float(roc_auc_score(y, p)))


def train(k, a):
    out = ROOT / f"outputs/type_v2/fold{k}{'_' + a.tag if a.tag else ''}"
    if (out / "done.json").exists(): return print(f"[SKIP] fold {k} sudah selesai")
    out.mkdir(parents=True, exist_ok=True); random.seed(k); np.random.seed(k); torch.manual_seed(k); rng = random.Random(1000 + k)
    ps = pd.read_csv(ROOT / "outputs/patch_splits.csv", keep_default_na=False); f = ps[ps.fold == k]
    P = {sp: set(f[f.split == sp].patient_id) for sp in ("train", "val", "test")}
    print(f"\n=== FOLD {k} === [CHECK] pasien sama: train-val={sorted(P['train'] & P['val'])} train-test={sorted(P['train'] & P['test'])} val-test={sorted(P['val'] & P['test'])}")
    assert not (P["train"] & P["val"] or P["train"] & P["test"] or P["val"] & P["test"]), "patient_id bocor"
    f = f.drop_duplicates("source_filename"); f = f.assign(path=[f"data/raw/{x}_{y}/{z}" for x, y, z in zip(f.superclass, f.subclass, f.source_filename)])
    tr, va = f[f.split == "train"], f[f.split == "val"]
    sel = pd.read_csv(ROOT / "outputs/selection/selection_N200.csv"); sy = sel[(sel.fold == k) & sel.C2]
    assert sy.path.str.contains(f"/fold{k}/").all() and set(tr.patient_id) == P["train"]
    pool = {c: [g.path.tolist() for _, g in tr[tr.label == c].groupby("patient_id")] for c in (0, 1)}; spool = {c: sy[sy.label == c].path.tolist() for c in (0, 1)}
    print(f"latih: {len(tr)} foto asli ({len(pool[0])} pasien ADC, {len(pool[1])} SCC) + {len(sy)} sintetis | val: {len(va)} foto, {len(P['val'])} pasien", flush=True)

    def draw():
        c = rng.randint(0, 1); syn = rng.random() < .15
        return rng.choice(spool[c]) if syn else rng.choice(rng.choice(pool[c])), syn, random.Random(rng.random()), c

    vy = va.label.to_numpy(int); vi = {n: [(tens(R.views(R.scale(g(load(p))))) * 255).byte() for p in va.path] for n, g in (("asli", lambda i: i), ("geser", shifted))}
    model = clf.build_model(drop_path=.1).to("cuda"); ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=.02); scaler = torch.amp.GradScaler("cuda"); warm = min(150, a.steps // 5 + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: (t + 1) / warm if t < warm else .5 * (1 + math.cos(math.pi * (t - warm) / max(1, a.steps - warm))))
    log = open(out / "train_log.csv", "w", newline=""); w = csv.writer(log); w.writerow(["step", "train_loss", "val_loss", "val_f1", "val_auc", "geser_loss", "geser_f1", "geser_auc", "detik"])
    best, t0, run, n, torch_threads = 9., time.time(), 0., 0, torch.get_num_threads(); torch.set_num_threads(1)
    with ThreadPoolExecutor(8) as ex:  # thread, bukan proses: memori commit Windows terbatas
        def batch():
            J = [draw() for _ in range(16)]; return [ex.submit(augment, p, sy_, r) for p, sy_, r, _ in J], torch.tensor([j[3] for j in J])
        queue = [batch() for _ in range(3)]
        for step in range(1, a.steps + 1):
            fut, y = queue.pop(0); queue.append(batch()); z = [q.result() for q in fut]; x = norm(color(torch.stack([q[0] for q in z]).to("cuda"), torch.stack([q[1] for q in z]).to("cuda"))); y = y.to("cuda"); model.train()
            with torch.autocast("cuda", dtype=torch.float16): logits = model(x)  # FORWARD
            loss = F.cross_entropy(logits.float(), y, label_smoothing=.05)  # LOSS
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()  # BACKWARD
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            scaler.step(opt)  # OPTIMIZER.STEP
            scaler.update(); sched.step(); run += loss.item(); n += 1
            d = min(.998, step / (step + 10))
            with torch.no_grad():
                for e, m in zip(ema.state_dict().values(), model.state_dict().values()): e.lerp_(m, 1 - d) if e.is_floating_point() else e.copy_(m)
            if step % 50 == 0: print(f"  fold {k} step {step}/{a.steps} loss {run / n:.3f} {time.time() - t0:.0f}s", flush=True)
            if step % a.eval_every == 0 or step == a.steps:
                r, g = (score(vy, predict(ema, vi[c])) for c in ("asli", "geser")); tot = (r["loss"] + g["loss"]) / 2; mark = ""
                if tot < best: best = tot; mark = " <- terbaik"; save_file({q: v.contiguous() for q, v in ema.state_dict().items()}, out / "best.safetensors")
                w.writerow([step, round(run / n, 4), *(round(z[c], 4) for z in (r, g) for c in ("loss", "f1", "auc")), round(time.time() - t0)]); log.flush()
                print(f"VAL fold {k} step {step}: loss {r['loss']:.3f} F1 {r['f1']:.3f} AUC {r['auc']:.3f} | digeser: loss {g['loss']:.3f} F1 {g['f1']:.3f} AUC {g['auc']:.3f}{mark}", flush=True); run, n = 0., 0
    log.close(); torch.set_num_threads(torch_threads)
    json.dump({**vars(a), **dict(fold=k, best_val_loss=best, vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2), menit=round((time.time() - t0) / 60, 1))}, open(out / "done.json", "w"), indent=1)
    print(f"SELESAI fold {k} {(time.time() - t0) / 60:.1f} menit", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, default=-1); ap.add_argument("--steps", type=int, default=2400); ap.add_argument("--eval_every", type=int, default=300)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--tag", default=""); a = ap.parse_args()
    for k in ([a.fold] if a.fold >= 0 else range(5)): train(k, a)
    print("SEMUA FOLD SELESAI")
