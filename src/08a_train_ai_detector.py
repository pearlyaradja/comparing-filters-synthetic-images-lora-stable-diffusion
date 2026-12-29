"""
Fitur tambahan web (DI LUAR paper): TRAINING pendeteksi gambar AI vs foto asli.

Ini TRAINING sungguhan (forward -> loss -> backward -> optimizer.step), EfficientNet-B0 baru
per fold dari bobot ImageNet lokal. Label: 0 = foto asli (LungHist700), 1 = AI (HistoPearl-Diffusion).

Data fold k:
  asli : patch_splits.csv, train/val/test dipisah per PASIEN (dicek dengan assertion)
  AI   : gambar sintetis fold k; index 0-799 train, 800-899 val, 900-999 test (per kelas).
         LoRA fold k tidak pernah melihat pasien test fold k.
  Uji tambahan: gambar dari LoRA fold LAIN (AI yang tidak dipakai melatih pendeteksi ini).

KENAPA augmentasinya berat: foto asli berasal dari JPG dan gambar AI dari PNG yang lebih halus
dan lebih magenta. Tanpa pengacakan kompresi, ketajaman, dan warna (sama untuk KEDUA kelas),
model bisa menebak dari jejak file atau warna saja, lalu salah pada unggahan pengunjung web.
Karena itu test juga diulang dalam kondisi JPG, diperkecil, hitam-putih, dan warna ternormalisasi.

--robust (v2): cek 08c menunjukkan 5 angka tekstur halus saja sudah membedakan kedua kelas ~99%.
Jadi profil frekuensi (kasar-halusnya tekstur) tiap gambar ditukar acak dengan profil gambar train
lain dari kelas mana pun, ditambah buram/pengecilan kuat, supaya tekstur halus tidak lagi jadi jawaban.

Output: outputs/ai_detector/fold{k}/ (best.safetensors, train_log.csv, test_metrics.json, test_predictions.csv)
  uji kecil : python src/08a_train_ai_detector.py --folds 0 --subset 32 --steps 20 --eval_every 10 --tag smoke
  penuh     : python src/08a_train_ai_detector.py --robust --steps 900 --eval_every 300 --tag v2
  v3        : python src/08a_train_ai_detector.py --robust --diverse 5 --steps 1200 --eval_every 300 --tag v3
"""
import argparse
import csv
import importlib.util
import io
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter
from safetensors.torch import load_file, save_file
from sklearn.metrics import roc_auc_score
from torch.utils.data import Dataset
from torchvision.transforms import v2

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("clf4a", ROOT / "src" / "04a_train_filter_clf.py")
clf4a = importlib.util.module_from_spec(_spec)
sys.modules["clf4a"] = clf4a
_spec.loader.exec_module(clf4a)

COLOR = v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.35, hue=0.04)

POOL = ThreadPoolExecutor(6)
torch.set_num_threads(1)  # tiap thread pembaca memakai 1 inti; GPU yang mengerjakan model


def jpeg(img, q):
    b = io.BytesIO()
    img.save(b, "JPEG", quality=q)
    return Image.open(b).convert("RGB")


def shrink(img, s):
    """Perkecil lalu kembalikan: ketajaman hilang seperti gambar yang diunduh/di-screenshot."""
    w, h = img.size
    return img.resize((int(w * s), int(h * s)), Image.BICUBIC).resize((w, h), Image.BICUBIC)


_yy, _xx = np.indices((512, 257))
_R = np.minimum(np.hypot(np.minimum(_yy, 512 - _yy), _xx), 256).astype(int)
_N = np.bincount(_R.ravel(), minlength=257)


def profile(img):
    """Rata-rata kekuatan tekstur per tingkat kehalusan (0 = kasar, 256 = paling halus)."""
    f = np.abs(np.fft.rfft2(np.asarray(img.convert("L"), dtype=np.float32)))
    return np.bincount(_R.ravel(), f.ravel(), minlength=257) / _N


def match_texture(img, target):
    """Ubah kasar-halusnya tekstur menjadi seperti `target`; letak dan bentuk sel (fase) tetap."""
    g = np.clip(target / (profile(img) + 1e-6), 0.02, 12)
    g[:9] = 1.0  # kecerahan dan susunan besar tidak diubah
    a = np.asarray(img, dtype=np.float32)
    out = np.fft.irfft2(np.fft.rfft2(a, axes=(0, 1)) * g[_R][..., None], s=(512, 512), axes=(0, 1))
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


class DetDataset(Dataset):
    """mode: train | robust | clean | jpeg | small | gray | blur | match"""

    def __init__(self, df, mode, crop=384, bank=None):
        self.bank = bank  # (profil foto asli, profil gambar AI), dari data TRAIN saja
        self.p, self.y, self.mode, self.crop = df.path.tolist(), df.y.astype(int).tolist(), mode, crop

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        img = Image.open(ROOT / self.p[i]).convert("RGB")
        if self.mode == "robust" and random.random() < 0.6:
            img = match_texture(img, random.choice(self.bank[random.randint(0, 1)]))
        if self.mode in ("train", "robust"):
            c = random.randint(self.crop * 3 // 4, 512)  # potongan acak: variasi zoom, sama untuk kedua kelas
            x0, y0 = random.randint(0, 512 - c), random.randint(0, 512 - c)
            img = img.crop((x0, y0, x0 + c, y0 + c)).resize((self.crop, self.crop), Image.BICUBIC)
            if self.mode == "robust":
                u = random.random()
                if u < 0.35:
                    img = shrink(img, random.uniform(0.2, 0.9))
                elif u < 0.7:
                    img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 3.0)))
            elif random.random() < 0.4:
                img = shrink(img, random.uniform(0.4, 0.9))
            img = COLOR(img)
            if random.random() < 0.15:
                img = img.convert("L").convert("RGB")
            if random.random() < 0.8:
                img = jpeg(img, random.randint(40, 95))
        elif self.mode == "jpeg":
            img = jpeg(img, 75)
        elif self.mode == "small":
            img = jpeg(shrink(img, 0.5), 85)
        elif self.mode == "blur":
            img = img.filter(ImageFilter.GaussianBlur(2.5))
        elif self.mode == "match":  # tekstur diganti milik kelas LAWAN: jalan pintas jadi menyesatkan
            b = self.bank[1 - self.y[i]]
            img = jpeg(match_texture(img, b[i % len(b)]), 85)
        elif self.mode == "gray":
            img = img.convert("L").convert("RGB")
        x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255.0
        if self.mode in ("train", "robust"):
            if random.random() < 0.5:
                x = torch.flip(x, dims=[2])
            x = clf4a.hed_jitter(torch.rot90(x, k=random.randint(0, 3), dims=[1, 2]), 0.05, 0.01)
        return (x - clf4a.MEAN) / clf4a.STD, self.y[i]


@torch.no_grad()
def predict(model, df, mode, device, bank=None):
    model.eval()
    out = []
    for x, _ in batches_of(DetDataset(df, mode, bank=bank), 16, POOL, False):
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(torch.softmax(model(x.to(device)).float(), 1)[:, 1].cpu())
    return torch.cat(out).numpy()


def score(y, p):
    y = np.asarray(y)
    return {"auc": float(roc_auc_score(y, p)), "real_ok": float((p[y == 0] < 0.5).mean()),
            "ai_ok": float((p[y == 1] >= 0.5).mean())}


def batches_of(ds, size, pool, shuffle):
    """Pembaca gambar memakai THREAD, bukan proses. KENAPA: di Windows tiap proses worker
    memakan ~3 GB commit memory (error 1455 saat 6 worker). Dua batch disiapkan di muka."""
    def order():
        while True:
            idx = torch.randperm(len(ds)).tolist() if shuffle else list(range(len(ds)))
            stop = len(idx) - size + 1 if shuffle else len(idx)
            for i in range(0, stop, size):
                yield idx[i:i + size]
            if not shuffle:
                return
    ahead, it = [], order()
    while True:
        while len(ahead) < 3 and (b := next(it, None)) is not None:
            ahead.append([pool.submit(ds.__getitem__, i) for i in b])
        if not ahead:
            return
        got = [f.result() for f in ahead.pop(0)]
        yield torch.stack([g[0] for g in got]), torch.tensor([g[1] for g in got])


def bar(done, total, width=24):
    n = int(width * done / total)
    return "[" + "#" * n + "." * (width - n) + "]"


def load_data(k, subset, seed, diverse=0):
    ps = pd.read_csv(ROOT / "outputs" / "patch_splits.csv", keep_default_na=False)
    f = ps[ps.fold == k]
    pat = {s: set(f[f.split == s].patient_id) for s in ("train", "val", "test")}
    print(f"[CHECK] pasien sama di train-val: {sorted(pat['train'] & pat['val'])}, "
          f"train-test: {sorted(pat['train'] & pat['test'])}, val-test: {sorted(pat['val'] & pat['test'])}")
    assert not (pat["train"] & pat["val"] or pat["train"] & pat["test"] or pat["val"] & pat["test"]), "pasien bocor"
    m = pd.read_csv(ROOT / "outputs" / "synthetic_manifest.csv")
    own, rng = m[m.fold == k], {"train": (0, 800), "val": (800, 900), "test": (900, 1000)}
    d, dv = {}, pd.read_csv(ROOT / "outputs" / "synthetic_diverse_manifest.csv") if diverse else None
    for s, (a, b) in rng.items():
        r = f[f.split == s][["patch_path", "label", "patient_id"]].rename(columns={"patch_path": "path"}).assign(y=0)
        g = own[(own["index"] >= a) & (own["index"] < b)][["path", "label"]].assign(y=1, patient_id="")
        if subset:
            r, g = (z.groupby("label").sample(subset // 4, random_state=seed) for z in (r, g))
        if diverse and s != "test":  # v3: gambar 08f diulang di train supaya sebanding dengan gambar standar
            e = dv[(dv.fold == k) & (dv.split == s)][["path", "label"]].assign(y=1, patient_id="")
            g = pd.concat([g] + [e] * (diverse if s == "train" else 1), ignore_index=True)
        d[s] = pd.concat([r, g], ignore_index=True)
    assert not set(d["train"].path) & (set(d["val"].path) | set(d["test"].path)), "file bocor"
    real = d["test"][d["test"].y == 0]
    o = m[(m.fold != k) & (m["index"] >= 900) & (m["index"] < (905 if subset else 950))]
    d["other"] = pd.concat([real, o[["path", "label"]].assign(y=1, patient_id="")], ignore_index=True)
    # Gambar AI fold k dengan warna disamakan ke foto asli (07b); tidak dipakai melatih.
    cn = own[own["index"] >= 800].assign(
        path=lambda z: z.path.str.replace("processed/synthetic/", "processed/synthetic_colornorm/", regex=False))
    cn = cn[[(ROOT / p).exists() for p in cn.path]]
    d["colornorm"] = pd.concat([real, cn[["path", "label"]].assign(y=1, patient_id="")], ignore_index=True)
    return d


def train_fold(k, a):
    out = ROOT / "outputs" / "ai_detector" / (f"fold{k}" + (f"_{a.tag}" if a.tag else ""))
    if (out / "test_metrics.json").exists():
        print(f"[SKIP] {out.name} sudah selesai")
        return json.loads((out / "test_metrics.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    seed = a.seed + k
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device("cuda")
    print(f"\n{'=' * 74}\n  MODEL {k + 1} dari 5  (fold {k})\n{'=' * 74}")
    d = load_data(k, a.subset, seed, a.diverse)
    for s in ("train", "val", "test"):
        print(f"  {s:5s}: {int((d[s].y == 0).sum()):4d} foto asli + {int((d[s].y == 1).sum()):4d} gambar AI")
    model = clf4a.build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    warm = min(100, a.steps // 5)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, a.steps - warm))))
    scaler = torch.amp.GradScaler("cuda")
    # Bobot kelas: foto asli lebih banyak dari gambar AI; tanpa ini tebakan condong ke "asli".
    n = np.bincount(d["train"].y, minlength=2)
    weight = torch.tensor(n.sum() / (2 * n), dtype=torch.float32, device=device)
    log_f = open(out / "train_log.csv", "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["step", "train_loss", "val_loss", "val_auc", "val_real_ok", "val_ai_ok", "sec"])
    best, t0, tot, cnt, hit = 1e9, time.time(), 0.0, 0, 0
    bank = [list(POOL.map(lambda p: profile(Image.open(ROOT / p)),
                          d["train"][d["train"].y == c].path.sample(200, replace=a.subset > 0, random_state=seed)))
            for c in (0, 1)]
    batches = batches_of(DetDataset(d["train"], "robust" if a.robust else "train", bank=bank), a.batch_size, POOL, True)
    model.train()
    for step in range(1, a.steps + 1):
        x, y = next(batches)
        x, y = x.to(device, non_blocking=True), y.to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x)                                      # ===== FORWARD =====
        loss = F.cross_entropy(logits.float(), y, weight=weight)   # ===== LOSS =====
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()                              # ===== BACKWARD =====
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        scaler.step(opt)                                           # ===== OPTIMIZER STEP =====
        scaler.update()
        sched.step()
        tot += loss.item() * len(y); cnt += len(y); hit += int((logits.argmax(1) == y).sum())
        if step % 20 == 0:
            left = (time.time() - t0) / step * (a.steps - step)
            print(f"  {bar(step, a.steps)} {step:4d}/{a.steps}  loss {tot / cnt:.4f}  "
                  f"benar {hit / cnt:6.1%}  sisa ~{left / 60:.1f} menit", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            p = predict(model, d["val"], "jpeg", device)
            yv = d["val"].y.values
            q = np.clip(np.where(yv == 1, p, 1 - p), 1e-6, 1)
            vl = float(-(np.log(q) * weight.cpu().numpy()[yv]).mean())
            extra = ""
            if a.robust:  # pilih model yang juga benar saat teksturnya ditukar, bukan hanya di gambar mudah
                pm = predict(model, d["val"], "match", device, bank)
                q = np.clip(np.where(yv == 1, pm, 1 - pm), 1e-6, 1)
                vl = (vl + float(-(np.log(q) * weight.cpu().numpy()[yv]).mean())) / 2
                extra = f" | tekstur ditukar benar {((pm >= .5) == yv).mean():.1%}"
            m = score(yv, p)
            model.train()
            mark = ""
            if vl < best:  # dipilih dari VAL, bukan test
                best, mark = vl, "  <- terbaik, disimpan"
                save_file({n_: v.contiguous() for n_, v in model.state_dict().items()}, out / "best.safetensors")
            log.writerow([step, f"{tot / cnt:.4f}", f"{vl:.4f}", f"{m['auc']:.4f}", f"{m['real_ok']:.4f}",
                          f"{m['ai_ok']:.4f}", f"{time.time() - t0:.0f}"])
            log_f.flush()
            print(f"  >> VALIDASI  asli benar {m['real_ok']:.1%} | AI benar {m['ai_ok']:.1%} | "
                  f"loss {vl:.4f}{extra}{mark}", flush=True)
            tot, cnt, hit = 0.0, 0, 0
    log_f.close()
    batches.close()
    model.load_state_dict(load_file(out / "best.safetensors"))
    res, preds = {}, []
    print("  -- TEST: pasien dan gambar yang belum pernah dilihat --")
    for name, key, mode in [("asli apa adanya", "test", "clean"), ("disimpan sebagai JPG", "test", "jpeg"),
                            ("diperkecil 2x", "test", "small"), ("hitam-putih", "test", "gray"),
                            ("buram", "test", "blur"), ("tekstur ditukar", "test", "match"),
                            ("AI dari LoRA lain", "other", "jpeg"), ("warna AI disamakan", "colornorm", "jpeg")]:
        if d[key].y.nunique() < 2:
            continue
        p = predict(model, d[key], mode, device, bank)
        tag = key if key != "test" else mode
        res[tag] = {**score(d[key].y, p), "n_real": int((d[key].y == 0).sum()), "n_ai": int((d[key].y == 1).sum())}
        preds.append(d[key].assign(prob_ai=p, uji=tag))
        r = res[tag]
        print(f"     {name:22s} asli benar {r['real_ok']:6.1%} | AI benar {r['ai_ok']:6.1%} | AUC {r['auc']:.3f}", flush=True)
    pd.concat(preds).to_csv(out / "test_predictions.csv", index=False)
    (out / "test_metrics.json").write_text(json.dumps({"fold": k, "val_loss": best, **vars(a), "test": res}, indent=2))
    print(f"  Model {k + 1} selesai dalam {(time.time() - t0) / 60:.1f} menit")
    return json.loads((out / "test_metrics.json").read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--eval_every", type=int, default=150)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--subset", type=int, default=0, help=">0: uji kecil")
    ap.add_argument("--robust", action="store_true", help="v2: tekstur halus ditukar acak")
    ap.add_argument("--diverse", type=int, default=0, help="v3: ulangan gambar AI beragam (08f) di data train")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    rs = [train_fold(k, a) for k in a.folds]
    print(f"\n{'=' * 74}\n  RINGKASAN TEST ({len(rs)} model)\n{'=' * 74}")
    for t in rs[0]["test"]:
        v = [r["test"][t] for r in rs if t in r["test"]]
        f = lambda c: f"{np.mean([z[c] for z in v]):.1%} (terendah {min(z[c] for z in v):.1%})"
        print(f"  {t:10s} asli benar {f('real_ok')} | AI benar {f('ai_ok')}")
    print("\nSEMUA SELESAI. Kembali ke chat untuk membahas hasilnya.")


if __name__ == "__main__":
    main()
