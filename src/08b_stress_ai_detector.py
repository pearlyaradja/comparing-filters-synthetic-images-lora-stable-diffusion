"""Uji ketahanan pendeteksi AI (tanpa training): kondisi yang mirip unggahan pengunjung web.
Foto asli = pasien TEST fold itu; AI = index >= 900 fold itu. Output: outputs/ai_detector/stress.csv"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageFilter
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent.parent
sp = importlib.util.spec_from_file_location("det", ROOT / "src" / "08a_train_ai_detector.py")
det = importlib.util.module_from_spec(sp); sp.loader.exec_module(det)


def fit(im, n=512):  # pra-proses yang akan dipakai web: sisi pendek n, potong tengah
    w, h = im.size
    s = n / min(w, h)
    im = im.resize((max(n, round(w * s)), max(n, round(h * s))), Image.BICUBIC)
    w, h = im.size
    return im.crop(((w - n) // 2, (h - n) // 2, (w - n) // 2 + n, (h - n) // 2 + n))


def hue(im, d):
    a = np.array(im.convert("HSV")); a[..., 0] = (a[..., 0].astype(int) + d) % 256
    return Image.fromarray(a, "HSV").convert("RGB")


COND = {"biasa": lambda i: i, "jpg_kualitas_30": lambda i: det.jpeg(i, 30),
        "kecil_128px": lambda i: fit(i.resize((128, 128), Image.BICUBIC)),
        "buram": lambda i: i.filter(ImageFilter.GaussianBlur(2.5)),
        "zoom_2x": lambda i: fit(i.crop((128, 128, 384, 384))),
        "warna_digeser": lambda i: hue(i, -18), "warna_pucat": lambda i: ImageEnhance.Color(i).enhance(0.4),
        "gelap": lambda i: ImageEnhance.Brightness(i).enhance(0.6)}
rows, dev = [], "cuda"
TAG = sys.argv[1] if len(sys.argv) > 1 else ""  # mis. _v2
ps = pd.read_csv(ROOT / "outputs" / "patch_splits.csv", keep_default_na=False)
sy = pd.read_csv(ROOT / "outputs" / "synthetic_manifest.csv")


@torch.no_grad()
def run(model, ims):
    out = []
    for i in range(0, len(ims), 16):
        x = torch.stack([torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255 for im in ims[i:i + 16]])
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(torch.softmax(model(((x - det.clf4a.MEAN) / det.clf4a.STD).to(dev)).float(), 1)[:, 1].cpu())
    return torch.cat(out).numpy()


for k in range(5):
    m = det.clf4a.build_model().to(dev).eval()
    m.load_state_dict(load_file(ROOT / f"outputs/ai_detector/fold{k}{TAG}/best.safetensors"))
    te = ps[(ps.fold == k) & (ps.split == "test")]
    op = lambda p: Image.open(ROOT / p).convert("RGB")
    R = [op(p) for p in te.sample(80, random_state=k).patch_path]
    A = [op(p) for p in sy[(sy.fold == k) & (sy["index"] >= 900)].sample(80, random_state=k).path]
    # Tekstur ditukar dengan milik kelas lawan (profil dari data train).
    T = [ps[(ps.fold == k) & (ps.split == "train")].sample(80, random_state=9).patch_path,
         sy[(sy.fold == k) & (sy["index"] < 800)].sample(80, random_state=9).path]
    for y, ims in ((0, R), (1, A)):
        p = run(m, [det.match_texture(i, det.profile(op(q))) for i, q in zip(ims, T[1 - y])])
        rows.append((k, "tekstur_ditukar", y, len(p), float(((p >= .5) == y).mean())))
    for name, f in COND.items():
        for y, ims in ((0, R), (1, A)):
            p = run(m, [f(i) for i in ims])
            rows.append((k, name, y, len(p), float(((p >= .5) == y).mean())))
    # Foto mikroskop UTUH (1600x1200), seperti yang paling mungkin diunggah orang.
    u = te.drop_duplicates("source_filename")
    full = [ROOT / "data/raw" / f"{a}_{b}" / s for a, b, s in zip(u.superclass, u.subclass, u.source_filename)]
    p = run(m, [fit(Image.open(f).convert("RGB")) for f in full[:60]])
    rows.append((k, "foto_utuh", 0, len(p), float((p < .5).mean())))
d = pd.DataFrame(rows, columns=["fold", "kondisi", "y", "n", "benar"])
d.to_csv(ROOT / f"outputs/ai_detector/stress{TAG}.csv", index=False)
t = d.pivot_table(index="kondisi", columns="y", values="benar", aggfunc=["mean", "min"], sort=False).mul(100).round(1)
print(t.to_string()); print(d.groupby(["kondisi", "y"]).n.sum().unstack().to_string())
