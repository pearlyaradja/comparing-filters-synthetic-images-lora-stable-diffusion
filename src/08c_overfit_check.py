"""Periksa pendeteksi AI: overfitting, kebocoran, jalan pintas. Tanpa training pendeteksi.
Output: outputs/ai_detector/overfit_check.json"""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from safetensors.torch import load_file
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sp = importlib.util.spec_from_file_location("det", ROOT / "src" / "08a_train_ai_detector.py")
det = importlib.util.module_from_spec(sp); sp.loader.exec_module(det)
D = ROOT / "outputs" / "ai_detector"
res = {}

print("== 1. KURVA LOSS (train = dengan gambar diacak berat, val = pasien lain) ==")
for k in range(5):
    print(f"model {k + 1}\n" + pd.read_csv(D / f"fold{k}/train_log.csv").to_string(index=False))


def op(p):
    return Image.open(ROOT / p).convert("RGB")


@torch.no_grad()
def prob(m, x):
    out = []
    for b in x.split(16):
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(torch.softmax(m(((b - det.clf4a.MEAN) / det.clf4a.STD).cuda()).float(), 1)[:, 1].cpu())
    return torch.cat(out).numpy()


def ten(ims):
    return torch.stack([torch.from_numpy(np.asarray(i).copy()).permute(2, 0, 1).float() / 255 for i in ims])


def simple(im):
    """5 angka saja: seberapa kasar tekstur halusnya, tanpa jaringan saraf."""
    g = np.asarray(im.convert("L"), dtype=np.float32)
    f = np.log(np.abs(np.fft.fftshift(np.fft.fft2(g - g.mean()))) + 1)
    yy, xx = np.indices(g.shape); r = np.hypot(yy - 256, xx - 256)
    return [f[(r >= a) & (r < b)].mean() for a, b in ((20, 60), (60, 110), (110, 160), (160, 210), (210, 256))]


vae = None
try:
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(ROOT / "models/sd-v1-5/vae", local_files_only=True).cuda().eval()
except Exception as e:
    print("VAE tidak bisa dibuka:", type(e).__name__, e)
rows, seen = [], {}
for k in range(5):
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        d = det.load_data(k, 0, 42 + k)
    # -- kebocoran: isi file identik antara train dan test/val
    if k == 0:
        h = lambda p: seen.setdefault(p, hashlib.md5((ROOT / p).read_bytes()).hexdigest())
        T = {h(p) for p in d["train"].path}
        dup = {s: sum(h(p) in T for p in d[s].path) for s in ("val", "test")}
        print("\n== 2. GAMBAR KEMBAR train vs val/test (model 1):", dup)
        res["dup"] = dup
    m = det.clf4a.build_model().cuda().eval()
    m.load_state_dict(load_file(D / f"fold{k}/best.safetensors"))
    r = {"model": k + 1}
    pick = {}
    for s in ("train", "test"):
        for y in (0, 1):
            q = d[s][d[s].y == y]
            pick[s, y] = list(det.POOL.map(op, q.sample(100, random_state=1).path))
        x = ten(pick[s, 0] + pick[s, 1]); y_ = np.r_[np.zeros(100), np.ones(100)].astype(int)
        p = np.clip(prob(m, x), 1e-6, 1 - 1e-6)
        r[f"loss_{s}"] = float(-np.log(np.where(y_ == 1, p, 1 - p)).mean())
        r[f"benar_{s}"] = float(((p >= .5) == y_).mean())
    # -- jalan pintas: 5 angka tekstur + model paling sederhana
    X = {s: np.array(list(det.POOL.map(simple, pick[s, 0] + pick[s, 1]))) for s in ("train", "test")}
    lr = make_pipeline(StandardScaler(), LogisticRegression()).fit(X["train"], y_)
    r["benar_5angka"] = float(lr.score(X["test"], y_))
    # -- foto ASLI dilewatkan VAE Stable Diffusion (isi sama, hanya jejak halus AI yang ditambah)
    if vae is not None:
        with torch.no_grad():
            v = []
            for im in pick["test", 0][:24]:
                z = vae.encode(ten([im]).cuda() * 2 - 1).latent_dist.mode()
                v.append((vae.decode(z).sample / 2 + .5).clamp(0, 1).float().cpu())
        r["asli_lewat_VAE_disebut_AI"] = float((prob(m, torch.cat(v)) >= .5).mean())
        r["foto_sama_tanpa_VAE_disebut_AI"] = float((prob(m, ten(pick["test", 0][:24])) >= .5).mean())
    rows.append(r)
t = pd.DataFrame(rows)
print("\n== 3. LATIHAN vs UJIAN, JALAN PINTAS =="); print(t.round(4).T.to_string())
res["rows"] = rows
(D / "overfit_check.json").write_text(json.dumps(res, indent=2))
