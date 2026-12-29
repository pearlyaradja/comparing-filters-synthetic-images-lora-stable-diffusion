"""Aturan jawaban pendeteksi di web (tanpa training). HARUS sama dengan webapp/static/detector.js.
Skor & ukuran tiap foto disimpan ke outputs/ai_detector/web_rule.csv; batas dipilih dari foto VAL saja."""
import importlib.util
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image, ImageFilter
from safetensors.torch import load_file
ROOT = Path(__file__).resolve().parent.parent
s = importlib.util.spec_from_file_location("det", ROOT / "src/08a_train_ai_detector.py")
det = importlib.util.module_from_spec(s); s.loader.exec_module(det)


def scale(im):  # sisi pendek 512..1200
    a = min(im.size); t = 512 if a < 512 else 1200 if a > 1200 else a
    return im if t == a else im.resize((max(512, round(im.width * t / a)), max(512, round(im.height * t / a))), Image.BICUBIC)


def views(im):  # tengah + 4 sudut; gambar ~512 cukup satu
    w, h = im.width - 512, im.height - 512
    pts = [(w // 2, h // 2)] + ([(0, 0), (w, 0), (0, h), (w, h)] if max(w, h) >= 128 else [])
    return [im.crop((x, y, x + 512, y + 512)) for x, y in dict.fromkeys(pts)]


def measure(vs):
    """ketajaman = energi tepi halus dibagi kontras (potongan paling tajam); jaringan = porsi piksel berwarna ungu-merah muda."""
    sh, ti = [], []
    for v in vs:
        a = np.asarray(v, np.float32); g = a @ np.float32([.299, .587, .114])
        l = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
        sh.append(l.var() / (g.var() + 20))
        mx, mn = a.max(2), a.min(2); c = mx - mn; col = c > 18
        ok = col & (a[..., 1] <= a[..., 0]) & (a[..., 1] <= a[..., 2] + 6) & (a[..., 2] > .45 * a[..., 0])
        ti.append((ok.sum() + 1) / (col.sum() + 1) if col.mean() > .03 else 0.)
    return float(max(sh)), float(np.mean(ti))


def quant(sd):  # pembulatan bobot 8-bit yang sama dengan webapp/export_detector.py
    for k, w in sd.items():
        if w.is_floating_point() and w.ndim >= 2 and w.numel() >= 1000:
            c = (w.abs().flatten(1).amax(1) / 127).clamp_min(1e-12).view(-1, *[1] * (w.ndim - 1)); sd[k] = (w / c).round() * c
    return sd


if __name__ == "__main__":
    ps = pd.read_csv(ROOT / "outputs/patch_splits.csv", keep_default_na=False); sy = pd.read_csv(ROOT / "outputs/synthetic_manifest.csv")
    dv = pd.read_csv(ROOT / "outputs/synthetic_diverse_manifest.csv", keep_default_na=False)
    J = []  # (kelompok, y, fold khusus atau -1 = rata-rata 5 model, path, ubah)
    for k in range(5):
        for sp, n in (("val", 40), ("test", 40)):
            u = ps[(ps.fold == k) & (ps.split == sp)].drop_duplicates("source_filename"); u = u.sample(min(n, len(u)), random_state=k)
            P = [f"data/raw/{a}_{b}/{c}" for a, b, c in zip(u.superclass, u.subclass, u.source_filename)]
            for v in ("", "buram", "kecil", "layar"):
                J += [(f"{sp}_foto_{v or 'utuh'}", 0, k, p, v) for p in P]
        J += [("val_ai", 1, k, p, "") for p in dv[(dv.fold == k) & (dv.split == "val")].path.tolist() + sy[(sy.fold == k) & sy["index"].between(800, 829)].path.tolist()]
        J += [("test_ai_studi", 1, k, p, v) for v in ("", "buram") for p in sy[(sy.fold == k) & sy["index"].between(900, 919)].path]
    J += [("lc25000", 0, -1, p.relative_to(ROOT).as_posix(), "") for p in sorted((ROOT / "data/processed/external_lc25000").glob("lung_*/*.jpeg"))]
    J += [("ai_disisihkan_" + p.parent.name, 1, -1, p.relative_to(ROOT).as_posix(), "") for p in sorted((ROOT / "data/processed/synthetic_unseen").glob("*/*.png"))]
    CH = {"": lambda i: i, "buram": lambda i: i.filter(ImageFilter.GaussianBlur(3)),
          "kecil": lambda i: det.jpeg(i.resize((400, round(400 * i.height / i.width)), Image.BICUBIC), 80),
          "layar": lambda i: det.jpeg(i.resize((900, round(900 * i.height / i.width)), Image.BICUBIC), 75)}
    M = []
    for k in range(5):
        m = det.clf4a.build_model().to("cuda").eval(); m.load_state_dict(quant(load_file(ROOT / f"outputs/ai_detector/fold{k}_v3/best.safetensors"))); M.append(m)

    def prep(j):
        v = views(scale(CH[j[4]](Image.open(ROOT / j[3]).convert("RGB")))); return v, measure(v)
    rows = []
    with ThreadPoolExecutor(6) as ex:
        for a in range(0, len(J), 48):
            B = J[a:a + 48]
            for j, (v, (sh, ti)) in zip(B, ex.map(prep, B)):
                x = ((torch.from_numpy(np.stack([np.asarray(i) for i in v])).permute(0, 3, 1, 2).float() / 255 - det.clf4a.MEAN) / det.clf4a.STD).to("cuda")
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    q = [float(torch.softmax(M[k](x).float(), 1)[:, 1].mean()) for k in ([j[2]] if j[2] >= 0 else range(5))]
                rows.append((*j[:4], len(v), sh, ti, np.mean(q), np.std(q)))
    pd.DataFrame(rows, columns=["grup", "y", "model", "path", "n_view", "tajam", "jaringan", "p", "sebar"]).to_csv(ROOT / "outputs/ai_detector/web_rule.csv", index=False)
    print(len(rows), "gambar")
