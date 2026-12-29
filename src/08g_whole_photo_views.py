"""Cara membaca foto mikroskop utuh dengan pendeteksi v3 (tanpa training): diperkecil vs per potongan.
Foto = pasien TEST fold itu. Output: outputs/ai_detector/whole_photo_views.csv"""
import importlib.util
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
from safetensors.torch import load_file
ROOT = Path(__file__).resolve().parent.parent
s = importlib.util.spec_from_file_location("det", ROOT / "src/08a_train_ai_detector.py")
det = importlib.util.module_from_spec(s); s.loader.exec_module(det)
def fit(im):
    w, h = im.size; r = 512 / min(w, h); im = im.resize((round(w * r), round(h * r)), Image.BICUBIC)
    x = (im.width - 512) // 2; return im.crop((x, 0, x + 512, 512))
def tiles(im):
    xs, ys = ([round(i * (n - 512) / (max(2, -(-n // 512)) - 1)) for i in range(max(2, -(-n // 512)))] for n in im.size)
    return [im.crop((x, y, x + 512, y + 512)) for y in ys for x in xs]
ps = pd.read_csv(ROOT / "outputs/patch_splits.csv", keep_default_na=False); rows = []
for k in range(5):
    m = det.clf4a.build_model().to("cuda").eval(); m.load_state_dict(load_file(ROOT / f"outputs/ai_detector/fold{k}_v3/best.safetensors"))
    u = ps[(ps.fold == k) & (ps.split == "test")].drop_duplicates("source_filename").sample(40, random_state=k)
    for a, b, f in zip(u.superclass, u.subclass, u.source_filename):
        im = Image.open(ROOT / "data/raw" / f"{a}_{b}" / f).convert("RGB")
        for size in (1600, 1000):
            j = im if size == 1600 else det.jpeg(im.resize((1000, 750), Image.BICUBIC), 85)
            v = [fit(j)] + tiles(j)
            x = torch.stack([torch.from_numpy(np.asarray(i).copy()).permute(2, 0, 1).float() / 255 for i in v])
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                p = torch.softmax(m(((x - det.clf4a.MEAN) / det.clf4a.STD).to("cuda")).float(), 1)[:, 1].cpu().numpy()
            rows.append((k, size, f, p[0], p[1:].mean()))
d = pd.DataFrame(rows, columns=["model", "lebar", "file", "diperkecil", "per_potongan"])
d.to_csv(ROOT / "outputs/ai_detector/whole_photo_views.csv", index=False)
print(d.assign(diperkecil=d.diperkecil < .5, per_potongan=d.per_potongan < .5).pivot_table(index="lebar", columns="model", values=["diperkecil", "per_potongan"]).mul(100).round(1).to_string())
