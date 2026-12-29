"""Uji pendeteksi AI pada foto ASLI dari sumber lain (LC25000). Tanpa training, hanya ujian.
Semua foto di sini asli, jadi jawaban benar = "asli" (p_AI < 0.5). Ini menguji salah tuduh saja.
Output: outputs/ai_detector/external_lc25000.csv (p_AI per foto, model, versi, cara potong)."""
import importlib.util
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent.parent
sp = importlib.util.spec_from_file_location("det", ROOT / "src" / "08a_train_ai_detector.py")
det = importlib.util.module_from_spec(sp); sp.loader.exec_module(det)


def center(im, n):
    w, h = im.size
    return im.crop(((w - n) // 2, (h - n) // 2, (w - n) // 2 + n, (h - n) // 2 + n))


# "utuh" = pra-proses yang direncanakan untuk web; "tengah" = ukuran piksel asli tanpa pengecilan.
VIEW = {"utuh": lambda i: i.resize((512, 512), Image.BICUBIC), "tengah": lambda i: center(i, 512),
        "utuh_jpeg60": lambda i: det.jpeg(i.resize((512, 512), Image.BICUBIC), 60)}
files = sorted((ROOT / "data/processed/external_lc25000").glob("lung_*/*.jpeg"))
with ThreadPoolExecutor(6) as p:
    ims = list(p.map(lambda f: Image.open(f).convert("RGB"), files))
print(len(ims), "foto, ukuran", {i.size for i in ims})
rows = []
for tag in sys.argv[1:] or ("", "_v2"):
    for k in range(5):
        m = det.clf4a.build_model().to("cuda").eval()
        m.load_state_dict(load_file(ROOT / f"outputs/ai_detector/fold{k}{tag}/best.safetensors"))
        for name, f in VIEW.items():
            for i in range(0, len(ims), 16):
                x = torch.stack([torch.from_numpy(np.asarray(f(im)).copy()).permute(2, 0, 1).float() / 255
                                 for im in ims[i:i + 16]])
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    q = torch.softmax(m(((x - det.clf4a.MEAN) / det.clf4a.STD).to("cuda")).float(), 1)[:, 1].cpu()
                rows += [(tag or "_v1", k, name, g.parent.name, g.name, float(v)) for g, v in zip(files[i:i + 16], q)]
d = pd.DataFrame(rows, columns=["versi", "model", "potong", "kelas", "file", "p_ai"])
d.to_csv(ROOT / f"outputs/ai_detector/external_lc25000{''.join(sys.argv[1:])}.csv", index=False)
d["benar"] = (d.p_ai < 0.5) * 100.0
print(d.pivot_table(index=["versi", "potong"], columns="model", values="benar").round(1).to_string())
e = d.groupby(["versi", "potong", "kelas", "file"]).p_ai.mean().reset_index()
e["benar"] = (e.p_ai < 0.5) * 100.0
print("\nRata-rata 5 model (cara yang direncanakan untuk web):")
print(e.pivot_table(index=["versi", "potong"], columns="kelas", values="benar").round(1).to_string())
