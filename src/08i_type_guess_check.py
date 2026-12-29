"""Seberapa tepat HistoPearl-Filter (classifier filter v3) menebak ADC/SCC pada foto utuh? Tanpa training.
1) pasien TEST LungHist700, hanya model fold itu (3 seed); 2) 400 foto LC25000 (sumber lain), 15 model.
Output: outputs/ai_detector/type_guess.csv (p_scc per foto, model, cara potong)."""
import importlib.util
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
from safetensors.torch import load_file
ROOT = Path(__file__).resolve().parent.parent
s = importlib.util.spec_from_file_location("rule", ROOT / "src/08h_web_rule.py")
R = importlib.util.module_from_spec(s); s.loader.exec_module(R); clf = R.det.clf4a
ps = pd.read_csv(ROOT / "outputs/patch_splits.csv", keep_default_na=False); J = []
for k in range(5):
    u = ps[(ps.fold == k) & ps.split.isin(["val", "test"])].drop_duplicates(["split", "source_filename"])
    J += [(f"lunghist_{sp}", k, p, int(a == "scc"), f"data/raw/{a}_{b}/{c}") for sp, p, a, b, c in zip(u.split, u.patient_id, u.superclass, u.subclass, u.source_filename)]
J += [("lc25000", -1, "", int(p.parent.name == "lung_scc"), p.relative_to(ROOT).as_posix()) for p in sorted((ROOT / "data/processed/external_lc25000").glob("lung_*/*.jpeg"))]
M = {}
for k in range(5):
    for i, t in enumerate(("", "s1", "s2")):
        m = clf.build_model().to("cuda").eval(); m.load_state_dict(load_file(ROOT / f"outputs/filter_clf/fold{k}_v3{t}/best.safetensors")); M[k, i] = m


def prep(j):
    im = R.scale(Image.open(ROOT / j[4]).convert("RGB")); v = R.views(im); c = min(im.size)
    whole = im.crop(((im.width - c) // 2, (im.height - c) // 2, (im.width + c) // 2, (im.height + c) // 2)).resize((512, 512), Image.BICUBIC)
    return np.stack([np.asarray(x) for x in v + [whole]])


rows = []
with ThreadPoolExecutor(6) as ex:
    for a in range(0, len(J), 24):
        for j, v in zip(J[a:a + 24], ex.map(prep, J[a:a + 24])):
            x = ((torch.from_numpy(v).permute(0, 3, 1, 2).float() / 255 - clf.MEAN) / clf.STD).to("cuda")
            for (k, i), m in M.items():
                if j[1] in (-1, k):
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                        q = torch.softmax(m(x).float(), 1)[:, 1].cpu().numpy()
                    rows.append((*j, k, i, q[:-1].mean(), q[-1]))
d = pd.DataFrame(rows, columns=["set", "fold", "pasien", "y", "path", "model", "seed", "potongan", "utuh"])
d.to_csv(ROOT / "outputs/ai_detector/type_guess.csv", index=False); print(len(d))
