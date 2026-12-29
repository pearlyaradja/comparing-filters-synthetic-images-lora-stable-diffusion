"""Bandingkan penebak ADC/SCC dengan aturan web (potongan 512, rata-rata). Tanpa training.
  python src/08k_compare_type.py val v3 C2 v2      # memilih model HANYA dari val
  python src/08k_compare_type.py final v3 v2       # test pasien + LC25000, sekali di akhir"""
import importlib.util, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, torch
from safetensors.torch import load_file
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parent.parent
s = importlib.util.spec_from_file_location("j", ROOT / "src/08j_train_type_v2.py"); T = importlib.util.module_from_spec(s); s.loader.exec_module(T)
W = {"v3": "filter_clf/fold{k}_v3", "C0": "downstream/fold{k}_C0_s0", "C2": "downstream/fold{k}_C2_s0", "v2": "type_v2/fold{k}"}
mode, tags = sys.argv[1], sys.argv[2:]; ps = pd.read_csv(ROOT / "outputs/patch_splits.csv", keep_default_na=False); J = []
for k in range(5):
    u = ps[(ps.fold == k) & (ps.split == ("val" if mode == "val" else "test"))].drop_duplicates("source_filename")
    for g in (("val", "val digeser") if mode == "val" else ("test pasien",)): J += [(g, k, int(y), f"data/raw/{a}_{b}/{c}") for y, a, b, c in zip(u.label, u.superclass, u.subclass, u.source_filename)]
if mode != "val": J += [("LC25000", -1, int(p.parent.name == "lung_scc"), p.relative_to(ROOT).as_posix()) for p in sorted((ROOT / "data/processed/external_lc25000").glob("lung_*/*.jpeg"))]
M = {}
for t in tags:
    for k in range(5): m = T.clf.build_model().to("cuda").eval(); m.load_state_dict(T.R.quant(load_file(ROOT / f"outputs/{W[t].format(k=k)}/best.safetensors"))); M[t, k] = m
def prep(j):
    im = T.load(j[3]); return T.tens(T.R.views(T.R.scale(T.shifted(im) if "geser" in j[0] else im)))
rows = []
with ThreadPoolExecutor(6) as ex, torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
    for a in range(0, len(J), 24):
        for j, v in zip(J[a:a + 24], ex.map(prep, J[a:a + 24])):
            x = T.norm(v.to("cuda"))
            for t in tags: rows.append((t, *j, np.mean([torch.softmax(M[t, k](x).float(), 1)[:, 1].mean().item() for k in (range(5) if j[1] < 0 else [j[1]])])))
d = pd.DataFrame(rows, columns=["model", "set", "fold", "y", "path", "p"]); d.to_csv(ROOT / f"outputs/type_v2/compare_{mode}_{'_'.join(tags)}.csv", index=False)
for (g, t), e in d.groupby(["set", "model"], sort=False):
    p, y = e.p.to_numpy(), e.y.to_numpy(); ok = (p >= .5) == y; q = np.clip(p, .01, .99); z = np.maximum(p, 1 - p) >= .7
    print(f"{g:12s}{t:4s} n={len(e)} benar {ok.mean():.3f} (ADC {ok[y == 0].mean():.3f} SCC {ok[y == 1].mean():.3f}) AUC {roc_auc_score(y, p):.3f} logloss {-np.mean(np.where(y == 1, np.log(q), np.log(1 - q))):.3f} | >=70%: dijawab {z.sum()} benar {(ok & z).sum()} salah {(~ok & z).sum()}")
