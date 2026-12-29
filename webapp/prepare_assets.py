"""
Siapkan semua file untuk web demo & upload Hugging Face. TIDAK ada training:
hanya menyalin bobot hasil Tahap 2 & 4, menghitung fitur referensi (inference),
dan membuat gambar kecil untuk galeri/kuis.

Output:
  webapp/build/hf/HistoPearl-Diffusion/fold{k}/{adc|scc}/   bobot LoRA (Tahap 2)
  webapp/build/hf/HistoPearl-Filter/fold{k}/           3 classifier filter (Tahap 4, v3
        ensemble), thresholds.json, reference_bank.safetensors (fitur patch TRAIN asli fold k)
  webapp/static/data/                                        aset web (thumbnail, galeri, kuis,
        hasil penelitian dalam JSON)

Cek kebenaran (--verify): skor 3 filter dihitung ulang lewat webapp/core.py untuk
sampel gambar sintetis, lalu dibandingkan dengan outputs/filter/fold{k}_scores.csv.

  venv\\Scripts\\python webapp/prepare_assets.py            # semua
  venv\\Scripts\\python webapp/prepare_assets.py --verify   # hanya cek
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402

ROOT = core.ROOT
HF = core.HERE / "build" / "hf"
WEB = core.HERE / "static" / "data"
CLS_DIR = {"aca": "adc", "scc": "scc"}  # nama folder data -> nama di web/HF
CLF_TAGS = ["v3", "v3s1", "v3s2"]       # ensemble yang dipakai skor resmi (thresholds.json 'clf')
FOLDS = range(5)


def stem(p):
    return Path(p).stem


def jpg(src, dst, size, q=88):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        Image.open(src).convert("RGB").resize((size, size), Image.LANCZOS).save(dst, quality=q)


# ---------------------------------------------------------------- Hugging Face
def build_lora():
    for k in FOLDS:
        for c, name in CLS_DIR.items():
            src = ROOT / "outputs" / "lora" / f"fold{k}_{c}"
            dst = HF / core.LORA_NAME / f"fold{k}" / name
            dst.mkdir(parents=True, exist_ok=True)
            for f in ("pytorch_lora_weights.safetensors", "train_config.json"):
                shutil.copy2(src / f, dst / f)
    print("LoRA: 10 bobot disalin")


def build_filter(eng, ps):
    for k in FOLDS:
        d = HF / core.FILTER_NAME / f"fold{k}"
        d.mkdir(parents=True, exist_ok=True)
        for t in CLF_TAGS:
            shutil.copy2(ROOT / "outputs" / "filter_clf" / f"fold{k}_{t}" / "best.safetensors",
                         d / f"classifier_{t}.safetensors")
        thr_all = json.loads((ROOT / "outputs" / "filter" / f"fold{k}_thresholds.json").read_text())
        assert thr_all["clf"] == "+".join(CLF_TAGS) and thr_all["tta"], "skor resmi bukan ensemble v3+TTA?"
        keep = ["fold", "a_conf_ADC", "a_conf_SCC", "b_knn_ADC", "b_knn_SCC", "c_maxsim",
                "conf_pct", "real_pct", "k"]
        (d / "thresholds.json").write_text(json.dumps({x: thr_all[x] for x in keep}, indent=2))

        if (d / "reference_bank.safetensors").exists():
            continue
        # Fitur referensi = patch TRAIN asli fold k (sama seperti f_tr di 04b).
        tr = ps[(ps.fold == k) & (ps.split == "train")].reset_index(drop=True)
        models = [eng_load_clf(d / f"classifier_{t}.safetensors", eng.device) for t in CLF_TAGS]
        feats = []
        for i in range(0, len(tr), 16):
            x = torch.cat([eng.to_tensor(Image.open(ROOT / p)) for p in tr.patch_path[i:i + 16]])
            feats.append(eng.embed(models, x)[1])
        save_file({"features": torch.cat(feats).contiguous(),
                   "labels": torch.tensor(tr.label.values, dtype=torch.int64)},
                  d / "reference_bank.safetensors")
        (d / "reference_patches.txt").write_text("\n".join(stem(p) for p in tr.patch_path))
        print(f"Filter fold {k}: {len(tr)} patch train -> bank fitur")
        del models
        torch.cuda.empty_cache()


def eng_load_clf(path, device):
    import timm
    from safetensors.torch import load_file
    m = timm.create_model("efficientnet_b0", pretrained=False, num_classes=2)
    m.load_state_dict(load_file(path))
    return m.to(device).eval()


def verify(eng, n=24):
    """Skor web harus sama dengan skor penelitian (selisih hanya pembulatan 4 desimal)."""
    worst = {"a": 0, "b": 0, "c": 0}
    mismatch = 0
    for k in FOLDS:
        df = pd.read_csv(ROOT / "outputs" / "filter" / f"fold{k}_scores.csv").sample(n, random_state=k)
        for _, r in df.iterrows():
            s = eng.score(Image.open(ROOT / r.path), k, CLS_DIR[r.superclass])
            worst["a"] = max(worst["a"], abs(s["a"]["score"] - r.p_intended))
            worst["b"] = max(worst["b"], abs(s["b"]["score"] - r.knn_dist))
            worst["c"] = max(worst["c"], abs(s["c"]["score"] - r.max_sim_train))
            same = (s["a"]["pass"] == r.pass_a and s["b"]["pass"] == r.pass_b
                    and s["c"]["pass"] == r.pass_c and s["nn_patch"] == stem(r.nn_train_path))
            mismatch += not same
    print(f"VERIFIKASI {5 * n} gambar: selisih maks a={worst['a']:.5f} b={worst['b']:.5f} "
          f"c={worst['c']:.5f} | status lolos/tetangga beda: {mismatch}")
    return worst, mismatch


# ---------------------------------------------------------------- aset web
def build_web(ps, man):
    WEB.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    # Thumbnail semua patch asli (untuk 'tetangga terdekat' filter c).
    for p in ps.patch_path.unique():
        jpg(ROOT / p, WEB / "thumbs" / f"{stem(p)}.jpg", 256, 85)

    meta = {"folds": {}}
    gal = []
    for k in FOLDS:
        thr = json.loads((HF / core.FILTER_NAME / f"fold{k}" / "thresholds.json").read_text())
        meta["folds"][k] = thr
        df = pd.read_csv(ROOT / "outputs" / "filter" / f"fold{k}_scores.csv").merge(
            man[["path", "mag_prompt"]], on="path")
        # Gambar yang BENAR-BENAR dipakai di Tahap 5 (top-200 per kondisi, selection_N200.csv),
        # supaya label "dipakai di penelitian" di web bukan tebakan.
        sel = pd.read_csv(ROOT / "outputs" / "selection" / "selection_N200.csv")[
            ["path", "C2", "C3", "C4"]].rename(columns=lambda x: "sel_" + x if x != "path" else x)
        df = df.merge(sel, on="path", how="left")
        for col in ("sel_C2", "sel_C3", "sel_C4"):
            df[col] = df[col].fillna(False).astype(bool)
        for c in ("aca", "scc"):
            d = df[df.superclass == c]
            top = d[d.sel_C4 & d.C4]
            picks = [("terpilih", top.sample(min(12, len(top)), random_state=k)),
                     ("lolos", d[d.C4].sample(min(20, int(d.C4.sum())), random_state=k)),
                     ("gagal_a", d[~d.pass_a].nsmallest(10, "p_intended")),
                     ("gagal_b", d[~d.pass_b].nlargest(10, "knn_dist")),
                     ("mirip_train", d.nlargest(10, "max_sim_train"))]
            seen = set()
            for cat, sub in picks:
                for _, r in sub.iterrows():
                    if r.path in seen:
                        continue
                    seen.add(r.path)
                    jpg(ROOT / r.path, WEB / "gallery" / f"{stem(r.path)}.jpg", 384)
                    gal.append({
                        "id": stem(r.path), "fold": k, "cls": CLS_DIR[c], "seed": int(r.seed),
                        "mag": r.mag_prompt, "cat": cat,
                        "a": round(float(r.p_intended), 4), "b": round(float(r.knn_dist), 4),
                        "c": round(float(r.max_sim_train), 4),
                        "pa": bool(r.pass_a), "pb": bool(r.pass_b), "pc": bool(r.pass_c),
                        "sel": [x for x in ("C2", "C3", "C4") if r["sel_" + x]],
                        "nn": stem(r.nn_train_path)})
    (WEB / "gallery.json").write_text(json.dumps(gal))
    print(f"Galeri: {len(gal)} gambar")

    # Kuis: patch asli vs sintetis, SEMUA dikompres JPG yang sama supaya
    # format file/artefak kompresi tidak jadi petunjuk jawaban.
    real = ps.drop_duplicates("patch_path")
    real = real[real.tissue_frac >= 0.6].sample(120, random_state=1)
    syn = man.sample(120, random_state=1)
    quiz = []
    for i, (_, r) in enumerate(real.iterrows()):
        jpg(ROOT / r.patch_path, WEB / "quiz" / f"q{i:03d}r.jpg", 384)
        quiz.append({"img": f"q{i:03d}r", "real": True, "cls": CLS_DIR[r.superclass],
                     "sub": r.subclass, "mag": r.magnification})
    for i, (_, r) in enumerate(syn.iterrows()):
        jpg(ROOT / r.path, WEB / "quiz" / f"q{i:03d}s.jpg", 384)
        quiz.append({"img": f"q{i:03d}s", "real": False, "cls": CLS_DIR[r.superclass],
                     "fold": int(r.fold), "seed": int(r.seed)})
    rng.shuffle(quiz)
    (WEB / "quiz.json").write_text(json.dumps(quiz))
    print(f"Kuis: {len(quiz)} gambar")

    # Hasil penelitian (angka dari Tahap 5-6 & revisi), tanpa diubah.
    def rec(p):
        return json.loads(pd.read_csv(p).to_json(orient="records"))
    res = {
        "metrics": rec(ROOT / "outputs/eval/bootstrap_metrics.csv"),
        "diffs": rec(ROOT / "outputs/eval/bootstrap_diffs.csv"),
        "kid": rec(ROOT / "outputs/eval/kid_fid.csv"),
        "retention": rec(ROOT / "outputs/filter/summary.csv"),
        "colornorm": rec(ROOT / "outputs/revision/colornorm_summary.csv"),
        "colornorm_diffs": rec(ROOT / "outputs/revision/bootstrap_revision_diffs.csv"),
        "random_draws": rec(ROOT / "outputs/revision/random_draws_summary.csv"),
    }
    (WEB / "results.json").write_text(json.dumps(res))
    meta["device"] = None
    (WEB / "meta.json").write_text(json.dumps(meta, indent=1))
    print("Hasil & meta: OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="hanya cek skor web = skor penelitian")
    ap.add_argument("--web_only", action="store_true", help="hanya bangun ulang aset web (JSON/gambar)")
    args = ap.parse_args()
    if args.web_only:
        build_web(pd.read_csv(ROOT / "outputs" / "patch_splits.csv", keep_default_na=False),
                  pd.read_csv(ROOT / "outputs" / "synthetic_manifest.csv"))
        return
    eng = core.Engine()
    if not args.verify:
        ps = pd.read_csv(ROOT / "outputs" / "patch_splits.csv", keep_default_na=False)
        man = pd.read_csv(ROOT / "outputs" / "synthetic_manifest.csv")
        build_lora()
        build_filter(eng, ps)
        build_web(ps, man)
    verify(eng)


if __name__ == "__main__":
    main()
