"""Gambar AI beragam untuk melatih pendeteksi v3 (generation saja, TANPA training).
Per fold 300 gambar: 40% teks->gambar LoRA, 40% foto diubah AI (LoRA), 20% foto diubah AI (SD polos).
Pengaturan diacak per batch. Foto sumber dan LoRA hanya dari fold itu; foto sumber gambar TRAIN = pasien
train, gambar VAL = pasien val, jadi tidak ada pasien test yang ikut.
DISISIHKAN untuk ujian 08e (jangan dipakai di sini): scheduler Euler/Euler a, kekuatan LoRA <= 0.5,
guidance <= 2, dan foto LC25000. Aman dilanjutkan kalau terputus.
Output: data/processed/synthetic_diverse/fold{k}/, outputs/synthetic_diverse_manifest.csv"""
import argparse
import importlib.util
import random
import time
from pathlib import Path

import pandas as pd
import torch
from diffusers import DDIMScheduler, DPMSolverMultistepScheduler, PNDMScheduler, StableDiffusionImg2ImgPipeline
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
s = importlib.util.spec_from_file_location("gen", ROOT / "src" / "03_generate.py")
gen = importlib.util.module_from_spec(s); s.loader.exec_module(gen)
SCH = {"dpm": DPMSolverMultistepScheduler, "ddim": DDIMScheduler, "pndm": PNDMScheduler}
NAMA = {"aca": "adenocarcinoma", "scc": "squamous cell carcinoma"}
PROMPT = ["H&E stained lung histopathology, {n}, {m} magnification", "lung {n}, H&E histology slide",
          "microscope photo of lung tissue, {n}, hematoxylin and eosin", "{n} histopathology, {m}"]
B = 4


def plan(k, c, ps, per_class):
    """Daftar batch; semua pengaturan dari seed tetap supaya bisa diulang persis."""
    r, out, nb = random.Random(9000 + 10 * k + (c == "scc")), [], per_class // B
    for b in range(nb):
        split = "val" if b % 5 == 4 else "train"
        kind = ["teks", "foto_lora", "teks", "foto_lora", "foto_sd"][(b + b // 5) % 5]
        it = dict(fold=k, superclass=c, split=split, jenis=kind, sch=r.choice(list(SCH)), cfg=round(r.uniform(3.5, 9), 2),
                  steps=r.randint(18, 40), scale=round(r.uniform(.65, 1.2), 2), strength=round(r.uniform(.3, .75), 2),
                  prompt=r.choice(PROMPT).format(n=NAMA[c], m=r.choice(["20x", "40x"])), seed=5_000_000 + 10_000 * k + 1000 * (c == "scc") + b * B)
        src = ps[(ps.fold == k) & (ps.split == split) & (ps.superclass == c)]
        it["sumber"] = r.sample(src.patch_path.tolist(), B) if kind != "teks" else [""] * B
        it["path"] = [f"data/processed/synthetic_diverse/fold{k}/{c}_{b * B + j:03d}.png" for j in range(B)]
        out.append(it)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--per_class", type=int, default=152)
    ap.add_argument("--limit", type=int, default=0, help=">0: uji kecil, jumlah batch per kelas")
    a = ap.parse_args()
    ps = pd.read_csv(ROOT / "outputs" / "patch_splits.csv", keep_default_na=False)
    jobs = [b for k in a.folds for c in ("aca", "scc") for b in plan(k, c, ps, a.per_class)[:a.limit or None]]
    src = ps.set_index(["fold", "patch_path"]).split
    for b in jobs:
        assert all(src[(b["fold"], p)] == b["split"] for p in b["sumber"] if p), "foto sumber dari split yang salah"
    todo = [b for b in jobs if not all((ROOT / p).exists() for p in b["path"])]
    print(f"[CHECK] semua foto sumber dari pasien split yang benar; pasien test: 0\n{len(jobs) * B} gambar, sisa {len(todo) * B}")
    pipe = gen.build_pipeline("cuda"); cfg0 = pipe.scheduler.config; now = None; t0 = time.time()
    for i, b in enumerate(todo, 1):
        key = None if b["jenis"] == "foto_sd" else f"fold{b['fold']}_{b['superclass']}"
        if key != now:
            pipe.unload_lora_weights()
            if key:
                pipe.load_lora_weights(ROOT / "outputs/lora" / key)
            now = key
        pipe.scheduler = SCH[b["sch"]].from_config(cfg0)
        run, kw, steps = pipe, {}, b["steps"]
        if b["jenis"] != "teks":
            run = StableDiffusionImg2ImgPipeline(**pipe.components, requires_safety_checker=False)
            run.set_progress_bar_config(disable=True)
            kw = dict(image=[Image.open(ROOT / p).convert("RGB") for p in b["sumber"]], strength=b["strength"])
        if key:
            kw["cross_attention_kwargs"] = {"scale": b["scale"]}
        ims = run([b["prompt"]] * B, num_inference_steps=steps, guidance_scale=b["cfg"],
                  generator=[torch.Generator("cuda").manual_seed(b["seed"] + j) for j in range(B)], **kw).images
        for p, im in zip(b["path"], ims):
            (ROOT / p).parent.mkdir(parents=True, exist_ok=True); im.save(ROOT / p)
        w = int(24 * i / len(todo))
        print(f"  [{'#' * w}{'.' * (24 - w)}] {i * B:4d}/{len(todo) * B}  fold {b['fold']} {b['superclass']} {b['jenis']:9s} "
              f"sisa ~{(time.time() - t0) / i * (len(todo) - i) / 60:.0f} menit", flush=True)
    m = pd.DataFrame([{**b, "path": p, "sumber": q, "label": int(b["superclass"] == "scc")}
                      for b in jobs for p, q in zip(b["path"], b["sumber"])])
    if not a.limit:
        m.to_csv(ROOT / "outputs" / "synthetic_diverse_manifest.csv", index=False)
    print(m.groupby(["split", "jenis"]).size().unstack().to_string())
    print("\nPEMBUATAN GAMBAR SELESAI. Kembali ke chat.")


if __name__ == "__main__":
    main()
