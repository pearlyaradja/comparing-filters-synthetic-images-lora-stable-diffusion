"""Kebalikan 08d: gambar AI yang cara buatnya TIDAK ada di data latih pendeteksi. Tanpa training.
Menguji gambar AI yang lolos (disebut asli). Semua tetap berbasis SD 1.5; pembuat lain belum diuji.
Output: data/processed/synthetic_unseen/{grup}/, outputs/ai_detector/unseen_ai.csv"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from diffusers import EulerAncestralDiscreteScheduler, EulerDiscreteScheduler, StableDiffusionImg2ImgPipeline
from PIL import Image
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent.parent


def load(name, f):
    s = importlib.util.spec_from_file_location(name, ROOT / "src" / f)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m


gen, det = load("gen", "03_generate.py"), load("det", "08a_train_ai_detector.py")
OUT, N, B = ROOT / "data/processed/synthetic_unseen", 48, 4
pipe = gen.build_pipeline("cuda")
dpm = pipe.scheduler
real = {c: sorted((ROOT / "data/processed/external_lc25000" / f"lung_{c}").glob("*.jpeg"))[:N // 2] for c in ("aca", "scc")}
# grup: (pakai LoRA, kekuatan LoRA, guidance, langkah, scheduler, dari foto asli LC25000?)
G = {"sd_polos": (False, 0, 7.5, 30, EulerDiscreteScheduler, False),
     "lora_setengah": (True, .5, 7.5, 30, EulerAncestralDiscreteScheduler, False),
     "lora_guidance2": (True, 1., 2.0, 50, EulerDiscreteScheduler, False),
     "foto_diubah_ai": (True, 1., 4.5, 40, None, True)}
for g, (lora, w, cfg, steps, sch, i2i) in G.items():
    (OUT / g).mkdir(parents=True, exist_ok=True)
    for c in ("aca", "scc"):
        pipe.unload_lora_weights()
        if lora:
            pipe.load_lora_weights(ROOT / f"outputs/lora/fold1_{c}")
        pipe.scheduler = sch.from_config(dpm.config) if sch else dpm
        run = StableDiffusionImg2ImgPipeline(**pipe.components, requires_safety_checker=False) if i2i else pipe
        run.set_progress_bar_config(disable=True)
        for i in range(0, N // 2, B):
            if all((OUT / g / f"{c}_{i + j:02d}.png").exists() for j in range(B)):
                continue
            kw = dict(image=[Image.open(f).convert("RGB").resize((512, 512), Image.BICUBIC) for f in real[c][i:i + B]],
                      strength=0.5) if i2i else {}
            if lora:
                kw["cross_attention_kwargs"] = {"scale": w}
            ims = run([gen.make_prompt(c, "20x")] * B, num_inference_steps=steps, guidance_scale=cfg,
                      generator=[torch.Generator("cuda").manual_seed(77_000 + i + j) for j in range(B)], **kw).images
            for j, im in enumerate(ims):
                im.save(OUT / g / f"{c}_{i + j:02d}.png")
    print("dibuat", g, flush=True)
del pipe, run; torch.cuda.empty_cache()

rows = []
for tag in sys.argv[1:] or ("", "_v2"):
    for k in range(5):
        m = det.clf4a.build_model().to("cuda").eval()
        m.load_state_dict(load_file(ROOT / f"outputs/ai_detector/fold{k}{tag}/best.safetensors"))
        for g in G:
            fs = sorted((OUT / g).glob("*.png"))
            for mode in ("asli", "jpeg60"):
                ims = [Image.open(f).convert("RGB") for f in fs]
                ims = [det.jpeg(i, 60) for i in ims] if mode == "jpeg60" else ims
                x = torch.stack([torch.from_numpy(np.asarray(i).copy()).permute(2, 0, 1).float() / 255 for i in ims])
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    q = torch.cat([torch.softmax(m(b.to("cuda")).float(), 1)[:, 1].cpu()
                                   for b in ((x - det.clf4a.MEAN) / det.clf4a.STD).split(12)])
                rows += [(tag or "_v1", k, g, mode, f.name, float(v)) for f, v in zip(fs, q)]
d = pd.DataFrame(rows, columns=["versi", "model", "grup", "simpan", "file", "p_ai"])
d.to_csv(ROOT / f"outputs/ai_detector/unseen_ai{''.join(sys.argv[1:])}.csv", index=False)
d["tertangkap"] = (d.p_ai >= .5) * 100.
print(d.pivot_table(index=["versi", "grup", "simpan"], columns="model", values="tertangkap", sort=False).round(0).to_string())
e = d.groupby(["versi", "grup", "simpan", "file"], sort=False).p_ai.mean().reset_index(); e["t"] = (e.p_ai >= .5) * 100.
print("Rata-rata 5 model\n", e.pivot_table(index=["versi", "grup"], columns="simpan", values="t", sort=False).round(1).to_string())
s = Image.new("RGB", (6 * 220, len(G) * 220))
for r, g in enumerate(G):
    for c, f in enumerate(sorted((OUT / g).glob("*.png"))[::8]):
        s.paste(Image.open(f).resize((220, 220)), (c * 220, r * 220))
s.save(ROOT / "outputs/ai_detector/unseen_ai_contoh.png")
