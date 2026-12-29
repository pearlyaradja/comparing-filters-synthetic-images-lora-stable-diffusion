"""
Inti model untuk web demo Pearlyaradja Lung Lab.

Tidak ada training di sini: file ini hanya MEMUAT model yang sudah dilatih di
Tahap 2 (LoRA, src/02_train_lora.py) dan Tahap 4 (classifier filter,
src/04a_train_filter_clf.py), lalu memakainya untuk inference.

Logika 3 filter disalin dari src/04b_filter_scores.py supaya skor di web SAMA
dengan skor di penelitian (diverifikasi oleh prepare_assets.py --verify):
  (a) class consistency : p(kelas yang dimaksud) >= ambang a kelas itu
  (b) realism           : jarak kosinus rata-rata ke 5 patch train asli terdekat
                          (kelas sama) <= ambang b kelas itu
  (c) memorization      : kemiripan kosinus maksimum ke patch train asli mana pun
                          <= ambang c
Ambang dikalibrasi dari patch VAL asli tiap fold (lihat thresholds.json).

Lokasi model:
  - lokal  : webapp/build/hf/HistoPearl-Diffusion dan .../HistoPearl-Filter
             (dibuat prepare_assets.py), base SD 1.5 dari models/sd-v1-5
  - Space  : diunduh dari Hugging Face Hub (HF_USER/HistoPearl-Diffusion, dst.)
"""
import json
import os
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LORA_NAME = "HistoPearl-Diffusion"
FILTER_NAME = "HistoPearl-Filter"
HF_USER = os.environ.get("HF_USER", "Pearlyaradja")
SD_HUB_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"

CLASSES = {"adc": {"label": 0, "name": "adenocarcinoma"},
           "scc": {"label": 1, "name": "squamous cell carcinoma"}}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
K_NN = 5


def _repo_dir(name):
    """Folder lokal hasil prepare_assets.py; kalau tidak ada (di Space), unduh dari Hub."""
    local = HERE / "build" / "hf" / name
    if local.exists():
        return local
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(f"{HF_USER}/{name}"))


def _sd_path():
    # Aturan project: SD 1.5 selalu dari folder lokal kalau ada; Hub hanya untuk Space.
    local = ROOT / "models" / "sd-v1-5"
    return (local, True) if local.exists() else (SD_HUB_ID, False)


def make_prompt(cls, mag):
    # HARUS identik dengan make_prompt di src/02_train_lora.py & 03_generate.py
    return (f"H&E stained lung histopathology, {CLASSES[cls]['name']}, "
            f"{mag} magnification")


class Engine:
    """Satu objek untuk seluruh server: pipeline SD + classifier filter per fold.
    Dimuat malas (saat pertama dipakai) supaya halaman web langsung bisa dibuka."""

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # fp16 hanya di GPU; di CPU fp16 lambat/tidak didukung untuk banyak operasi.
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.lock = threading.Lock()  # satu generate pada satu waktu (VRAM 6 GB)
        self.pipe = None
        self.active_lora = None
        self.filters = {}
        self.lora_dir = None
        self.filter_dir = None

    # ------------------------------------------------------------ generator
    def _load_pipe(self):
        from diffusers import (AutoencoderKL, DPMSolverMultistepScheduler,
                               StableDiffusionPipeline, UNet2DConditionModel)
        from transformers import CLIPTextModel, CLIPTokenizer
        path, local = _sd_path()
        kw = dict(local_files_only=local)
        dt = self.dtype
        # Dirakit manual (sama seperti 03_generate.py): tanpa safety_checker,
        # supaya from_pretrained tidak mencoba mengunduh komponen yang tidak ada.
        self.pipe = StableDiffusionPipeline(
            vae=AutoencoderKL.from_pretrained(path, subfolder="vae", torch_dtype=dt, **kw),
            text_encoder=CLIPTextModel.from_pretrained(path, subfolder="text_encoder",
                                                       torch_dtype=dt, **kw),
            tokenizer=CLIPTokenizer.from_pretrained(path, subfolder="tokenizer", **kw),
            unet=UNet2DConditionModel.from_pretrained(path, subfolder="unet",
                                                      torch_dtype=dt, **kw),
            scheduler=DPMSolverMultistepScheduler.from_pretrained(path, subfolder="scheduler", **kw),
            safety_checker=None, feature_extractor=None, requires_safety_checker=False,
        ).to(self.device)
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.vae.enable_slicing()
        self.lora_dir = _repo_dir(LORA_NAME)

    def _use_lora(self, fold, cls):
        key = (fold, cls)
        if self.active_lora == key:
            return
        # Wajib bongkar LoRA sebelumnya: LoRA kelas lain tidak boleh ikut aktif.
        self.pipe.unload_lora_weights()
        self.pipe.load_lora_weights(self.lora_dir / f"fold{fold}" / cls)
        self.active_lora = key

    @torch.no_grad()
    def _decode(self, latents):
        lat = latents / self.pipe.vae.config.scaling_factor
        img = self.pipe.vae.decode(lat.to(self.dtype)).sample
        img = (img / 2 + 0.5).clamp(0, 1)[0].permute(1, 2, 0).float().cpu().numpy()
        return Image.fromarray((img * 255).round().astype(np.uint8))

    def generate(self, fold, cls, mag, seed, cfg=4.5, steps=25, n_snap=4):
        """-> (gambar akhir, [(step, gambar antara)]). Gambar antara = latent yang
        masih bernoise di tengah proses denoising, untuk menunjukkan cara kerja difusi."""
        if self.pipe is None:
            self._load_pipe()
        self._use_lora(fold, cls)
        snap_at = set(np.linspace(0, steps - 1, n_snap + 2)[1:-1].round().astype(int).tolist()) if n_snap else set()
        snaps = []

        def cb(pipe, i, t, kw):
            if i in snap_at:
                # Saat CFG aktif, latent di sini sudah digabung (bukan batch ganda).
                snaps.append((i + 1, kw["latents"].detach().clone()))
            return kw

        gen = torch.Generator(self.device.type).manual_seed(int(seed))
        img = self.pipe(make_prompt(cls, mag), num_inference_steps=int(steps),
                        guidance_scale=float(cfg), generator=gen,
                        callback_on_step_end=cb,
                        callback_on_step_end_tensor_inputs=["latents"]).images[0]
        return img, [(s, self._decode(l)) for s, l in snaps]

    # ------------------------------------------------------------ filter
    def _load_filter(self, fold):
        if fold in self.filters:
            return self.filters[fold]
        import timm
        from safetensors.torch import load_file
        if self.filter_dir is None:
            self.filter_dir = _repo_dir(FILTER_NAME)
        d = self.filter_dir / f"fold{fold}"
        models = []
        for f in sorted(d.glob("classifier_*.safetensors")):
            m = timm.create_model("efficientnet_b0", pretrained=False, num_classes=2)
            m.load_state_dict(load_file(f))
            models.append(m.to(self.device).eval())
        bank = load_file(d / "reference_bank.safetensors")
        thr = json.loads((d / "thresholds.json").read_text())
        names = (d / "reference_patches.txt").read_text().split()
        self.filters[fold] = dict(models=models, feats=bank["features"].float(),
                                  labels=bank["labels"].long(), thr=thr, names=names)
        return self.filters[fold]

    @torch.no_grad()
    def embed(self, models, x):
        """x [B,3,H,W] sudah dinormalisasi -> (prob SCC [B], fitur L2 [B,1280]).
        Ensemble 3 classifier x 8 orientasi (TTA), identik dengan 04b_filter_scores.py."""
        x = x.to(self.device)
        p_sum, f_sum, n = 0, 0, 0
        for model in models:
            for flip in (False, True):
                xf = torch.flip(x, dims=[3]) if flip else x
                for k in range(4):
                    v = torch.rot90(xf, k=k, dims=[2, 3])
                    with torch.autocast(self.device.type, dtype=torch.float16,
                                        enabled=self.device.type == "cuda"):
                        f = model.forward_head(model.forward_features(v), pre_logits=True)
                        logits = model.get_classifier()(f)
                    p_sum = p_sum + torch.softmax(logits.float(), 1)[:, 1]
                    f_sum = f_sum + F.normalize(f.float(), dim=1)
                    n += 1
        return (p_sum / n).cpu(), F.normalize(f_sum / n, dim=1).cpu()

    @staticmethod
    def to_tensor(img):
        x = torch.from_numpy(np.asarray(img.convert("RGB")).copy()).permute(2, 0, 1).float() / 255.0
        return (x.unsqueeze(0) - MEAN) / STD

    def score(self, img, fold, cls):
        """Nilai satu gambar dengan 3 filter fold itu. Kembalikan skor, ambang,
        status lolos, dan patch train asli yang paling mirip (untuk filter c)."""
        fb = self._load_filter(fold)
        label = CLASSES[cls]["label"]
        p_scc, feat = self.embed(fb["models"], self.to_tensor(img))
        p_int = float(p_scc[0] if label == 1 else 1 - p_scc[0])
        sim = (feat @ fb["feats"].T)[0]
        same = fb["labels"] == label
        knn = float((1 - sim[same].topk(K_NN).values).mean())
        ms, idx = sim.max(0)
        t = fb["thr"]
        tag = "ADC" if label == 0 else "SCC"
        res = {
            "a": {"score": p_int, "thr": t[f"a_conf_{tag}"], "pass": p_int >= t[f"a_conf_{tag}"]},
            "b": {"score": knn, "thr": t[f"b_knn_{tag}"], "pass": knn <= t[f"b_knn_{tag}"]},
            "c": {"score": float(ms), "thr": t["c_maxsim"], "pass": float(ms) <= t["c_maxsim"]},
            "nn_patch": fb["names"][int(idx)],
            "pred": "SCC" if float(p_scc[0]) >= 0.5 else "ADC",
        }
        a, b, c = res["a"]["pass"], res["b"]["pass"], res["c"]["pass"]
        res["conditions"] = {"C1": True, "C2": b, "C3": a and c, "C4": a and b and c}
        return res
