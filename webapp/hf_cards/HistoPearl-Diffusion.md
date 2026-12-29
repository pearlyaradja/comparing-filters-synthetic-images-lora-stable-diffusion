---
license: creativeml-openrail-m
base_model: stable-diffusion-v1-5/stable-diffusion-v1-5
library_name: diffusers
pipeline_tag: text-to-image
tags:
  - lora
  - stable-diffusion
  - histopathology
  - lung-cancer
  - medical-imaging
  - synthetic-data
datasets:
  - LungHist700
---

# HistoPearl-Diffusion

HistoPearl is the release name for the two sets of models from the study below. This one was first
uploaded as Pearlyaradja-LungLoRA; the weights are unchanged.

LoRA adapters for Stable Diffusion 1.5 that make H&E lung cancer histopathology patches:
adenocarcinoma (ADC) or squamous cell carcinoma (SCC).

They come from the study *Comparing Filters for Synthetic Images from LoRA-Tuned Stable
Diffusion in Lung Cancer Histopathology Classification* by Muhammad Hanif Pearlyaradja
and Rifki Wijaya,
which won the **Best Paper Award at ICICyTA 2026**.

You can try them without code at the Pearlyaradja Lung Lab website:
https://pearlyaradja-lung-lab.pages.dev

> For research and teaching only. These images are not real patients and must not be used
> for diagnosis or to interpret medical results. The Stable Diffusion license also forbids
> that use.

## What is in this repo

Ten adapters: five cross-validation folds, one adapter per cancer type per fold.

```
fold{0..4}/adc/pytorch_lora_weights.safetensors
fold{0..4}/scc/pytorch_lora_weights.safetensors
fold{k}/{adc|scc}/train_config.json   # settings and the training patient IDs of that fold
```

One adapter per class was a deliberate choice. A single adapter trained on both classes
ignored the class word in the prompt (the same seed gave almost the same image for ADC and
SCC), so the class is now set by the training data instead of the prompt.

The folds are patient-level splits of LungHist700. An adapter from fold k never saw the
validation or test patients of fold k, so pick the fold that matches the data you evaluate on.

## How it was trained

| Setting | Value |
|---|---|
| Base model | Stable Diffusion 1.5 (UNet attention layers only, base weights frozen) |
| Data | LungHist700 ADC and SCC images, cut into 512x512 patches, training patients of the fold only |
| LoRA rank | 16 |
| Learning rate | 1e-4, 100 warmup steps |
| Batch | 1 with gradient accumulation 4 (effective 4) |
| Steps | 1,000 per adapter |
| Loss | MSE between predicted and actual noise |
| Precision | fp16 with gradient checkpointing (laptop GPU, 6 GB) |

Prompt used in training and generation:

```
H&E stained lung histopathology, {adenocarcinoma | squamous cell carcinoma}, {20x | 40x} magnification
```

The adapters learned the class well but mostly ignore the magnification word.

## Use it

```python
import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16, safety_checker=None,
).to("cuda")
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

pipe.load_lora_weights("{HF_USER}/HistoPearl-Diffusion", subfolder="fold0/adc")
image = pipe(
    "H&E stained lung histopathology, adenocarcinoma, 20x magnification",
    num_inference_steps=25, guidance_scale=4.5,
    generator=torch.Generator("cuda").manual_seed(1000000),
).images[0]
```

Guidance 4.5 gave colors closest to the real training patches. At 7.5 the images turn too
saturated and magenta.

## What the study found

The study made 1,000 images per class per fold (10,000 in all), graded them with three
automatic checks ([HistoPearl-Filter](https://huggingface.co/{HF_USER}/HistoPearl-Filter)),
and trained an ADC-vs-SCC classifier with different mixes. Adding synthetic images raised ADC
recall by about 6 points. The realism-filtered set scored best at first (Macro-F1 0.765 vs
0.727 with real images only), but that lead disappeared once the synthetic colors were
normalized. The cohort is small (45 patients) and most of the gain came from one fold, so
read these numbers as a pilot result.

## Limits

- Synthetic images lean more magenta and saturated than real slides, and SCC more so than ADC.
- Trained on one public dataset from one center. Other stains, scanners or tissue types were not tested.
- No pathologist rated the images.

## Credits and license

- Training images: LungHist700 (CC BY 4.0).
- Base model: Stable Diffusion 1.5, CreativeML OpenRAIL-M. These adapters are derivatives and
  carry the same license and its use restrictions.

## Cite the paper

If these models help your work, please cite:

```bibtex
@inproceedings{pearlyaradja2026lungfilters,
  title     = {Comparing Filters for Synthetic Images from LoRA-Tuned Stable Diffusion in Lung Cancer Histopathology Classification},
  author    = {Pearlyaradja, Muhammad Hanif and Wijaya, Rifki},
  booktitle = {International Conference on Intelligent Cybernetics Technology and Applications (ICICyTA)},
  year      = {2026},
  note      = {Best Paper Award}
}
```

I'm open to research collaborations on this topic. You can reach me on
[LinkedIn](https://www.linkedin.com/in/hanif-pearlyaradja/).
