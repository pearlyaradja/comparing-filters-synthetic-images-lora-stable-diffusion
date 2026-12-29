---
license: cc-by-4.0
library_name: timm
pipeline_tag: image-classification
tags:
  - efficientnet
  - histopathology
  - lung-cancer
  - medical-imaging
  - synthetic-data
  - data-filtering
datasets:
  - LungHist700
---

# HistoPearl-Filter

HistoPearl is the release name for the two sets of models from the study below. This one was first
uploaded as Pearlyaradja-LungFilter; the weights are unchanged.

Three automatic quality checks for synthetic lung histopathology patches, built for the images
of [HistoPearl-Diffusion](https://huggingface.co/{HF_USER}/HistoPearl-Diffusion). Each fold
holds a small EfficientNet-B0 ensemble, the features of the real training patches, and the
cutoffs for every check.

They come from the study *Comparing Filters for Synthetic Images from LoRA-Tuned Stable
Diffusion in Lung Cancer Histopathology Classification* by Muhammad Hanif Pearlyaradja
and Rifki Wijaya,
which won the **Best Paper Award at ICICyTA 2026**.

See the checks at work on 200 AI-made images at the Pearlyaradja Lung Lab website:
https://pearlyaradja-lung-lab.pages.dev

> For research and teaching only. This classifier sorts synthetic images; it is not a
> diagnostic tool and must not be used on patients.

## The three checks

| Check | What it asks | Score | Passes when |
|---|---|---|---|
| (a) Class consistency | Does the checker see the class that was asked for? | ensemble probability of the intended class | at least the 10th percentile of real validation patches of that class |
| (b) Realism | Does it look like real tissue? | mean cosine distance to the 5 nearest real training patches of the same class | at most the 95th percentile of real validation patches |
| (c) Memorization | Is it a near copy of a training patch? | highest cosine similarity to any real training patch | at most the cutoff set from real validation patches |

All cutoffs were calibrated on the real validation patches of each fold, never on test data.
They are stored in `fold{k}/thresholds.json`.

## What is in this repo

```
fold{0..4}/classifier_v3.safetensors      # EfficientNet-B0, seed 0
fold{0..4}/classifier_v3s1.safetensors    # seed 1
fold{0..4}/classifier_v3s2.safetensors    # seed 2
fold{0..4}/reference_bank.safetensors     # features of the real training patches of the fold
fold{0..4}/reference_patches.txt          # which patches those are (LungHist700 names)
fold{0..4}/thresholds.json                # cutoffs for checks a, b, c
```

## How it was trained

- `timm` EfficientNet-B0 started from ImageNet weights and fully fine-tuned for ADC vs SCC on
  real LungHist700 patches of the fold's training patients.
- Strong augmentation, including H&E stain jitter, so the checker learns structure rather than color.
- Three seeds per fold, averaged, with 8-way flip and rotation at test time.
- Mean over the five folds on real validation patches: Macro-F1 0.834, AUC 0.930.

Splits are patient-level. No patient appears in both training and validation or test within a fold.

## Use it

```python
import timm, torch, json
from safetensors.torch import load_file
from huggingface_hub import snapshot_download

d = snapshot_download("{HF_USER}/HistoPearl-Filter", allow_patterns="fold0/*")
models = []
for tag in ["v3", "v3s1", "v3s2"]:
    m = timm.create_model("efficientnet_b0", pretrained=False, num_classes=2)
    m.load_state_dict(load_file(f"{d}/fold0/classifier_{tag}.safetensors"))
    models.append(m.eval())
thresholds = json.load(open(f"{d}/fold0/thresholds.json"))
# Input: 512x512 RGB, ImageNet mean/std. Class 0 = ADC, class 1 = SCC.
```

The full scoring code (ensemble, test-time augmentation, kNN realism and memorization) is in
`core.py` in this repo.

## What the study found

Filtered images were compared with unfiltered ones and with 10 random draws of the same size.
The realism check alone gave the best classifier at first, but its lead disappeared after the
synthetic colors were normalized, which suggests it partly picked images by color. Stacking
all three checks did not beat random picking. The cohort is small (45 patients), so treat
these as pilot results.

## Credits and license

- Training images: LungHist700 (CC BY 4.0). These weights are released under CC BY 4.0.
- Architecture: EfficientNet-B0 via `timm`, ImageNet initialization.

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
