# Comparing Filters for Synthetic Images from LoRA-Tuned Stable Diffusion

Code for **"Comparing Filters for Synthetic Images from LoRA-Tuned Stable Diffusion in Lung Cancer Histopathology Classification"** (M. H. Pearlyaradja and R. Wijaya, Telkom University). Best Paper Award, ICICyTA 2026.

- Try it in your browser: https://pearlyaradja-lung-lab.pages.dev
- Models: [HistoPearl-Diffusion](https://huggingface.co/Pearlyaradja/HistoPearl-Diffusion) (LoRA adapters) and [HistoPearl-Filter](https://huggingface.co/Pearlyaradja/HistoPearl-Filter) (filter classifiers)

We train one LoRA adapter for Stable Diffusion v1.5 per class (adenocarcinoma, squamous cell carcinoma) and per patient-level fold of [LungHist700](https://doi.org/10.6084/m9.figshare.25459174), generate 10,000 patches, and score each one for class consistency, feature-space realism, and memorization. EfficientNet-B0 classifiers trained with each selection are then compared with real-only training using a patient-cluster bootstrap.

## Pipeline

| Stage | Scripts | Output |
|---|---|---|
| 1. Data preparation | `01_data_prep.py`, `01b_split.py`, `01c_crop_patches.py` | patient-level folds, 512×512 patches |
| 2. LoRA fine-tuning | `02_train_lora.py`, `02b_check_lora.py` | one adapter per class and fold |
| 3. Generation | `03a_cfg_sweep.py`, `03_generate.py` | 1,000 images per class and fold |
| 4. Filtering | `04a_train_filter_clf.py`, `04b_filter_scores.py`, `04e_select_topn.py` (+ diagnostics `04c`, `04d`, `04f`, `04g`) | filter scores, top-200 selections C1–C4 |
| 5. Downstream training | `05_train_downstream.py`, `05c_color_check.py`, `05d_summarize.py` | 75 runs (5 folds × 5 conditions × 3 seeds) |
| 6. Evaluation | `06a_bootstrap.py`, `06b_kid_fid.py`, `06c_plot.py`, `06d_patient_level.py`, `06e_visual_examples.py` | bootstrap CIs, KID/FID, patient-level results |
| 7. Extra analyses | `07a_random_draws.py`, `07b_color_normalize.py`, `07d_plot_color_norm.py`, `07e_revision_summary.py`, `07f_bootstrap_revision.py` | 105 more runs: color-normalized C1–C4 (60) and nine more random draws R1–R9 (45) |

Conditions: C0 real only, C1 random synthetic, C2 realism, C3 class consistency + memorization, C4 all filters (200 synthetic images per class and fold in C1–C4).

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

1. Download LungHist700 and place the class folders in `data/raw/` (`aca_bd`, `aca_md`, `aca_pd`, `scc_bd`, `scc_md`, `scc_pd`) and the metadata file at `data/metadata.csv`.
2. Download Stable Diffusion v1.5 (diffusers format) to `models/sd-v1-5/`.
3. Run the stages in order from the repository root. Each script has `--help`; the settings used in the paper are:

```bash
python src/01_data_prep.py
python src/01b_split.py
python src/01c_crop_patches.py
# for each fold k in 0..4 and class c in aca, scc
python src/02_train_lora.py --fold k --superclass c --max_train_steps 1000
python src/03_generate.py --folds k --n_per_class 1000 --cfg 4.5
# filter classifier: three seeds per fold, strong augmentation
python src/04a_train_filter_clf.py --fold k --epochs 15 --tag v3 --aug strong
python src/04a_train_filter_clf.py --fold k --epochs 15 --tag v3s1 --aug strong --seed 1
python src/04a_train_filter_clf.py --fold k --epochs 15 --tag v3s2 --aug strong --seed 2
python src/04b_filter_scores.py --folds k --clf "v3+v3s1+v3s2" --tta --out filter
python src/04e_select_topn.py --n 200 --main_n 200
# for each fold k, condition C in C0..C4 and seed s in 0..2
python src/05_train_downstream.py --fold k --cond C --seed s
python src/05d_summarize.py
python src/06a_bootstrap.py
python src/06b_kid_fid.py
python src/06d_patient_level.py
python src/06g_copy_check.py
# extra analyses: color normalization and repeated random draws
python src/07a_random_draws.py
python src/07b_color_normalize.py
# for each fold k, condition C in C1..C4 and seed s in 0..2
python src/05_train_downstream.py --fold k --cond C --seed s --syn_dir synthetic_colornorm --tag cn
# for each fold k and random draw R in R1..R9
python src/05_train_downstream.py --fold k --cond R --seed 0
python src/07e_revision_summary.py
python src/07f_bootstrap_revision.py
```

The SCC adapter of fold 0 was retrained with `--seed 1234` (see the paper).

Everything ran on one 6 GB laptop GPU; LoRA training used fp16, gradient checkpointing, and batch size 1 with gradient accumulation.

## Results

`results/` contains the numbers behind the paper, so you can check the analysis without retraining anything. The scripts write to `outputs/`; `results/` is a copy of the relevant files with the same subfolders, so rename it to `outputs/` (or copy it there) to run the evaluation scripts on it.

- `splits.csv`, `patch_splits.csv`: patient-level folds and patch assignments
- `synthetic_manifest.csv`: prompt, seed, and settings of every generated image
- `filter/`: per-image filter scores and validation-calibrated thresholds per fold, KID of the synthetic sets per fold (`kid_check.csv`), the retraining check of the fold 0 SCC adapter (`retrain_fold0_scc.csv`)
- `filter_clf/compare_tta.csv`: validation macro-F1 and AUC of the filter classifiers
- `selection/`: which images were selected for C1–C4 (`selection_N200.csv`) and for the random draws R1–R9 (`selection_N200_random.csv`)
- `downstream/`: test predictions, metrics and settings of all 180 runs: 75 main runs (`fold{k}_C{0-4}_s{seed}`), 60 with color-normalized synthetic images (`..._cn`), 45 with other random draws (`fold{k}_R{1-9}_s0`)
- `revision/`: summaries and patient-cluster bootstrap of the 105 extra runs
- `eval/`: bootstrap CIs and paired differences (also leave-one-fold-out), KID/FID, patient-level results, and the pixel check of the two images flagged as possible copies (`copy_check.csv`, `copy_check.png`)

Generated images and weights are too large for the repository. The LoRA adapters and filter classifiers are on Hugging Face (links at the top).

## Website (not part of the paper)

`webapp/` holds the code of Pearlyaradja Lung Lab. `src/08a`-`08k` train and test the extra image checker on the site (real or AI-made, ADC or SCC). They were written after the paper and none of its results depend on them.

The checker's 15 ONNX files are not in this repository. Download them from the [Space](https://huggingface.co/spaces/Pearlyaradja/Pearlyaradja-Lung-Lab/tree/main/static/detector) into `webapp/static/detector/`. The browser runtime is not included either: put `ort.wasm.min.js`, `ort-wasm-simd-threaded.mjs` and `ort-wasm-simd-threaded.wasm` from the `dist/` folder of the npm package `onnxruntime-web` 1.31.1 into `webapp/static/vendor/ort/`. `webapp/prepare_assets.py` rebuilds the gallery, quiz and result files from `outputs/`.

The website and models are for research and education, not for diagnosis.

## License and data

The code is released under the MIT License (see `LICENSE`). LungHist700 is released by its authors under CC BY 4.0. If you use it, please cite their paper.
