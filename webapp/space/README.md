---
title: Pearlyaradja Lung Lab
emoji: 🔬
colorFrom: purple
colorTo: pink
sdk: static
app_file: index.html
pinned: false
license: creativeml-openrail-m
short_description: AI-made lung histopathology for med students
models:
  - {HF_USER}/HistoPearl-Diffusion
  - {HF_USER}/HistoPearl-Filter
  - stable-diffusion-v1-5/stable-diffusion-v1-5
---

# Pearlyaradja Lung Lab

Website: https://pearlyaradja-lung-lab.pages.dev

An interactive site built on the study *Comparing Filters for Synthetic Images from LoRA-Tuned
Stable Diffusion in Lung Cancer Histopathology Classification* by Muhammad Hanif Pearlyaradja
and Rifki Wijaya,
**Best Paper Award, ICICyTA 2026**. It is made for medical students, and you don't need any code.

- Open AI-made histopathology images of ADC or SCC and see how three automatic checks grade them.
- Browse a gallery of images that passed and failed, with the reason for each.
- Take a 10-image quiz: real patient photo or AI?
- Check your own H&E histopathology image: does it look real or AI-made, and does it look more like
  ADC or SCC? You get scores for both. The check runs in your browser, so your image is never uploaded.
- Read what the study found, in plain words.

This is a static site, so the 200 studio images were made ahead of time with the two models below.
They are shown with their real check scores, including the ones that fail.

Models: [HistoPearl-Diffusion](https://huggingface.co/{HF_USER}/HistoPearl-Diffusion) and
[HistoPearl-Filter](https://huggingface.co/{HF_USER}/HistoPearl-Filter).

The image checker uses fifteen small models: five that I trained later to tell real from AI, and ten for
ADC or SCC (five from HistoPearl-Filter, five trained later). The ten later models are not part of the paper.
The checker can be wrong.

For learning and research only, not for diagnosis. Real photos: LungHist700 (CC BY 4.0).
Base model: Stable Diffusion 1.5 (CreativeML OpenRAIL-M), which forbids medical use.
