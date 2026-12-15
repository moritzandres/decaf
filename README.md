<div align="center">

# DeCaF: Decoder-Calibrated Flow Matching Preserves Stimulus Information in Synthetic Visual EEG

[![arXiv](https://img.shields.io/badge/arXiv-2612.23737-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.23737)
[![Project Website](https://img.shields.io/badge/Project-Website-2563EB?logo=githubpages&logoColor=white)](https://moritzandres.github.io/decaf/)
[![HuggingFace Weights](https://img.shields.io/badge/HuggingFace-Weights-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/moritzandres/decaf)

<br/>

<img src="figs/overview.png" alt="Overview of DeCaF" width="75%"/>

</div>

<br/>

Official implementation of **DeCaF** (*Decoder-Calibrated Flow Matching*), an image- and subject-conditioned flow-matching Diffusion Transformer over spatio-temporal EEG patches, calibrated against a frozen EEG-to-image REVE decoder during late-stage flow training and sampled with 25 Euler steps at inference. Across 10 subjects of THINGS-EEG2, DeCaF achieves the lowest single-trial `TS-FID` (`2.44`), highest stimulus retention (`TRTS 75.2%`, `TSTR 49.3%`), and raises real-EEG 100-way retrieval from `71.8%` to `82.6%` when used for data augmentation.

Explore interactive results on our [project website](https://moritzandres.github.io/decaf/).

---

## Installation

Install dependencies with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

Pre-trained model weights are hosted on [huggingface](https://huggingface.co/moritzandres/decaf).

---

## Results Summary

Ten-subject test performance on THINGS-EEG2 (mean &plusmn; SD; Top-5 retrieval over 100 test images, chance = 5%):

| Model | Evoked $r$ &uarr; | TS-FID &darr; | TRTS $k=1$ (%) &uarr; | TRTS $k=80$ (%) &uarr; | TSTR $k=1$ (%) &uarr; | TSTR $k=80$ (%) &uarr; |
|---|---|---|---|---|---|---|
| Real (TRTR)&dagger; | n/a | 0.501 &plusmn; 0.13 | 36.9 &plusmn; 6.1 | 71.8 &plusmn; 8.0 | 30.1 &plusmn; 6.0 | 58.3 &plusmn; 11 |
| BERG | **0.585 &plusmn; 0.091** | 64.8 &plusmn; 13 | 47.0 &plusmn; 14 | 47.0 &plusmn; 14 | 6.29 &plusmn; 0.38 | 7.60 &plusmn; 1.6 |
| BERG + $\mathcal{N}$ | 0.442 &plusmn; 0.099 | 4.46 &plusmn; 1.9 | 28.5 &plusmn; 4.3 | 73.8 &plusmn; 9.9 | 23.7 &plusmn; 4.5 | 44.7 &plusmn; 10 |
| Concept2Brain (C2B) | 0.522 &plusmn; 0.089 | 87.1 &plusmn; 16 | 12.1 &plusmn; 4.1 | 12.1 &plusmn; 4.1 | 5.64 &plusmn; 0.25 | 6.90 &plusmn; 1.8 |
| C2B + $\mathcal{N}$ | 0.362 &plusmn; 0.098 | 4.54 &plusmn; 1.9 | 6.08 &plusmn; 0.34 | 6.70 &plusmn; 1.8 | 6.65 &plusmn; 0.77 | 6.40 &plusmn; 1.8 |
| JET | 0.388 &plusmn; 0.075 | 9.80 &plusmn; 4.6 | 10.5 &plusmn; 0.75 | 13.8 &plusmn; 0.63 | 6.11 &plusmn; 0.60 | 6.60 &plusmn; 1.3 |
| **DeCaF (XL)** | 0.430 &plusmn; 0.086 | **2.44 &plusmn; 1.3** | **59.7 &plusmn; 7.5** | **75.2 &plusmn; 6.3** | **25.3 &plusmn; 3.3** | **49.3 &plusmn; 5.1** |

<sub>&dagger; Real reference: TS-FID compares two disjoint halves of 40 test repetitions per image and subject; TRTS and TSTR decoders are trained on all real training images and on the matching half, respectively.</sub>

---

## Usage

> **Quickstart with pre-trained weights:** Download `decaf/xl/*` and `eval_decoders/labram_clip_h/*` from [huggingface](https://huggingface.co/moritzandres/decaf) into `weights/` and jump directly to [Step 4](#4-synthetic-generation--evaluation).

### 1. Data Preparation

Download **THINGS-EEG2** (Gifford et al., 2022) and point `--raw-root` to the directory containing `image_metadata.npy`, `sub-XX/ses-YY/`, `training_images/`, and `test_images/`:

```bash
uv run python scripts/prepare_data.py \
  --raw-root /path/to/THINGS-EEG2 \
  --out-root data/things_eeg2
```

This applies the fixed preprocessing contract (`50 Hz` notch, `1–75 Hz` band-pass, `200 Hz` resampling, per-session channel-wise `RobustScaler`, `-200 ms` to `800 ms` baseline-corrected epochs clamped to `±20`) and caches:
- `dinov2`: `facebook/dinov2-giant` (`1536-d`, generator conditioning & REVE calibration)
- `clip_hidden`: `laion/CLIP-ViT-H-14-laion2B-s32B-b79K` (`1280-d`, retrieval evaluation)
- `clip_proj`: `laion/CLIP-ViT-H-14-laion2B-s32B-b79K` projected `image_embeds` (`1024-d`, image reconstruction)

### 2. Training DeCaF

```bash
# 2.1 Train the frozen REVE calibrator (skip if using the hosted calibrator checkpoint)
uv run python scripts/train_calibrator.py \
  --data-root data/things_eeg2 \
  --out-dir checkpoints/reve_calibrator

# 2.2 Train DeCaF XL (115M params, 150k steps, lambda_dec = 0.01, t_min = 0.2)
uv run python scripts/train_decaf.py \
  --config configs/decaf/xl.yaml \
  --data-root data/things_eeg2 \
  --calibrator-ckpt checkpoints/reve_calibrator/best.ckpt \
  --out-dir checkpoints/decaf_xl
```

Capacity variants (`configs/decaf/{s,m,l,xl,xxl}.yaml`) and objective ablations are selected via `--config` and `--override`:

```bash
uv run python scripts/train_decaf.py --config configs/decaf/xl.yaml --calibrator-ckpt checkpoints/reve_calibrator/best.ckpt --out-dir checkpoints/decaf_xl_mse --override flow.loss.recon=mse
uv run python scripts/train_decaf.py --config configs/decaf/xl.yaml --out-dir checkpoints/decaf_xl_nodec --override flow.loss.weight_decoder=0.0
uv run python scripts/train_decaf.py --config configs/decaf/xl.yaml --calibrator-ckpt checkpoints/reve_calibrator/best.ckpt --out-dir checkpoints/decaf_xl_tmin04 --override flow.loss.decoder.t_min=0.4
```

### 3. Training Baselines

```bash
# BERG (per-subject PCA + linear regression)
uv run python scripts/train_baseline.py --model berg --data-root data/things_eeg2 --out-dir checkpoints/berg

# Concept2Brain (stage 1 VAE, then stage 2 latent regressor)
uv run python scripts/train_baseline.py --model c2b --data-root data/things_eeg2 --out-dir checkpoints/c2b_stage1
uv run python scripts/train_baseline.py --model c2b --data-root data/things_eeg2 --init-from checkpoints/c2b_stage1/best.ckpt --out-dir checkpoints/c2b_stage2 --override concept2brain.stage=latent

# JET (Euler-25 with DINOv2 + subject conditioning)
uv run python scripts/train_baseline.py --model jet --data-root data/things_eeg2 --out-dir checkpoints/jet

# Residual Gaussian noise models (BERG+N and C2B+N)
uv run python scripts/train_baseline.py --model residual_noise --parent-model berg --parent-ckpt checkpoints/berg --data-root data/things_eeg2 --out-dir checkpoints/berg_noise
uv run python scripts/train_baseline.py --model residual_noise --parent-model c2b --parent-ckpt checkpoints/c2b_stage2/best.ckpt --data-root data/things_eeg2 --out-dir checkpoints/c2b_noise
```

### 4. Synthetic Generation &amp; Evaluation

```bash
# Generate synthetic val, test, and train_half1 EEG with DeCaF XL
uv run python scripts/generate.py \
  --model-type decaf \
  --checkpoint checkpoints/decaf_xl/steps/step150000.ckpt \
  --data-root data/things_eeg2 \
  --splits val test train_half1 \
  --guidance-scale 3.5 \
  --n-steps 25 \
  --out-dir outputs/synthetic/decaf_xl

# Train per-subject LaBraM evaluation decoders (skip trtr if using hosted weights)
for s in $(seq 1 10); do
  uv run python scripts/train_decoder.py --mode trtr --subject $s --target clip --data-root data/things_eeg2 --out-dir checkpoints/decoders/trtr/sub-$(printf '%02d' $s)
  uv run python scripts/train_decoder.py --mode trtr_half2 --subject $s --target clip --data-root data/things_eeg2 --out-dir checkpoints/decoders/trtr_half2/sub-$(printf '%02d' $s)
  uv run python scripts/train_decoder.py --mode tstr --subject $s --target clip --data-root data/things_eeg2 --synth-dir outputs/synthetic/decaf_xl --out-dir checkpoints/decoders/tstr_decaf/sub-$(printf '%02d' $s)
done

# Evaluate Real TRTR, TRTS + Fidelity (r, TS-FID, band power), and TSTR
uv run python scripts/evaluate.py --data-root data/things_eeg2 --decoder-ckpt "checkpoints/decoders/trtr/sub-{subject:02d}/best.ckpt" --eval-arm real --band-power --out-dir outputs/eval/trtr
uv run python scripts/evaluate.py --data-root data/things_eeg2 --synth-dir outputs/synthetic/decaf_xl --decoder-ckpt "checkpoints/decoders/trtr/sub-{subject:02d}/best.ckpt" --eval-arm synthetic --band-power --out-dir outputs/eval/trts_decaf
uv run python scripts/evaluate.py --data-root data/things_eeg2 --decoder-ckpt "checkpoints/decoders/tstr_decaf/sub-{subject:02d}/best.ckpt" --eval-arm real --out-dir outputs/eval/tstr_decaf
```

### 5. Synthetic Data Augmentation

```bash
# Prepare the audited 1,264-category WordNet 3.0 disjoint ImageNet subset (requires WordNet corpus)
uv run python -m nltk.downloader wordnet omw-1.4
uv run python scripts/prepare_imagenet.py \
  --imagenet-root /path/to/imagenet21k_objects \
  --out-dir data/imagenet_disjoint

uv run python scripts/generate.py \
  --model-type decaf \
  --checkpoint checkpoints/decaf_xl/steps/step150000.ckpt \
  --data-root data/things_eeg2 \
  --imagenet-dir data/imagenet_disjoint \
  --splits imagenet \
  --draws-per-image 4 \
  --out-dir outputs/synthetic/decaf_xl_imagenet

for s in $(seq 1 10); do
  uv run python scripts/train_decoder.py --mode aug_things --subject $s --target clip --data-root data/things_eeg2 --synth-dir outputs/synthetic/decaf_xl --out-dir checkpoints/decoders/aug_things_decaf/sub-$(printf '%02d' $s)
  uv run python scripts/train_decoder.py --mode aug_imagenet --subject $s --target clip --data-root data/things_eeg2 --synth-dir outputs/synthetic/decaf_xl_imagenet --imagenet-dir data/imagenet_disjoint --out-dir checkpoints/decoders/aug_imagenet_decaf/sub-$(printf '%02d' $s)
done

uv run python scripts/evaluate.py \
  --data-root data/things_eeg2 \
  --decoder-ckpt "checkpoints/decoders/aug_things_decaf/sub-{subject:02d}/best.ckpt" \
  --baseline-decoder-ckpt "checkpoints/decoders/trtr/sub-{subject:02d}/best.ckpt" \
  --eval-arm real \
  --out-dir outputs/eval/aug_things_decaf
```

Pass `--target dinov2` to reproduce the DINOv2-target augmentation experiments.

### 6. Image Reconstruction

```bash
for s in $(seq 1 10); do
  uv run python scripts/train_decoder.py --mode recon_things --subject $s --target recon_clip --data-root data/things_eeg2 --synth-dir outputs/synthetic/decaf_xl --out-dir checkpoints/decoders/recon_things_decaf/sub-$(printf '%02d' $s)
done

uv run python scripts/reconstruct.py \
  --data-root data/things_eeg2 \
  --decoder-ckpt "checkpoints/decoders/recon_things_decaf/sub-{subject:02d}/best.ckpt" \
  --arm-name decaf_things \
  --upper-bound \
  --out-dir outputs/reconstruction
```

---

## Repository Layout

```text
decaf/
├── configs/
│   ├── data.yaml      # Frozen THINGS-EEG2 preprocessing & embedding contract
│   ├── decaf/         # DeCaF capacity variants (2.5M to 222M parameters)
│   ├── baselines/     # Baseline model configs (BERG,C2B and JET)
│   ├── decoders/      # Decoder model configs (REVE calibrator, LaBraM variants)
│   └── augmentation/  # Augmentation experiment configs
├── decaf/
│   ├── channels.py    # 63-channel 10-10 montage geometry and scalp regions
│   ├── config.py      # YAML config loader with inheritance and overrides
│   ├── io.py          # Compressed .npz trial archive I/O
│   ├── data/          # Preprocessing, splits, embeddings, samplers, ImageNet filter
│   ├── models/        # DeCaF DiT, REVE calibrator loss, LaBraM/REVE decoders, baselines
│   └── evaluation/    # Fidelity (r, TS-FID, band power), retrieval, reconstruction
├── figs/
│   └── overview.png   # Paper overview figure
├── scripts/           # CLI entrypoints for every pipeline stage
└── run_examples.sh    # End-to-end example workflow
```
