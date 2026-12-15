#!/usr/bin/env bash
set -euo pipefail

# Example end-to-end reproduction workflow for DeCaF.
# Adjust --raw-root and --imagenet-root to your local dataset directories.

RAW_ROOT="data/raw/THINGS-EEG2"
DATA_ROOT="data/things_eeg2"

# 1. Preprocess EEG and extract DINOv2 + CLIP image embeddings
python scripts/prepare_data.py \
  --raw-root "${RAW_ROOT}" \
  --out-root "${DATA_ROOT}"

# 2. Train the frozen REVE-DINOv2 calibrator (pooled over all 10 subjects)
python scripts/train_calibrator.py \
  --data-root "${DATA_ROOT}" \
  --out-dir checkpoints/reve_calibrator

# 3. Train DeCaF XL (150k steps, lambda_dec = 0.01, t_min = 0.2)
python scripts/train_decaf.py \
  --config configs/decaf/xl.yaml \
  --data-root "${DATA_ROOT}" \
  --calibrator-ckpt checkpoints/reve_calibrator/best.ckpt \
  --out-dir checkpoints/decaf_xl

# 4. Generate synthetic validation, test, and training-half1 EEG trials
python scripts/generate.py \
  --model-type decaf \
  --checkpoint checkpoints/decaf_xl/steps/step150000.ckpt \
  --data-root "${DATA_ROOT}" \
  --splits val test train_half1 \
  --out-dir outputs/synthetic/decaf_xl

# 5. Train per-subject LaBraM evaluation decoders (TRTR & TSTR)
for s in $(seq 1 10); do
  python scripts/train_decoder.py \
    --mode trtr \
    --subject "${s}" \
    --target clip \
    --data-root "${DATA_ROOT}" \
    --out-dir "checkpoints/decoders/trtr_clip/sub-$(printf '%02d' "${s}")"

  python scripts/train_decoder.py \
    --mode tstr \
    --subject "${s}" \
    --target clip \
    --data-root "${DATA_ROOT}" \
    --synth-dir outputs/synthetic/decaf_xl \
    --out-dir "checkpoints/decoders/tstr_decaf_xl/sub-$(printf '%02d' "${s}")"
done

# 6. Evaluate signal fidelity (r, TS-FID), TRTR, TRTS, and TSTR
python scripts/evaluate.py \
  --data-root "${DATA_ROOT}" \
  --synth-dir outputs/synthetic/decaf_xl \
  --decoder-ckpt "checkpoints/decoders/trtr_clip/sub-{subject:02d}/best.ckpt" \
  --eval-arm synthetic \
  --band-power \
  --out-dir outputs/eval/decaf_xl_trts

python scripts/evaluate.py \
  --data-root "${DATA_ROOT}" \
  --decoder-ckpt "checkpoints/decoders/tstr_decaf_xl/sub-{subject:02d}/best.ckpt" \
  --eval-arm real \
  --out-dir outputs/eval/decaf_xl_tstr
