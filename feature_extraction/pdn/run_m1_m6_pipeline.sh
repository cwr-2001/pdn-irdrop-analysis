#!/usr/bin/env bash
# M1 + M6 PDN feature extraction and training-set packaging (N28)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DEF_SRC="${DEF_SRC:-$ROOT/data/DEF_extracted/DEF}"
DATA_ROOT="${DATA_ROOT:-$ROOT/data}"
SAVE_ROOT="${SAVE_ROOT:-$ROOT/data}"
JOBS="${JOBS:-8}"
PDN="$ROOT/feature_extraction/pdn/pdn_features.py"

echo "=== Step 1/4: M1 FOLLOWPIN ==="
python "$PDN" extract --feature m1 \
  --src "$DEF_SRC" \
  --dst "$DATA_ROOT/m1_features_decompressed" \
  --jobs "$JOBS"

echo "=== Step 2/4: M6 STRIPE ==="
python "$PDN" extract --feature m6 \
  --src "$DEF_SRC" \
  --dst "$DATA_ROOT/m6_features_decompressed" \
  --jobs "$JOBS"

echo "=== Step 3/4: M6 x M1 mask ==="
python "$PDN" mask --feature m6 \
  --stripe-dir "$DATA_ROOT/m6_features_decompressed/M6_stripe" \
  --m1-dir "$DATA_ROOT/m1_features_decompressed/M1_followpin" \
  --out-dir "$DATA_ROOT/m6_features_decompressed/M6_stripe_m1mask" \
  --threshold 0.0 \
  --jobs "$JOBS"

echo "=== Step 4/4: package task=IR_Drop_m1_m6 ==="
python "$ROOT/routability_ir_drop_prediction/preprocess_scripts/generate_training_set.py" \
  --task IR_Drop_m1_m6 \
  --data_path "$DATA_ROOT" \
  --save_path "$SAVE_ROOT"

echo "done: $SAVE_ROOT/IR_Drop_m1_m6/{feature,label}/"
