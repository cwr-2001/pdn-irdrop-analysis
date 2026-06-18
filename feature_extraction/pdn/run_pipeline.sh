#!/usr/bin/env bash
# PDN feature extraction, masking, and training-set packaging by process node.
#
# Subcommands:
#   extract <m1|m6|m8|tm2> [--node N28|N14]   # single-layer rasterization
#   mask    <m6|m8|tm2>                       # STRIPE x M1 mask (requires M1)
#   pack    <recipe>                          # extract + mask + package
#
# Pack recipes (process node + PDN combo):
#   n28_m1_m8   N28 ★  M1 + M8_m1mask + power   (recommended)
#   n14_m1_tm2  N14 ★  M1 + TM2_m1mask + power  (recommended)
#   n28_m1_m6   N28     M1 + M6_m1mask + power
#   n14_m6_tm2  N14     M6_m1mask + TM2_m1mask + power
#
# Legacy aliases: m1_m8 -> n28_m1_m8, m1_m6 -> n28_m1_m6, m1_tm2 -> n14_m1_tm2
#
# Environment:
#   DEF_SRC       fallback DEF dir when node-specific path is unset
#   DEF_SRC_N28   N28 route DEF directory
#   DEF_SRC_N14   N14 route DEF directory
#   DATA_ROOT, SAVE_ROOT, JOBS
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DATA_ROOT="${DATA_ROOT:-$ROOT/data}"
SAVE_ROOT="${SAVE_ROOT:-$ROOT/data}"
JOBS="${JOBS:-8}"
PDN="$ROOT/feature_extraction/pdn/pdn_features.py"
PACK="$ROOT/ir_drop_prediction/preprocess_scripts/generate_training_set.py"

DEF_N28="${DEF_SRC_N28:-${DEF_SRC:-$DATA_ROOT/DEF_extracted/N28/DEF}}"
DEF_N14="${DEF_SRC_N14:-${DEF_SRC:-$DATA_ROOT/DEF_extracted/N14/DEF}}"

usage() {
  cat <<'EOF'
usage:
  run_pipeline.sh extract <m1|m6|m8|tm2> [--node N28|N14]
  run_pipeline.sh mask    <m6|m8|tm2>
  run_pipeline.sh pack    <recipe>

pack recipes:
  n28_m1_m8   N28 ★  M1 + M8_m1mask + power  (recommended)
  n14_m1_tm2  N14 ★  M1 + TM2_m1mask + power (recommended)
  n28_m1_m6   N28     M1 + M6_m1mask + power
  n14_m6_tm2  N14     M6_m1mask + TM2_m1mask + power

legacy pack aliases: m1_m8, m1_m6, m1_tm2
EOF
}

stripe_root() {
  case "$1" in
    m6)  echo "$DATA_ROOT/m6_features_decompressed" ;;
    m8)  echo "$DATA_ROOT/m8_features_decompressed" ;;
    tm2) echo "$DATA_ROOT/tm2_features_decompressed" ;;
    *)   echo "unknown stripe layer: $1" >&2; exit 1 ;;
  esac
}

stripe_names() {
  case "$1" in
    m6)  echo "M6_stripe M6_stripe_m1mask" ;;
    m8)  echo "M8_stripe M8_stripe_m1mask" ;;
    tm2) echo "TM2_stripe TM2_stripe_m1mask" ;;
  esac
}

def_for_node() {
  case "$1" in
    N28|n28) echo "$DEF_N28" ;;
    N14|n14) echo "$DEF_N14" ;;
    *) echo "unknown node: $1 (use N28 or N14)" >&2; exit 1 ;;
  esac
}

do_extract_m1() {
  local def_src="$1"
  echo "=== extract M1 FOLLOWPIN (DEF: $def_src) ==="
  python "$PDN" extract --feature m1 \
    --src "$def_src" \
    --dst "$DATA_ROOT/m1_features_decompressed" \
    --jobs "$JOBS"
}

do_extract_stripe() {
  local layer="$1"
  local def_src="$2"
  local root
  root="$(stripe_root "$layer")"
  echo "=== extract ${layer^^} STRIPE (DEF: $def_src) ==="
  python "$PDN" extract --feature "$layer" \
    --src "$def_src" \
    --dst "$root" \
    --jobs "$JOBS"
}

do_mask_stripe() {
  local layer="$1"
  local root stripe_name mask_name
  root="$(stripe_root "$layer")"
  read -r stripe_name mask_name <<< "$(stripe_names "$layer")"
  echo "=== mask ${layer^^} x M1 ==="
  python "$PDN" mask --feature "$layer" \
    --stripe-dir "$root/$stripe_name" \
    --m1-dir "$DATA_ROOT/m1_features_decompressed/M1_followpin" \
    --out-dir "$root/$mask_name" \
    --threshold 0.0 \
    --jobs "$JOBS"
}

do_pack() {
  local task="$1"
  echo "=== package task=$task ==="
  python "$PACK" \
    --task "$task" \
    --data_path "$DATA_ROOT" \
    --save_path "$SAVE_ROOT"
  echo "done: $SAVE_ROOT/$task/{feature,label}/"
}

pack_recipe() {
  local recipe="$1"
  case "$recipe" in
    n28_m1_m8|m1_m8)
      do_extract_m1 "$DEF_N28"
      do_extract_stripe m8 "$DEF_N28"
      do_mask_stripe m8
      do_pack IR_Drop_m1_m8
      ;;
    n28_m1_m6|m1_m6)
      do_extract_m1 "$DEF_N28"
      do_extract_stripe m6 "$DEF_N28"
      do_mask_stripe m6
      do_pack IR_Drop_m1_m6
      ;;
    n14_m1_tm2|m1_tm2)
      do_extract_m1 "$DEF_N14"
      do_extract_stripe tm2 "$DEF_N14"
      do_mask_stripe tm2
      do_pack IR_Drop_m1_tm2
      ;;
    n14_m6_tm2)
      do_extract_m1 "$DEF_N14"
      do_extract_stripe m6 "$DEF_N14"
      do_extract_stripe tm2 "$DEF_N14"
      do_mask_stripe m6
      do_mask_stripe tm2
      do_pack IR_Drop_m6_tm2
      ;;
    *)
      echo "unknown pack recipe: $recipe" >&2
      usage >&2
      exit 1
      ;;
  esac
}

CMD="${1:-}"
if [[ $# -ge 2 ]]; then
  ARG="$2"
  shift 2
else
  ARG=""
  [[ $# -ge 1 ]] && shift
fi

case "$CMD" in
  extract)
    FEATURE="${ARG:-}"
    NODE="N28"
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --node) NODE="${2:-}"; shift 2 ;;
        *) echo "unknown option: $1" >&2; exit 1 ;;
      esac
    done
    DEF="$(def_for_node "$NODE")"
    case "$FEATURE" in
      m1) do_extract_m1 "$DEF" ;;
      m6|m8|tm2) do_extract_stripe "$FEATURE" "$DEF" ;;
      *)
        echo "extract requires feature: m1, m6, m8, or tm2" >&2
        exit 1
        ;;
    esac
    ;;
  mask)
    LAYER="${ARG:-}"
    case "$LAYER" in
      m6|m8|tm2) do_mask_stripe "$LAYER" ;;
      *)
        echo "mask requires layer: m6, m8, or tm2" >&2
        exit 1
        ;;
    esac
    ;;
  pack)
    RECIPE="${ARG:-}"
    if [[ -z "$RECIPE" ]]; then
      usage >&2
      exit 1
    fi
    pack_recipe "$RECIPE"
    ;;
  "")
    usage >&2
    exit 1
    ;;
  *)
    # backward compat: bare recipe name
    pack_recipe "$CMD"
    ;;
esac
