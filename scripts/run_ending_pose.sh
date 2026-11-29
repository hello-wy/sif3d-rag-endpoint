#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT="${1:?Usage: bash scripts/run_ending_pose.sh FRESH_OUTPUT_DIR [extra evaluator arguments]}"
shift
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
exec "${PYTHON:-python}" -u "$ROOT/scripts/evaluate_ending_pose.py" \
  --data "${DATA_ROOT:-/data/wuyang/output/sif3d_endpoint_pose_20261028/wide_gaze_fixed_data}" \
  --baseline-checkpoint "${BASELINE_CHECKPOINT:-/data/wuyang/output/motion_ckpts_1/61.pth}" \
  --output "$OUTPUT" "$@"
