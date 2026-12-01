#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
  printf 'Usage: bash scripts/run_hybrid_experiment.sh --method {map_average|contrastive_edgecam} --dataset {casia_v2_val|coverage_hifi_test} [--verify-only | --resume]\n' >&2
  exit 2
}

method=""
dataset=""
mode=""
while (( $# )); do
  case "$1" in
    --method)
      (( $# >= 2 )) && [[ -z "$method" ]] || usage
      method="$2"
      shift 2
      ;;
    --dataset)
      (( $# >= 2 )) && [[ -z "$dataset" ]] || usage
      dataset="$2"
      shift 2
      ;;
    --verify-only|--prepare-only|--resume)
      [[ -z "$mode" ]] || usage
      mode="$1"
      shift
      ;;
    *) usage ;;
  esac
done
[[ "$method" == map_average || "$method" == contrastive_edgecam ]] || usage
cd "$(dirname "${BASH_SOURCE[0]}")/.."

case "$dataset" in
  casia_v2_val)
    manifest=manifests/casia_v2.csv
    split=val
    image_root="${CASIA_V2_ROOT:-$HOME/edgecam_data/datasets/CASIA2_corrected/casia}"
    mask_root="${CASIA_V2_MASK_ROOT:-$image_root/Gt}"
    ;;
  coverage_hifi_test)
    manifest=manifests/coverage_hifi_test.csv
    split=test
    image_root="${COVERAGE_ROOT:-$HOME/edgecam_data/datasets/HiFi_IFDL/data/Coverage}"
    mask_root="${COVERAGE_MASK_ROOT:-$HOME/edgecam_data/derived_masks/coverage_hifi_png}"
    ;;
  *) usage ;;
esac

python_bin="${PYTHON_BIN:-.venv/bin/python}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
cache=results/06_shared_sop/mcg_reconstructed
proposal_dir="$cache/$dataset"
proposal_metadata="$cache/metadata/$dataset"
method_root="results/04_fusion/$method"
output="$method_root/$dataset"
sop="${output}_sop"
evaluation="${sop}_evaluation"
visualizations="${sop}_visualizations"
cam_args=(
  --method "$method" --dataset "$dataset" --manifest "$manifest"
  --image-root "$image_root" --mask-root "$mask_root"
  --edgecam-dir "results/02_edgecam/$dataset" --finer-cam-dir "results/03_finer_cam/$dataset"
  --proposal-dir "$proposal_dir" --proposal-metadata-dir "$proposal_metadata"
  --mcg-root "${MCG_ROOT:-$HOME/edgecam_tools/mcg/pre-trained}" --output-dir "$output"
)
if [[ "$mode" == --verify-only || "$mode" == --prepare-only ]]; then
  exec "$python_bin" scripts/run_hybrid_fusion.py "${cam_args[@]}" --verify-only
fi

log_root="$method_root/logs/$dataset"
for path in results/04_fusion "$method_root" "$method_root/logs" "$log_root" \
            "$output" "$sop" "$evaluation" "$visualizations"; do
  if [[ -L "$path" ]]; then
    printf 'Hybrid output must not be a symlink: %s\n' "$path" >&2
    exit 1
  fi
done
mkdir -p "$log_root"
exec 9>"$log_root/run.lock"
flock -n 9 || { printf 'Hybrid run is already active: %s/%s\n' "$method" "$dataset" >&2; exit 1; }
log_dir="$(mktemp -d "$log_root/run.XXXXXXXX")"
stage=setup
source scripts/experiment_reporting.sh

stage_output() {
  local destination="$1" marker="$2" pending
  shift 2
  if [[ "$mode" == --resume && -s "$destination/$marker" ]]; then
    printf 'Reusing %s\n' "$destination/$marker"
    return 0
  fi
  if [[ -e "$destination" ]]; then
    printf 'Existing output retained: %s\n' "$destination" >&2
    return 1
  fi
  pending="$(mktemp -d "${destination}.pending.XXXXXXXX")"
  "$python_bin" "$@" --output-dir "$pending"
  test -s "$pending/$marker"
  mv -T --no-clobber -- "$pending" "$destination"
  test ! -e "$pending"
}

run() {
  begin_experiment_reporting "$output" "$mode"
  printf 'Log: %s/run.log\n' "$log_dir"
  stage=preflight_and_cam
  local -a cam_resume=() sop_resume=()
  if [[ "$mode" == --resume && -f "$output/.streaming_state/run_contract.json" ]]; then cam_resume=(--resume); fi
  "$python_bin" scripts/run_hybrid_fusion.py "${cam_args[@]}" "${cam_resume[@]}"

  stage=sop
  if [[ "$mode" == --resume && -d "$sop" ]]; then sop_resume=(--resume); fi
  "$python_bin" scripts/apply_sop.py --manifest "$manifest" --split "$split" \
    --fused-cam-dir "$output" --proposal-dir "$proposal_dir" \
    --proposal-metadata-dir "$proposal_metadata" --proposal-format mcg_hwk \
    --output-dir "$sop" --expected-count 50 --kernel-size 3 --iterations 1 "${sop_resume[@]}"

  stage=evaluation
  stage_output "$evaluation" metrics.json scripts/evaluate.py \
    --manifest "$manifest" --split "$split" --mask-root "$mask_root" \
    --prediction-dir "$sop" --image-predictions "$output/image_predictions.csv" \
    --prediction-suffix __post_sop.npy --pixel-scope fake --report-provenance

  stage=visualizations
  stage_output "$visualizations" visualization_manifest.json scripts/visualize_sop_results.py \
    --manifest "$manifest" --split "$split" --image-root "$image_root" --mask-root "$mask_root" \
    --fused-cam-dir "$output" --prediction-dir "$sop" --sample-count 20

  stage=reporting
  update_experiment_summary

  printf 'Metrics JSON: %s\n' "$evaluation/metrics.json"
  cat "$evaluation/metrics.json"
}

run 2>&1 | tee "$log_dir/run.log"
