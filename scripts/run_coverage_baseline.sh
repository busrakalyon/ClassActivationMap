#!/usr/bin/env bash
set -Eeuo pipefail

prepare_only=false
reviewed_digest=""
if (( $# == 1 )) && [[ "$1" == "--prepare-only" ]]; then
  prepare_only=true
elif (( $# == 2 )) && [[ "$1" == "--reviewed-build-sha256" && "$2" =~ ^[0-9a-f]{64}$ ]]; then
  reviewed_digest="$2"
elif (( $# != 0 )); then
  printf 'Usage: bash scripts/run_coverage_baseline.sh [--prepare-only | --reviewed-build-sha256 HASH]\n' >&2
  exit 2
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."

dataset_root="${COVERAGE_ROOT:-$HOME/edgecam_data/datasets/HiFi_IFDL/data/Coverage}"
mask_root="${COVERAGE_MASK_ROOT:-$HOME/edgecam_data/derived_masks/coverage_hifi_png}"
fix_root="${COVERAGE_MASK_FIX_ROOT:-}"
if [[ -n "$reviewed_digest" && -z "$fix_root" ]]; then
  printf 'Set COVERAGE_MASK_FIX_ROOT when supplying a reviewed build hash.\n' >&2
  exit 2
fi
mcg_root="${MCG_ROOT:-$HOME/edgecam_tools/mcg/pre-trained}"
matlab_bin="${MATLAB_BIN:-$HOME/edgecam_tools/MATLAB/bin/matlab}"
python_bin="${PYTHON_BIN:-.venv/bin/python}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

tag=coverage_hifi_test
manifest="manifests/$tag.csv"
dataset_metadata=results/00_metadata/datasets
build_report="$dataset_metadata/${tag}_build.json"
log_root="results/00_metadata/${tag}_logs"
cache_root=results/06_shared_sop/mcg_reconstructed
cam="results/02_edgecam/$tag"
sop="${cam}_sop"
evaluation="${sop}_evaluation"
visualizations="${sop}_visualizations"
validation_pixel_threshold=0.05

mkdir -p "$log_root"
exec 9>"$log_root/run.lock"
flock -n 9 || { printf 'A COVERAGE run already holds the lock.\n' >&2; exit 1; }
log_dir="$(mktemp -d "$log_root/run.XXXXXXXX")"
stage=setup
source scripts/experiment_reporting.sh

stage_output() {
  local output="$1" marker="$2" pending
  shift 2
  if [[ -f "$output/$marker" ]]; then
    printf 'Reusing completed output: %s\n' "$output/$marker"
    return
  fi
  if [[ -e "$output" ]]; then
    printf 'Unrecognized output directory retained: %s\n' "$output" >&2
    return 1
  fi
  pending="$(mktemp -d "${output}.pending.XXXXXXXX")"
  "$python_bin" "$@" --output-dir "$pending"
  test -s "$pending/$marker"
  mv -T --no-clobber -- "$pending" "$output"
  test ! -e "$pending"
}

run() {
  local report_mode=""
  if [[ -f "$cam/.streaming_state/run_contract.json" ]]; then report_mode=--resume; fi
  begin_experiment_reporting "$cam" "$report_mode"
  printf 'Log: %s/run.log\n' "$log_dir"
  stage=prepare
  printf '\n[1/8] Prepare manifest and native binary masks\n'
  local -a override_args=()
  if [[ -n "$fix_root" ]]; then override_args=(--mask-override-root "$fix_root"); fi
  "$python_bin" scripts/prepare_coverage_hifi.py \
    --dataset-root "$dataset_root" --output-mask-root "$mask_root" \
    --output-manifest "$manifest" --metadata-output "$build_report" \
    --expected-count 200 "${override_args[@]}"

  stage=audit
  printf '\n[2/8] Audit 200 images and masks\n'
  "$python_bin" scripts/audit_manifest.py \
    --manifest "$manifest" --image-root "$dataset_root" --mask-root "$mask_root" \
    --verify-hashes --require-label-masks --expected-rows 200 --expected-split test \
    --expected-label-counts 100 100 --coverage-build-report "$build_report" \
    --output "$log_dir/audit.json"
  if [[ -n "$fix_root" ]]; then
    stage=review
    local actual_digest
    actual_digest="$(sha256sum "$build_report")"
    actual_digest="${actual_digest%% *}"
    printf 'Corrected build SHA256: %s\n' "$actual_digest"
    if [[ -z "$reviewed_digest" ]]; then
      printf 'Audit passed. Review %s/%s_build_corrected_previews before launch.\n' "$dataset_metadata" "$tag"
      printf 'To start MCG after review: bash scripts/run_coverage_baseline.sh --reviewed-build-sha256 %s\n' "$actual_digest"
      return 0
    fi
    if [[ "$reviewed_digest" != "$actual_digest" ]]; then
      printf 'Reviewed SHA256 differs from the audited build report.\n' >&2
      return 1
    fi
  fi
  if [[ "$prepare_only" == true ]]; then return 0; fi

  local -a mcg_args=(--manifest "$manifest" --image-root "$dataset_root" --split test
    --output-dir "$cache_root/$tag" --metadata-dir "$cache_root/metadata/$tag"
    --mcg-root "$mcg_root" --matlab-bin "$matlab_bin" --mode accurate --top-k 50)
  stage=mcg
  printf '\n[3/8] Generate or reuse MCG proposals\n'
  "$python_bin" scripts/generate_mcg_proposals.py "${mcg_args[@]}" --chunk-size 10

  stage=mcg_verify
  printf '\n[4/8] Verify MCG cache\n'
  "$python_bin" scripts/generate_mcg_proposals.py "${mcg_args[@]}" --verify-only | tee "$log_dir/mcg_verify.json"

  stage=streaming
  printf '\n[5/8] Stream EdgeCAM across 100 epochs\n'
  local -a cam_resume=()
  if [[ -f "$cam/.streaming_state/run_contract.json" ]]; then cam_resume+=(--resume); fi
  "$python_bin" scripts/stream_edgecam_fusion.py \
    --config configs/experiment1_edgecam.toml --manifest "$manifest" --image-root "$dataset_root" \
    --checkpoint-dir results/01_shared_training/checkpoints --output-dir "$cam" \
    --metadata-output "results/00_metadata/edgecam_${tag}.json" \
    --split test --device cuda --batch-size 1 --threshold "$validation_pixel_threshold" \
    "${cam_resume[@]}"

  stage=sop
  printf '\n[6/8] Apply Eq. 7–8 to the continuous fused CAM\n'
  local -a sop_resume=()
  if [[ -d "$sop" ]]; then sop_resume+=(--resume); fi
  "$python_bin" scripts/apply_sop.py \
    --manifest "$manifest" --fused-cam-dir "$cam" \
    --proposal-dir "$cache_root/$tag" --proposal-metadata-dir "$cache_root/metadata/$tag" \
    --proposal-format mcg_hwk --output-dir "$sop" --split test \
    --expected-count 50 --kernel-size 3 --iterations 1 "${sop_resume[@]}"

  stage=evaluation
  printf '\n[7/8] Evaluate both image labels and tampered pixels\n'
  stage_output "$evaluation" metrics.json scripts/evaluate.py \
    --manifest "$manifest" --mask-root "$mask_root" --prediction-dir "$sop" \
    --image-predictions "$cam/image_predictions.csv" --split test \
    --prediction-suffix __post_sop.npy --pixel-scope fake --report-provenance

  stage=visualizations
  printf '\n[8/8] Save SOP visualizations\n'
  stage_output "$visualizations" visualization_manifest.json scripts/visualize_sop_results.py \
    --manifest "$manifest" --image-root "$dataset_root" --mask-root "$mask_root" \
    --fused-cam-dir "$cam" --prediction-dir "$sop" --split test --sample-count 20

  stage=reporting
  update_experiment_summary

  printf '\nCOVERAGE baseline complete. Metrics JSON: %s/%s/metrics.json\n' "$PWD" "$evaluation"
}

run 2>&1 | tee "$log_dir/run.log"
