# Source from an experiment runner. Use these hooks only for real pipeline attempts.
begin_experiment_reporting() {
  reporting_output="$1"
  reporting_started="$(date -u +'%Y-%m-%dT%H:%M:%SZ')"
  reporting_options=()
  if [[ "${2:-}" == --resume ]]; then reporting_options+=(--resume-used); fi
  if [[ -f "$reporting_output/completed.json" && -f "${reporting_output}_sop/completed.json" &&
        -f "${reporting_output}_sop_evaluation/metrics.json" &&
        -f "${reporting_output}_sop_visualizations/visualization_manifest.json" ]]; then
    reporting_options+=(--prior-completed)
  fi
  trap 'report_experiment_failure "$?"' ERR
}

update_experiment_summary() {
  "$python_bin" scripts/build_experiment_summary.py --run-dir "$reporting_output" \
    --attempt-dir "$log_dir" --outcome completed --started-at "$reporting_started" \
    "${reporting_options[@]}"
}

report_experiment_failure() {
  local status="$1"
  trap - ERR
  printf 'Failed in %s. See %s/run.log\n' "$stage" "$log_dir" >&2
  if [[ "$stage" != reporting ]]; then
    "$python_bin" scripts/build_experiment_summary.py --run-dir "$reporting_output" \
      --attempt-dir "$log_dir" --outcome failed --failed-stage "$stage" \
      --started-at "$reporting_started" "${reporting_options[@]}" ||
      printf 'Experiment summary could not be updated. Run build_experiment_summary.py --all to retry.\n' >&2
  fi
  exit "$status"
}
