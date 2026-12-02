"""Track seven benchmark editions and continue independent datasets after failures."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from attention_inputs import BENCHMARKS, REPO, SOURCE_BLOCKERS, paths_for
from hybrid_inputs import read_json
from run_attention_benchmark import PRIMARY
from run_casia_benchmark import run_python
from edge_finer_research.reporting.provenance import atomic_json, report_lock


def status(which: str, stage: str, reason: str | None = None):
    return {"status": which, "stage": stage, "reason": reason,
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def run(args) -> int:
    progress = args.results_root / "00_metadata/full_benchmark_progress.json"
    with report_lock(progress.with_suffix(".lock")):
        records = read_json(progress).get("datasets", {}) if progress.is_file() else {}

        def save(dataset, record, method=None):
            if method:
                records.setdefault(dataset, {}).setdefault("methods", {})[method] = record
            else:
                records.setdefault(dataset, {}).update(record)
            atomic_json(progress, {"schema_version": 1, "datasets": records})

        failures = False
        for dataset in args.dataset or BENCHMARKS:
            log = args.results_root / "00_metadata/full_benchmark_logs" / dataset / f"{uuid4().hex}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            audit = args.audits.get(dataset)
            item = argparse.Namespace(**{**vars(args), "dataset": dataset, "audit": audit})
            common = ["--dataset", dataset, "--results-root", args.results_root, "--mcg-root", args.mcg_root]
            if audit:
                common += ["--audit", audit]
            if args.checkpoint_dir:
                common += ["--checkpoint-dir", args.checkpoint_dir]
            if args.coverage_review_sha256 and dataset == "coverage_hifi_test":
                common += ["--coverage-review-sha256", args.coverage_review_sha256]
            try:
                manifest, image_root, mask_root, split, scope, tag, audit = paths_for(item)
                if not all(path.exists() for path in (manifest, image_root, mask_root)):
                    raise FileNotFoundError(f"Missing manifest or image/GT root for {dataset}")
                save(dataset, {**status("ready", "source_inventory"), "split": split, "pixel_scope": scope,
                               "manifest": str(manifest), "audit": str(audit) if audit else None})
                if args.run_missing_baselines and not args.verify_only:
                    save(dataset, status("partial", "baselines"))
                    run_python("bootstrap_attention_baselines.py", *common, "--matlab-bin", args.matlab_bin,
                               *(["--prepare-mcg"] if args.prepare_mcg else []), log=log)
            except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
                record = records.get(dataset, {})
                blocked = isinstance(error, FileNotFoundError) or dataset in SOURCE_BLOCKERS and not audit
                stage = record.get("stage") or "source_inventory"
                save(dataset, {**status("blocked" if blocked else "failed", stage, str(error)), "log_path": str(log)})
                failures = True
                print(f"{dataset}: {stage}: {error}", file=sys.stderr, flush=True)
                continue
            success = True
            for method in PRIMARY:
                try:
                    run_python("run_attention_benchmark.py", *common, "--method", method, "--verify-only", log=log)
                except subprocess.CalledProcessError as error:
                    lines = log.read_text(encoding="utf-8").splitlines()
                    reason = lines[-1] if lines else str(error)
                    save(dataset, {**status("blocked", "input_preflight", reason), "log_path": str(log)}, method)
                    success = False
                    continue
                if args.verify_only:
                    save(dataset, status("ready", "input_preflight"), method)
                    continue
                try:
                    save(dataset, status("partial", "inference_or_evaluation"), method)
                    run_python("run_attention_benchmark.py", *common, "--method", method, "--resume", "--defer-report", log=log)
                    save(dataset, status("completed", "evaluation"), method)
                except subprocess.CalledProcessError as error:
                    save(dataset, {**status("failed", "inference_or_evaluation", f"See method attempt logs ({error.returncode})"),
                                   "log_path": str(log)}, method)
                    success = False
            save(dataset, status("ready" if args.verify_only and success else "attention_completed" if success else "partial",
                                 "input_preflight" if args.verify_only else "evaluation"))
            failures |= not success
        try:
            run_python("build_experiment_summary.py", "--all", "--results-root", args.results_root)
        except subprocess.CalledProcessError:
            failures = True
        return int(failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(BENCHMARKS), action="append")
    parser.add_argument("--audit", action="append", default=[], metavar="DATASET=PATH")
    parser.add_argument("--results-root", type=Path, default=REPO / "results")
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--mcg-root", type=Path, default=Path(os.environ.get("MCG_ROOT", Path.home() / "edgecam_tools/mcg/pre-trained")))
    parser.add_argument("--matlab-bin", type=Path, default=Path.home() / "edgecam_tools/MATLAB/bin/matlab")
    parser.add_argument("--coverage-review-sha256")
    parser.add_argument("--run-missing-baselines", action="store_true")
    parser.add_argument("--prepare-mcg", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.prepare_mcg and (not args.run_missing_baselines or args.verify_only):
        parser.error("--prepare-mcg requires execution with --run-missing-baselines")
    args.results_root = args.results_root.resolve()
    args.audits = {}
    for item in args.audit:
        name, sep, path = item.partition("=")
        if not sep or name not in BENCHMARKS or not path or name in args.audits:
            parser.error(f"Expected one DATASET=PATH audit per benchmark: {item}")
        args.audits[name] = Path(path).resolve()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
