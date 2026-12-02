from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

from edge_finer_research.reporting.experiment_summary import (
    SCHEMA_VERSION, build_summary, discover_runs, git_information,
)
from edge_finer_research.reporting.provenance import atomic_json, atomic_text, report_lock
from edge_finer_research.reporting.render import render_run, render_summary
from edge_finer_research.reporting.benchmark_matrix import build_matrix, render_matrix


def main() -> int:
    parser = argparse.ArgumentParser(description="Build compact reports from saved experiment artifacts")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--results-root", type=Path)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--all", action="store_true")
    scope.add_argument("--run-dir", type=Path, help="Selected CAM directory. Also refreshes the combined report.")
    parser.add_argument("--attempt-dir", type=Path)
    parser.add_argument("--outcome", choices=("completed", "failed"))
    parser.add_argument("--failed-stage")
    parser.add_argument("--started-at")
    parser.add_argument("--resume-used", action="store_true")
    parser.add_argument("--prior-completed", action="store_true")
    parser.add_argument("--benchmark", action="store_true", help="Include the seven-edition, six-method matrix")
    args = parser.parse_args()
    if bool(args.attempt_dir) != bool(args.outcome) or (args.attempt_dir and not args.run_dir):
        parser.error("Recording an attempt requires --run-dir, --attempt-dir and --outcome")
    if args.outcome == "failed" and not args.failed_stage:
        parser.error("A failed attempt requires --failed-stage")
    repo = args.repo_root.resolve()
    results = (repo / args.results_root).resolve() if args.results_root else (repo / "results").resolve()
    target = (repo / args.run_dir).resolve() if args.run_dir is not None else None
    central = results / "00_metadata"
    if not central.resolve().is_relative_to(results):
        parser.error("Summary output must stay inside results")
    with report_lock(central / ".experiment_summary.lock"):
        specs = discover_runs(results)
        selected = next((spec for spec in specs if spec.cam.resolve() == target), None)
        if target is not None and selected is None:
            parser.error(f"Experiment directory is not discoverable: {target}")
        if args.attempt_dir:
            attempt_dir = (repo / args.attempt_dir).resolve()
            if (not attempt_dir.is_dir() or attempt_dir.parent != selected.logs.resolve()
                    or not attempt_dir.name.startswith("run.") or not attempt_dir.is_relative_to(results)):
                parser.error("Attempt directory must be the selected experiment's run.* log directory")
            git = git_information(repo)
            atomic_json(attempt_dir / "reporting_attempt.json", {
                "schema_version": SCHEMA_VERSION,
                "run_id": selected.cam.relative_to(results).as_posix(), "status": args.outcome,
                "failed_stage": args.failed_stage, "started_at": args.started_at,
                "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "resume_used": args.resume_used, "prior_completed": args.prior_completed,
                "git_commit": git["commit"], "dirty_working_tree": git["dirty_working_tree"],
                "log_path": str(attempt_dir / "run.log"),
            })
        summary = build_summary(repo, results, specs)
        for run, spec in zip(summary["runs"], specs, strict=True):
            directory = spec.cam
            # Do not create a nonempty CAM directory just to report a preflight failure.
            if not directory.is_dir() or not any(
                (directory / file).exists() for file in ("run_metadata.json", "completed.json", ".streaming_state")
            ):
                directory = spec.logs / "report"
            if not directory.resolve().is_relative_to(results):
                raise ValueError(f"Run report directory escapes results: {directory}")
            run["report_path"] = str(directory / "experiment_summary.json")
            atomic_json(directory / "experiment_summary.json", run)
            atomic_text(directory / "experiment_summary.md", render_run(run))
        benchmark = args.benchmark or (central / "full_benchmark_progress.json").is_file() or any(
            run["identity"]["experiment_id"] in {"4", "5"} for run in summary["runs"]
        )
        report_tail = ""
        if benchmark:
            matrix = build_matrix(results, summary["runs"], summary["report_repository"]["commit"])
            summary["full_benchmark"] = matrix
            atomic_json(central / "full_benchmark.json", matrix)
            atomic_text(central / "full_benchmark.md", render_matrix(matrix))
            report_tail = "\n[Altı yöntem ve yedi benchmark tablosu](full_benchmark.md)\n"
        atomic_json(central / "experiment_summary.json", summary)
        atomic_text(central / "experiment_summary.md", render_summary(summary) + report_tail)
    print(f"Deney özeti: {central / 'experiment_summary.md'}")
    if args.outcome == "failed":
        return 0
    if target is not None:
        current = next(run for run in summary["runs"] if Path(run["run_directory"]).resolve() == target)
        if current["identity"]["status"] != "completed":
            print(f"Özet güncellendi, koşu durumu {current['identity']['status']}: {current['report_path']}",
                  file=sys.stderr)
            return 1
    elif any(warning["severity"] == "error" for warning in summary["warnings"]):
        print("Özet yazıldı. Kaynak kayıtlarındaki doğrulama hataları JSON’da.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
