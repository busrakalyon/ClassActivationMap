"""Benchmark the existing balanced checkpoint series; never train a model."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from attention_inputs import BENCHMARKS, REPO, benchmark_rows, cache_paths, paths_for
from attention_selection import save_checked_json
from balanced_benchmark_report import METHOD_DIRS, VAL, image_deltas, operating_point, pixel_delta, publish, saved_result
from finer_cam_inputs import verify_cache
from hybrid_inputs import read_json, require_fields
from run_attention_benchmark import CONFIG, PRIMARY, code_id
from run_casia_benchmark import run_python

from edge_finer_research.cams.streaming_fusion import discover_epoch_checkpoints
from edge_finer_research.data.manifest import sha256_file
from edge_finer_research.reporting.provenance import atomic_json, fingerprint, report_lock

RESULTS = REPO / "results"
BALANCED = RESULTS / "01_balanced_training/checkpoints"
LEGACY = RESULTS / "01_shared_training/checkpoints"
OUTPUT = RESULTS / "02_balanced_benchmark"
COLUMBIA = Path.home() / "edgecam_data/columbia_hifi_eval.C3Jt2A/audit.json"
ERRORS = (OSError, RuntimeError, ValueError, KeyError, TypeError, subprocess.CalledProcessError)


def checkpoint_series(root, *, epochs=100):
    if not root.is_dir():
        raise FileNotFoundError(f"Missing checkpoint directory: {root}")
    if root.absolute() != root.resolve() or root.is_symlink():
        raise ValueError(f"Checkpoint directory resolves through a symlink: {root}")
    paths = discover_epoch_checkpoints(root, expected_epochs=epochs)
    for path in root.iterdir():
        if path.name.startswith("epoch_") and path.name.endswith(".pt") and path.is_symlink():
            raise ValueError(f"Linked checkpoint rejected: {path}")
    if any(path.parent != root or path.stat().st_size == 0 or path.stat().st_nlink != 1 for path in paths):
        raise ValueError(f"Checkpoint missing bytes, linked or outside {root}")
    return paths


def ensure_output(args):
    root, shared = args.results_root, args.shared_results_root
    if root != root.resolve() or shared != shared.resolve() or root == shared or shared.is_relative_to(root):
        raise ValueError("The benchmark output must be a separate, nonlinked results tree")
    if root.is_relative_to(shared) and root.relative_to(shared).parts[0] in {
        "00_metadata", "01_shared_training", "01_balanced_training", "02_edgecam",
        "03_finer_cam", "04_fusion", "05_comparison", "06_shared_sop", "07_attention",
    }:
        raise ValueError("The balanced output overlaps shared inputs or legacy outputs")
    if (args.checkpoint_dir.is_relative_to(root) or root.is_relative_to(args.checkpoint_dir)
            or args.checkpoint_dir.is_relative_to(LEGACY.parent)
            or args.checkpoint_dir.is_relative_to(shared / "01_shared_training")
            or args.checkpoint_dir.name != "checkpoints" or args.checkpoint_dir.parent.name != "01_balanced_training"):
        raise ValueError("Use a distinct 01_balanced_training/checkpoints series")
    for stage in ["00_metadata", *METHOD_DIRS.values()]:
        destination = root / stage
        if destination.resolve() != destination:
            raise ValueError(f"Linked output path: {destination}")


def output_for(root, method, dataset):
    return root / METHOD_DIRS[method] / dataset


def attest_balanced_run(cam, args, method, rows, split, checkpoint_hashes, manifest):
    # Attention runner additionally attests its evaluation and SOP files.
    marker = "benchmark_completed.json" if method in PRIMARY else "completed.json"
    receipt = read_json(cam / marker)
    require_fields(receipt, {"status": "completed", "samples": len(rows)}, str(cam / marker))
    metadata = read_json(cam / "run_metadata.json")
    require_fields(metadata, {"checkpoint_sha256": checkpoint_hashes, "checkpoint_epochs": list(range(1, 101)),
                              "cam_provider": method, "split": split, "classification_gate": 0.5,
                              "manifest_sha256": sha256_file(manifest)}, str(cam))
    if method in PRIMARY:
        for name, digest in receipt["file_sha256"].items():
            file = args.results_root / name
            if not file.resolve().is_relative_to(args.results_root) or sha256_file(file) != digest:
                raise ValueError(f"Attention completion file mismatch: {file}")


def finished_attention(cam, args, method, rows, split, checkpoints, manifest, cache, expected_gt, identities):
    if not (cam / "benchmark_completed.json").is_file():
        return False
    attest_balanced_run(cam, args, method, rows, split, checkpoints, manifest)
    metadata = read_json(cam / "run_metadata.json")
    require_fields(metadata, {
        "config_sha256": sha256_file(CONFIG), "implementation_sha256": code_id()["implementation_sha256"],
        "image_gt_set_sha256": fingerprint(identities),
        "proposal_cache_sha256": cache["sample_npz_and_metadata_sha256"],
    }, str(cam))
    saved_result(cam, method, rows, manifest, split, None, checkpoints=checkpoints, expected_gt=expected_gt)
    return True


def pick_audit(args, dataset):
    return args.audits.get(dataset) or (args.columbia_audit if dataset == "columbia_full" else None)


def run(args):
    ensure_output(args)
    central = args.results_root / "00_metadata"
    point_file = central / "operating_points.json"
    state_file = central / "balanced_progress.json"
    val_manifest = REPO / "manifests/casia_v2.csv"
    selected = set(args.dataset or BENCHMARKS)
    if not args.verify_only:
        selected.add(VAL)
    with report_lock(central / ".balanced_benchmark.lock"):
        state = read_json(state_file) if state_file.is_file() and not args.verify_only else {"datasets": {}}
        points = read_json(point_file) if point_file.is_file() and not args.verify_only else {}
        points.pop("balanced", None)
        def save():
            atomic_json(central / "balanced_inventory.json" if args.verify_only else state_file, state)
            if not args.verify_only:
                atomic_json(point_file, points)
                publish(args.results_root, state, points)
        try:
            paths = checkpoint_series(args.checkpoint_dir)
            checkpoints = [sha256_file(path) for path in paths]
            contract = {
                "schema_version": 1, "checkpoint_dir": str(args.checkpoint_dir), "checkpoint_count": len(paths),
                "checkpoint_set_sha256": fingerprint(checkpoints), "shared_results_root": str(args.shared_results_root),
                "legacy_checkpoint_files_required": False, "checkpoint_sha256": checkpoints,
            }
            if not args.verify_only:
                save_checked_json(central / "balanced_checkpoint_contract.json", contract)
            state["checkpoints"] = {key: value for key, value in contract.items() if key != "checkpoint_sha256"}
        except ERRORS as error:
            checkpoints = None
            state["checkpoints"] = {"status": "blocked", "reason": str(error)}
        if not args.verify_only:
            try:
                old_val = output_for(args.shared_results_root, "paper_edgecam", VAL)
                points["old"] = operating_point(old_val, val_manifest)
            except ERRORS as error:
                points["old"] = {"reason": str(error)}
        failures = False
        for dataset in (name for name in BENCHMARKS if name in selected):
            record = state["datasets"].setdefault(dataset, {})
            record.pop("methods", None)
            record["expected_classes"] = dict(zip(("authentic", "fake"), BENCHMARKS[dataset], strict=True))
            stage = "source_audit"
            record.update(status="partial", stage=stage, reason=None)
            item = argparse.Namespace(**{**vars(args), "dataset": dataset, "audit": pick_audit(args, dataset)})
            audit = item.audit
            log = central / "balanced_logs" / dataset / f"{uuid4().hex}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            record["log"] = str(log)
            try:
                manifest, image_root, mask_root, split, scope, cache_tag, audit = paths_for(item)
                rows, _, identities = benchmark_rows(item, manifest, image_root, mask_root, split, scope, audit)
                expected_gt = fingerprint({sid: data["gt_sha256"] for sid, data in identities.items()
                                           if data["gt_sha256"] is not None})
                record.update(manifest=str(manifest), manifest_sha256=sha256_file(manifest),
                              audit=str(audit) if audit else None, split=split, pixel_scope=scope,
                              samples=len(rows), pixel_samples=sum(row.label == 1 and bool(row.mask_relpath) for row in rows),
                              ground_truth_sha256=expected_gt)
                stage = "checkpoint_preflight"
                if checkpoints is None:
                    raise FileNotFoundError(state["checkpoints"]["reason"])
                stage = "mcg_preflight"
                proposals, metadata = cache_paths(item, cache_tag)
                locked = args.shared_results_root / "06_shared_sop/mcg_reconstructed/metadata/.locks" / f"{cache_tag}.lock"
                if args.prepare_mcg and not args.verify_only:
                    with report_lock(locked):
                        try:
                            cache = verify_cache(rows, image_root, proposals, metadata, args.mcg_root)
                        except FileNotFoundError:
                            run_python("generate_mcg_proposals.py", "--manifest", manifest, "--split", split,
                                       "--image-root", image_root, "--output-dir", proposals, "--metadata-dir", metadata,
                                       "--mcg-root", args.mcg_root, "--matlab-bin", args.matlab_bin, log=log)
                            cache = verify_cache(rows, image_root, proposals, metadata, args.mcg_root)
                else:
                    cache = verify_cache(rows, image_root, proposals, metadata, args.mcg_root)
                record["mcg"] = cache
                if args.verify_only:
                    record.update(status="ready", stage="input_preflight")
                    save()
                    continue
                stage = "validation_checkpoint_anchor"
                if dataset != VAL and "threshold" not in points.get("balanced", {}):
                    raise FileNotFoundError("Complete balanced CASIAv2 val EdgeCAM first (checkpoint and decision anchor)")

                common = ["--dataset", dataset, "--results-root", args.results_root, "--shared-results-root",
                          args.shared_results_root, "--checkpoint-dir", args.checkpoint_dir, "--mcg-root", args.mcg_root]
                if audit:
                    common += ["--audit", audit]
                for method in METHOD_DIRS:
                    cam = output_for(args.results_root, method, dataset)
                    for path in (cam, cam.with_name(cam.name + "_sop"), cam.with_name(cam.name + "_sop_evaluation")):
                        if path != path.resolve():
                            raise ValueError(f"Linked output path: {path}")
                stage = "baseline_bootstrap"
                stage_errors = {}
                record.update(stage=stage, status="partial")
                save()
                try:
                    run_python("bootstrap_attention_baselines.py", *common, "--isolated", log=log)
                except ERRORS as error:
                    stage_errors[stage] = str(error)
                if dataset == VAL:
                    try:
                        val_cam = output_for(args.results_root, "paper_edgecam", VAL)
                        attest_balanced_run(val_cam, args, "paper_edgecam", rows, split, checkpoints, manifest)
                        points["balanced"] = operating_point(val_cam, val_manifest, checkpoints)
                    except ERRORS as error:
                        points["balanced"] = {"reason": str(error)}
                # Each attention method is independently resumable. A missing CV
                # baseline results in its own error rather than hiding other cells.
                for method in PRIMARY:
                    try:
                        cam = output_for(args.results_root, method, dataset)
                        if not finished_attention(cam, args, method, rows, split, checkpoints, manifest, cache,
                                                  expected_gt, identities):
                            record.update(stage=method, status="partial")
                            save()
                            run_python("run_attention_benchmark.py", *common, "--method", method,
                                       "--resume", "--defer-report", log=log)
                    except ERRORS as error:
                        stage_errors[method] = str(error)
                stage = "evaluation_provenance"
                entries = {}
                for method in METHOD_DIRS:
                    entry = entries[method] = {}
                    cam = output_for(args.results_root, method, dataset)
                    old = (args.legacy_columbia_edgecam if dataset == "columbia_full" and method == "paper_edgecam"
                           and args.legacy_columbia_edgecam else output_for(args.shared_results_root, method, dataset))
                    try:
                        if old.is_dir():
                            entry["old"] = saved_result(old, method, rows, manifest, split, points.get("old", {}),
                                                        complete=False)
                    except ERRORS as error:
                        entry["old_unavailable"] = str(error)
                    try:
                        attest_balanced_run(cam, args, method, rows, split, checkpoints, manifest)
                        if method in stage_errors:
                            raise ValueError(stage_errors[method])
                        entry["balanced"] = saved_result(cam, method, rows, manifest, split, points.get("balanced", {}),
                                                         checkpoints=checkpoints, expected_gt=expected_gt)
                        entry["pixel_delta"] = pixel_delta(entry["balanced"], entry.get("old"))
                        entry["image_deltas"] = image_deltas(entry["balanced"], entry.get("old"), entry["pixel_delta"])
                    except ERRORS as error:
                        entry["balanced_unavailable"] = str(error)
                record["methods"] = entries
                count = sum("balanced" in entry for entry in entries.values())
                ok = count == len(METHOD_DIRS) and not stage_errors and "threshold" in points.get("balanced", {})
                record.update(status="completed" if ok else "partial" if count else "failed", stage=stage,
                              stage_errors=stage_errors, completed_methods=count,
                              reason=None if ok else f"{count}/{len(METHOD_DIRS)} verified methods; see {log}")
                failures |= not ok
            except ERRORS as error:
                failures = True
                record.update(status="blocked" if isinstance(error, FileNotFoundError) or stage == "source_audit"
                              else "failed", stage=stage, reason=str(error))
            save()
            print(f"{dataset}: {record['status']} ({record['stage']}) {record.get('reason') or ''}", flush=True)
        if not args.verify_only:
            try:
                run_python("build_experiment_summary.py", "--all", "--benchmark", "--results-root", args.results_root)
                state.pop("standard_summary_warning", None)
            except subprocess.CalledProcessError as error:
                state["standard_summary_warning"] = str(error)
                failures = True
        save()
        return int(failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", choices=tuple(BENCHMARKS))
    parser.add_argument("--audit", action="append", default=[], metavar="DATASET=PATH")
    parser.add_argument("--columbia-audit", type=Path, default=COLUMBIA)
    parser.add_argument("--legacy-columbia-edgecam", type=Path, help="Optional archived completed EdgeCAM CAM directory")
    parser.add_argument("--results-root", type=Path, default=OUTPUT)
    parser.add_argument("--shared-results-root", type=Path, default=RESULTS)
    parser.add_argument("--checkpoint-dir", type=Path, default=BALANCED)
    parser.add_argument("--mcg-root", type=Path, default=Path(os.environ.get("MCG_ROOT", Path.home() / "edgecam_tools/mcg/pre-trained")))
    parser.add_argument("--matlab-bin", type=Path, default=Path.home() / "edgecam_tools/MATLAB/bin/matlab")
    parser.add_argument("--coverage-review-sha256")
    parser.add_argument("--prepare-mcg", action="store_true", help="Generate only missing MCG pairs after a passing dataset audit")
    parser.add_argument("--verify-only", action="store_true", help="Read-only input audit; writes only the balanced inventory")
    parser.add_argument("--resume", action="store_true", help="Reuse verified phases (also the default)")
    args = parser.parse_args()
    if args.prepare_mcg and args.verify_only:
        parser.error("--verify-only cannot generate MCG proposals")
    for key in ("results_root", "shared_results_root", "checkpoint_dir"):
        setattr(args, key, getattr(args, key).absolute())
    args.mcg_root = args.mcg_root.resolve()
    args.audits = {}
    for value in args.audit:
        name, sep, path = value.partition("=")
        if not sep or name not in BENCHMARKS or not path or name in args.audits:
            parser.error(f"Expected one DATASET=PATH per benchmark: {value}")
        args.audits[name] = Path(path).resolve()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
