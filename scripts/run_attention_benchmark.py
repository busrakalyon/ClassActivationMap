"""Run SG-CECAM and GDA-CECAM against provenanced benchmark inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import replace
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from uuid import uuid4

import numpy as np
import PIL
import torch
import torchvision

from attention_inputs import BENCHMARKS, REPO, input_fingerprint, paths_for, preflight
from attention_metrics import check_evaluation, write_paired
from attention_selection import csv_output, save_checked_json, select_samples
from benchmark_cam_cache import configure_cache
from finer_cam_inputs import compare_classification, read_predictions
from hybrid_inputs import check_source_map, read_json, require_fields
from run_casia_benchmark import run_python
from run_casia_benchmark import verify_pixel_parity
from stream_finer_cam_fusion import apply_profile, checkpoint_hashes, protocol, run_stream

from edge_finer_research.cams.attention.gradient import GradientAttentionContrastiveCAM
from edge_finer_research.cams.streaming_fusion import discover_epoch_checkpoints
from edge_finer_research.config import load_toml
from edge_finer_research.data.manifest import read_manifest, sha256_file, write_manifest
from edge_finer_research.reporting.benchmark_matrix import METHOD_ORDER
from edge_finer_research.reporting.experiment_summary import build_summary, git_information
from edge_finer_research.reporting.provenance import atomic_json, fingerprint, report_lock

PRIMARY = ("sg_cecam", "gda_cecam")
ABLATIONS = ("gda_sobel", "gda_channel_only", "gda_spatial_only")
CONFIG = REPO / "configs/experiment45_attention.toml"
BASE_CONFIG = REPO / "configs/experiment1_edgecam.toml"
FINER_CONFIG = REPO / "configs/experiment2_finer_cam.toml"


def stage_directory(cam: Path, stage: str) -> Path:
    return cam.with_name(cam.name + "_sop" + (f"_{stage}" if stage else ""))


def output_path(args, method: str) -> Path:
    if args.pilot:
        return args.results_root / "00_metadata/attention_pilots" / args.dataset / args.pilot / method
    return args.results_root / "07_attention" / method / args.dataset


def code_id() -> dict:
    paths = [
        "scripts/run_attention_benchmark.py", "scripts/attention_inputs.py", "scripts/attention_selection.py",
        "scripts/attention_metrics.py", "scripts/evaluate.py", "scripts/stream_finer_cam_fusion.py",
        "scripts/stream_edgecam_fusion.py", "scripts/finer_cam_inputs.py", "scripts/hybrid_inputs.py",
        "scripts/benchmark_cam_cache.py", "src/edge_finer_research/data/dataset.py",
        "src/edge_finer_research/models/efficientnet_arcface.py", "src/edge_finer_research/cams/edgecam.py",
        "src/edge_finer_research/cams/finer_cam.py", "src/edge_finer_research/cams/streaming_fusion.py",
        "src/edge_finer_research/proposals/sop.py", "src/edge_finer_research/proposals/mcg.py",
        "src/edge_finer_research/cams/attention/gradient.py", "src/edge_finer_research/proposals/sobel_guided.py",
    ]
    git = git_information(REPO)
    return {"code_commit": git["commit"], "implementation_sha256": fingerprint(
        {name: sha256_file(REPO / name) for name in paths})}


def validate_config() -> tuple[dict, dict, dict]:
    config, shared, finer = (load_toml(path) for path in (CONFIG, BASE_CONFIG, FINER_CONFIG))
    protocol(finer, shared)
    if config != {
        "common": {"gamma": 0.6, "target_class": 1, "reference_class": 0,
                   "target_layer": "backbone.features.2", "epsilon": 1e-8, "gate": 0.5},
        "sg_cecam": {"sobel_weight": 0.25, "sobel_percentile": 99, "percentile_interpolation": "linear"},
        "gda_cecam": {"beta_channel": 0.25, "beta_spatial": 0.25},
        "gda_channel_only": {"beta_channel": 0.25, "beta_spatial": 0.0},
        "gda_spatial_only": {"beta_channel": 0.0, "beta_spatial": 0.25},
    } or shared["edgecam"]["epsilon"] != config["common"]["epsilon"]:
        raise ValueError("Experiment 4/5 preset changed")
    return config, shared, finer


def pilot_ids(args):
    if not args.pilot:
        return None
    manifest, _, _, split, _, _, _ = paths_for(args)
    rows = [row for row in read_manifest(manifest) if row.split == split]
    return {row.sample_id for label in (0, 1) for row in [row for row in rows if row.label == label][:args.pilot_per_class]}


def prepare_gda(args, inputs, finer):
    paths = discover_epoch_checkpoints(args.checkpoint_dir, expected_epochs=inputs.baseline_metadata["total_checkpoints"])
    if checkpoint_hashes(paths) != inputs.baseline_metadata["checkpoint_sha256"]:
        raise ValueError("GDA checkpoint SHA256/order differs from Contrastive EdgeCAM")
    return paths


def candidate_contract(args, inputs, method, config, manifest) -> dict:
    original = inputs.baseline_metadata
    common = config["common"]
    fields = ("image_size", "positive_class", "batch_size", "dtype", "classification_gate", "fusion", "normalize",
              "final_relu", "total_checkpoints", "checkpoint_epochs", "checkpoint_sha256", "normalization_epsilon",
              "normalization_order", "final_threshold", "epoch_selection_policy", "model", "preprocessing",
              "computation_profile")
    code = code_id()
    parameters = {**common, **config["gda_cecam" if method == "gda_sobel" else method],
                  "projection_source_sha256": code["implementation_sha256"]}
    if method == "gda_sobel":
        parameters.update(config["sg_cecam"])
    contract = {
        **{key: original[key] for key in fields}, **code, **input_fingerprint(inputs),
        "format_version": 1, "cam_provider": method, "dataset": args.dataset,
        "config_path": str(CONFIG), "config_sha256": sha256_file(CONFIG),
        "shared_config_path": str(BASE_CONFIG), "shared_config_sha256": sha256_file(BASE_CONFIG),
        "manifest_path": str(manifest), "manifest_sha256": (sha256_file(manifest) if manifest.is_file()
                                                            else fingerprint([row.sample_id for row in inputs.rows])),
        "sample_ids_sha256": hashlib.sha256("\n".join(row.sample_id for row in inputs.rows).encode()).hexdigest(),
        "split": inputs.split, "samples": len(inputs.rows), "image_root": str(inputs.image_root),
        "mcg_cache": inputs.mcg, "method_parameters": parameters,
        "pilot": args.pilot, "source_cam_dir": str(inputs.baseline),
        "array_runtime": {"numpy": np.__version__, "pillow": PIL.__version__},
    }
    if inputs.audit and args.dataset in {"casia_v1_benchmark", "casia_v1plus_benchmark"} and not args.pilot:
        contract["benchmark"] = {"audit_path": str(inputs.audit), "audit_sha256": sha256_file(inputs.audit)}
    return contract


class WeightVariation:
    def __init__(self):
        self.observed = 0
        self.varying = [0, 0]
        self.ranges = [[None, None], [None, None]]

    def __call__(self, *weights):
        self.observed += 1
        for index, values in enumerate(weights):
            minimum, maximum = float(values.amin()), float(values.amax())
            self.varying[index] += int(maximum > minimum)
            old_min, old_max = self.ranges[index]
            self.ranges[index] = [minimum if old_min is None else min(old_min, minimum),
                                  maximum if old_max is None else max(old_max, maximum)]


def finish_cam_metadata(output, contract, inputs, method: str):
    parity = compare_classification(inputs.predictions, inputs.predictions, inputs.counts, inputs.counts,
                                    candidate_name=method)
    for row in inputs.rows:
        save_checked_json(output / f"{row.sample_id}.json", {
            "sample_id": row.sample_id, "valid_epochs": inputs.counts[row.sample_id],
            "total_epochs": contract["total_checkpoints"], "reused_cam_sha256": inputs.cam_hashes[row.sample_id],
        })
    csv_output(output / "image_predictions.csv", inputs.predictions)
    save_checked_json(output / "classification_parity.json", parity)
    save_checked_json(output / "run_metadata.json", {"status": "completed", **contract, "classification_parity": parity,
                                                    "checkpoint_reload": False})
    save_checked_json(output / "completed.json", {"status": "completed", "samples": len(inputs.rows),
                                                 "total_epochs": contract["total_checkpoints"], "state_retained": False})


def run_gda(args, inputs, output, contract, method, shared, finer, checkpoints, run_sha):
    existing = (output / "completed.json").is_file()
    profile = apply_profile(finer["runtime"])
    if profile["actual_backend"] != contract["computation_profile"]["actual_backend"]:
        raise ValueError("Active GDA inference backend differs from the baseline inference profile")
    contract["computation_profile"] = profile
    contract["checkpoint_paths"] = [str(path) for path in checkpoints]
    contract["gda_runtime"] = {
        "torch": str(torch.__version__), "torchvision": torchvision.__version__, "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name() if finer["runtime"]["device"] == "cuda" else None,
    }
    extra = dict(output_dir=output, image_root=inputs.image_root,
                 benchmark_audit=inputs.audit if "benchmark" in contract else None, reuse_from=None,
                 resume=args.resume and (output / ".streaming_state/run_contract.json").is_file())
    old = read_json(output / ".streaming_state/run_contract.json") if extra["resume"] else {}
    if args.dataset == "casia_v1plus_benchmark" and not args.pilot:
        parent = args.results_root / "07_attention" / method / "casia_v1_benchmark"
        if old:
            recorded = old.get("benchmark", {}).get("cache_source")
            extra["reuse_from"] = Path(recorded) if recorded else None
        elif (parent / "benchmark_completed.json").is_file():
            extra["reuse_from"] = parent
            try:
                configure_cache(argparse.Namespace(**extra), inputs.rows, contract.copy())
            except (ValueError, KeyError, OSError) as error:
                print(f"CASIAv1plus state reuse unavailable; recompute with the fixed protocol: {error}", flush=True)
                extra["reuse_from"] = None
    options = contract["method_parameters"]
    observer = WeightVariation() if args.pilot and not existing else None
    extractor = partial(GradientAttentionContrastiveCAM, beta_channel=options["beta_channel"],
                        beta_spatial=options["beta_spatial"], observer=observer)
    run_stream(argparse.Namespace(**extra), shared, finer, inputs.rows, checkpoints, contract.copy(),
               inputs.predictions, inputs.counts, extractor_type=extractor, cam_options=options, candidate_name=method)
    if observer is not None:
        atomic_json(output / f"pilot_weight_variation.{uuid4().hex}.json", {
            "run_sha256": run_sha, "observed_projections_this_attempt": observer.observed,
            "varying_channel_count": observer.varying[0], "varying_spatial_count": observer.varying[1],
            "channel_weight_bounds": observer.ranges[0], "spatial_weight_bounds": observer.ranges[1],
            "resume": args.resume,
        })
    predictions = read_predictions(output / "image_predictions.csv", inputs.rows)
    counts = {row.sample_id: read_json(output / f"{row.sample_id}.json")["valid_epochs"] for row in inputs.rows}
    parity = compare_classification(inputs.predictions, predictions, inputs.counts, counts, candidate_name=method)
    if not parity["passed"]:
        raise ValueError("GDA classification parity failed")
    for row, prediction in zip(inputs.rows, predictions, strict=True):
        check_source_map(output, row, prediction, total=len(checkpoints),
                         valid_epochs=counts[row.sample_id], image_size=contract["image_size"])


def paired_reference(parent, inputs, manifest, *, pilot):
    evaluation = stage_directory(parent, "evaluation")
    if not (evaluation / "metrics.json").is_file() or pilot:
        return {"pixels": {}, "gt": None, "protocol": {}, "reason": "Pilot or reference metrics unavailable"}
    reference = read_json(parent / "run_metadata.json")
    require_fields(reference, {
        "manifest_sha256": sha256_file(manifest), "checkpoint_sha256": inputs.baseline_metadata["checkpoint_sha256"],
        "split": inputs.split,
    }, str(parent))
    require_fields(read_json(stage_directory(parent, "") / "completed.json"),
                   {"proposal_metadata_dir": inputs.mcg["metadata_dir"], "expected_count": 50, "kernel_size": 3,
                    "morphology_iterations": 1, "ground_truth_used_for_selection": False}, str(parent))
    _, settings, digest, _, pixels = check_evaluation(evaluation, parent, stage_directory(parent, ""), manifest,
                                                      inputs.rows, inputs.split)
    return {"pixels": pixels, "gt": digest, "protocol": settings}


def execute(args, inputs, method, config, shared, finer, checkpoints) -> Path:
    output = output_path(args, method)
    sop, evaluation = stage_directory(output, ""), stage_directory(output, "evaluation")
    protected = (inputs.image_root, inputs.mask_root, inputs.baseline, Path(inputs.mcg["proposal_dir"]),
                 Path(inputs.mcg["metadata_dir"]), args.checkpoint_dir)
    for destination in (output, sop, evaluation):
        if destination.resolve() != destination or any(destination.is_relative_to(path.resolve()) for path in protected):
            raise ValueError(f"Output overlaps protected input or a symlink: {destination}")
    status_dir = args.results_root / "00_metadata/attention_attempts" / args.dataset / method
    if args.pilot:
        status_dir = output.parent / ("." + method)
    stage = "contract"
    started = datetime.now(timezone.utc)
    status, reason = "failed", None
    with report_lock(status_dir / ".lock"):
        attempt = status_dir / f"attempt.{uuid4().hex}.json"
        try:
            if not args.resume and any(path.exists() for path in (output, sop, evaluation)):
                raise FileExistsError(f"Existing outputs retained: {output}; use --resume")
            manifest = inputs.manifest
            if args.pilot:
                manifest = status_dir / "pilot_manifest.csv"
                if manifest.exists():
                    if read_manifest(manifest) != inputs.rows:
                        raise ValueError("Pilot resume sample selection changed")
                else:
                    write_manifest(inputs.rows, manifest)
            contract = candidate_contract(args, inputs, method, config, manifest)
            run_sha = fingerprint(contract)
            save_checked_json(status_dir / "contract.json", contract)
            save_checked_json(status_dir / "scope.json", {
                "samples": [row.sample_id for row in inputs.rows] if args.pilot else len(inputs.rows),
                "checkpoint_epochs": contract["checkpoint_epochs"], "is_pilot": bool(args.pilot),
            })
            stage = "cam"
            if method == "gda_sobel":
                parent = output_path(args, "gda_cecam")
                if not (parent / "benchmark_completed.json").is_file():
                    raise FileNotFoundError("Complete the primary GDA-CECAM first")
                parent_meta = read_json(parent / "run_metadata.json")
                require_fields(parent_meta, {
                    "cam_provider": "gda_cecam", "status": "completed",
                    **{key: contract[key] for key in ("manifest_sha256", "checkpoint_sha256", "split",
                                                      "proposal_cache_sha256", "image_gt_set_sha256")},
                }, "GDA parent")
                parent_predictions = read_predictions(parent / "image_predictions.csv", inputs.rows)
                for row, prediction in zip(inputs.rows, parent_predictions, strict=True):
                    check_source_map(parent, row, prediction, total=contract["total_checkpoints"],
                                     valid_epochs=inputs.counts[row.sample_id], image_size=contract["image_size"])
                candidate = parent
                contract["gda_cam_dir"] = str(parent)
                contract["reuses_gda_cam"] = True
                finish_cam_metadata(output, contract, inputs, method)
            elif method == "sg_cecam":
                candidate = inputs.baseline
                finish_cam_metadata(output, contract, inputs, method)
            else:
                candidate = output
                run_gda(args, inputs, output, contract, method, shared, finer, checkpoints, run_sha)
            stage = "sop"
            weight = config["sg_cecam"]["sobel_weight"] if method in {"sg_cecam", "gda_sobel"} else None
            selection = select_samples(inputs, candidate, sop, weight=weight, resume=args.resume, run_sha256=run_sha)
            stage = "evaluation"
            if not evaluation.exists():
                pending = evaluation.with_name(evaluation.name + ".pending." + uuid4().hex)
                run_python("evaluate.py", "--manifest", manifest, "--split", inputs.split,
                           "--mask-root", inputs.mask_root, "--prediction-dir", sop,
                           "--image-predictions", output / "image_predictions.csv", "--prediction-suffix", "__post_sop.npy",
                           "--pixel-scope", inputs.pixel_scope, "--strict-benchmark", "--report-provenance", "--output-dir", pending)
                check_evaluation(pending, output, sop, manifest, inputs.rows, inputs.split)
                pending.rename(evaluation)
            values, settings, gt, _, pixels = check_evaluation(evaluation, output, sop, manifest, inputs.rows, inputs.split)
            stage = "paired_diagnostics"
            references = {}
            for name, path in (("Contrastive EdgeCAM", inputs.baseline),
                               ("EdgeCAM", args.results_root / "02_edgecam" / args.dataset)):
                try:
                    references[name] = paired_reference(path, inputs, manifest, pilot=args.pilot)
                except (ValueError, OSError, KeyError) as error:
                    references[name] = {"pixels": {}, "gt": None, "protocol": {}, "reason": str(error)}
            paired = write_paired(inputs, {"pixels": pixels, "gt": gt, "protocol": settings}, references,
                                  evaluation, candidate_root=evaluation)
            casia_parity = None
            if args.dataset == "casia_v1plus_benchmark" and not args.pilot:
                original = args.results_root / "07_attention" / method / "casia_v1_benchmark"
                if (original / "benchmark_completed.json").is_file():
                    casia_parity = verify_pixel_parity(stage_directory(original, "evaluation"), evaluation)
                    save_checked_json(evaluation / "casia_pixel_parity.json", casia_parity)
            file_hashes = {path.relative_to(args.results_root).as_posix(): sha256_file(path) for path in (
                output / "run_metadata.json", output / "classification_parity.json", sop / "completed.json",
                sop / "selection_index.csv", sop / "selection_diagnostics.json", evaluation / "metrics.json",
                evaluation / "per_image.csv", evaluation / "evaluation_provenance.json",
                evaluation / "paired_diagnostics.json",
            )}
            save_checked_json(output / "benchmark_completed.json", {
                "status": "completed", "run_sha256": run_sha, "samples": len(inputs.rows),
                "pixel_samples": len(pixels), "file_sha256": file_hashes,
                "selection_diagnostics": selection, "paired_diagnostics": paired,
                "casia_pixel_parity": casia_parity,
            })
            status = "completed"
            reason = None
        except (Exception, KeyboardInterrupt) as error:
            status = "partial" if output.exists() and isinstance(error, (KeyboardInterrupt, RuntimeError)) else "failed"
            reason = str(error) or type(error).__name__
            raise
        finally:
            finished = datetime.now(timezone.utc)
            atomic_json(attempt, {
                "status": status, "stage": stage, "reason": reason, "resume": args.resume,
                "started_at": started.isoformat(), "finished_at": finished.isoformat(),
                "seconds": (finished - started).total_seconds(), **code_id(),
            })
    return evaluation / "metrics.json"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(BENCHMARKS), required=True)
    parser.add_argument("--method", choices=("all", *PRIMARY, *ABLATIONS), default="all")
    parser.add_argument("--results-root", type=Path, default=REPO / "results")
    parser.add_argument("--shared-results-root", type=Path, help="Read shared audit and MCG artifacts from this results tree")
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--mcg-root", type=Path, default=Path(os.environ.get("MCG_ROOT", Path.home() / "edgecam_tools/mcg/pre-trained")))
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--coverage-review-sha256")
    parser.add_argument("--pilot", help="Pilot ID. Select a small stratified subset and retain the 100-checkpoint order.")
    parser.add_argument("--pilot-per-class", type=int, default=2)
    parser.add_argument("--defer-report", action="store_true", help="The batch runner will publish the shared report")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--verify-only", action="store_true")
    action.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.pilot and (not re.fullmatch(r"[A-Za-z0-9_-]+", args.pilot) or args.pilot_per_class < 1):
        parser.error("Provide a safe pilot ID and positive per-class count")
    args.results_root = args.results_root.resolve()
    if args.shared_results_root:
        args.shared_results_root = args.shared_results_root.resolve()
    args.checkpoint_dir = (args.checkpoint_dir or args.results_root / "01_shared_training/checkpoints").resolve()
    args.mcg_root = args.mcg_root.resolve()
    args.audit = args.audit.resolve() if args.audit else None
    return args


def main() -> int:
    args = parse_args()
    selections = PRIMARY if args.method == "all" else (args.method,)
    config, shared, finer = validate_config()
    inputs = preflight(args, pilot_ids=pilot_ids(args))
    failures = []
    for method in selections:
        try:
            if method in ABLATIONS and not all((output_path(args, name) / "benchmark_completed.json").is_file()
                                               for name in PRIMARY):
                raise FileNotFoundError("Complete both primary attention experiments before ablation")
            if method in ABLATIONS and not args.pilot:
                completed = {run["identity"]["method"] for run in build_summary(REPO, args.results_root)["runs"]
                             if run["identity"]["dataset"] == args.dataset and run["identity"]["status"] == "completed"}
                if not set(METHOD_ORDER) <= completed:
                    raise ValueError("Complete and verify all six main methods before ablation")
            checkpoints = prepare_gda(args, inputs, finer) if method not in {"sg_cecam", "gda_sobel"} else []
            if args.verify_only:
                print(json.dumps({"status": "verified", "dataset": args.dataset, "method": method,
                                  "samples": len(inputs.rows), "checkpoint_files_read": len(checkpoints),
                                  **input_fingerprint(inputs)}, indent=2), flush=True)
            else:
                print(execute(args, inputs, method, config, shared, finer, checkpoints), flush=True)
        except (OSError, KeyError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
            failures.append({"method": method, "reason": str(error)})
            print(f"{method}: {error}", file=sys.stderr, flush=True)
    if not args.verify_only and not args.pilot and not args.defer_report:
        try:
            run_python("build_experiment_summary.py", "--all", "--results-root", args.results_root)
        except subprocess.CalledProcessError:
            failures.append({"stage": "reporting", "reason": "Some source experiments could not be validated"})
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
