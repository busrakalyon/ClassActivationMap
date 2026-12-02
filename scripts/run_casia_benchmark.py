"""Run all four existing methods against one verified CASIA benchmark receipt."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from benchmark_cam_cache import method_source_hash, read_json, select_reusable
from finer_cam_inputs import checked_rows, verify_cache
from stream_edgecam_fusion import state_path

from edge_finer_research.cams.streaming_fusion import discover_epoch_checkpoints
from edge_finer_research.data.benchmarks import CASIA_TAGS, inspect_mask, inventory_counts
from edge_finer_research.data.manifest import read_manifest, sha256_file
from edge_finer_research.reporting.provenance import atomic_json, fingerprint, report_lock

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
METHODS = {
    "edgecam": "02_edgecam",
    "finer_cam": "03_finer_cam",
    "map_average": "04_fusion/map_average",
    "contrastive_edgecam": "04_fusion/contrastive_edgecam",
}
VALIDATION_PIXEL_THRESHOLD = "0.05"
V1 = "casia_v1_benchmark"
PLUS = "casia_v1plus_benchmark"


def review_inputs(args):
    audit = read_json(args.audit)
    if (audit.get("schema_version"), audit.get("dataset"), audit.get("status"), audit.get("error_count"),
            audit.get("split"), audit.get("pixel_scope")) != (1, args.dataset, "verified", 0, "test", "valid_fake"):
        raise ValueError(f"A verified matching benchmark audit is required: {args.audit}")
    manifest, image_root, mask_root = map(Path, (audit["manifest"], audit["image_root"], audit["mask_root"]))
    if sha256_file(manifest) != audit["manifest_sha256"]:
        raise ValueError("Benchmark manifest changed after audit")
    rows = checked_rows(manifest, image_root, mask_root, split="test", expected_samples=1720, allow_unmasked_fake=True)
    if audit["counts"] != inventory_counts(rows) or (audit["counts"]["authentic"], audit["counts"]["fake"]) != (800, 920):
        raise ValueError("Audit counts differ from the manifest")
    for row in rows:
        if len(row.image_sha256) != 64 or (not row.label and (row.mask_relpath or row.mask_sha256)):
            raise ValueError(f"Manifest lacks image provenance or contains authentic GT: {row.sample_id}")
        if row.mask_relpath and inspect_mask(mask_root / row.mask_relpath, (row.width, row.height)) != row.mask_sha256:
            raise ValueError(f"GT changed after audit: {row.sample_id}")
    return manifest, image_root, mask_root, rows


def mcg_protocol(args) -> dict:
    if not (args.mcg_root / "im2mcg.m").is_file() or not args.matlab_bin.is_file():
        raise FileNotFoundError("Installed official MCG (im2mcg.m) and MATLAB executable are required")
    suffixes = {".m", ".mat", ".so", ".dll", ".onnx", ".bin"}
    files = {path.relative_to(args.mcg_root).as_posix(): sha256_file(path)
             for path in args.mcg_root.rglob("*") if path.is_file()
             and (path.suffix.lower() in suffixes or path.suffix.lower().startswith(".mex"))}
    version = args.matlab_bin.resolve().parent.parent / "VersionInfo.xml"
    if not version.is_file():
        raise FileNotFoundError(f"MATLAB installation version file is required: {version}")
    return {"schema_version": 1, "mode": "accurate", "top_k": 50,
            "mcg_tree_sha256": fingerprint(files), "mcg_file_count": len(files),
            "matlab_executable_sha256": sha256_file(args.matlab_bin),
            "matlab_version_info_sha256": sha256_file(version),
            "batch_adapter_sha256": sha256_file(REPO / "matlab/generate_mcg_topk_batch.m"),
            "generator_sha256": sha256_file(REPO / "scripts/generate_mcg_proposals.py")}


def run_python(script, *arguments, log=None) -> None:
    command = [sys.executable, str(REPO / "scripts" / script), *map(str, arguments)]
    print(f"\n[CASIA benchmark] {script}", flush=True)
    if log is None:
        subprocess.run(command, cwd=REPO, check=True)
        return
    with log.open("a", encoding="utf-8") as target:
        with subprocess.Popen(command, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace") as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                target.write(line)
                target.flush()
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)


def artifact_dir(method: str, dataset: str) -> Path:
    return RESULTS / METHODS[method] / dataset


def require_original_cache(rows, mask_root: Path, checkpoint_hashes: list[str], *, verify_states: bool) -> None:
    original_dir = artifact_dir("edgecam", V1)
    metadata = read_json(original_dir / "run_metadata.json")
    original_audit = read_json(Path(metadata["benchmark"]["audit_path"]))
    if (metadata["status"] != "completed" or metadata["checkpoint_sha256"] != checkpoint_hashes
            or original_audit["dataset"] != V1 or original_audit["mask_root"] != str(mask_root)):
        raise ValueError("CASIAv1 cache is incomplete or checkpoint/mask provenance differs")
    path = Path(metadata["manifest_path"])
    if sha256_file(path) != metadata["manifest_sha256"]:
        raise ValueError("CASIAv1 source manifest changed")
    fake_identity = lambda samples: {row.sample_id: (row.image_sha256, row.mask_sha256, row.width, row.height)
                                     for row in samples if row.label == 1}
    source_rows = read_manifest(path)
    if fake_identity(source_rows) != fake_identity(rows):
        raise ValueError("CASIAv1 and CASIAv1plus fake image/mask identities differ")
    source_by_id = {row.sample_id: row for row in source_rows}
    implementation = method_source_hash()
    for method in METHODS:
        base = artifact_dir(method, V1)
        source = read_json(base / "run_metadata.json")
        if (not (base / "completed.json").is_file()
                or not (base.with_name(base.name + "_sop_evaluation") / "evaluation_provenance.json").is_file()
                or (method != "map_average" and not (base / ".streaming_state/benchmark_cache.json").is_file())):
            raise FileNotFoundError(f"Complete the CASIAv1 benchmark first: {base}")
        if source.get("checkpoint_sha256") != checkpoint_hashes or source.get("manifest_sha256") != metadata["manifest_sha256"]:
            raise ValueError(f"CASIAv1 parent method inputs differ: {base}")
        if method == "map_average":
            continue
        if source["benchmark"]["runtime"]["implementation_sha256"] != implementation:
            raise ValueError(f"CASIAv1 CAM implementation differs from the current checkout: {base}")
        if verify_states:
            state_dir = base / ".streaming_state"
            cache = read_json(state_dir / "benchmark_cache.json")
            selected = select_reusable(rows, source_by_id, cache["samples"])
            for sample_id, digest in selected.items():
                if sha256_file(state_path(state_dir, sample_id)) != digest:
                    raise ValueError(f"CASIAv1 streaming cache SHA256 mismatch: {base}/{sample_id}")


def verify_pixel_parity(v1_dir: Path, plus_dir: Path) -> dict:
    def per_image(directory):
        with (directory / "per_image.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        indexed = {item["sample_id"]: item for item in rows}
        if not rows or len(rows) != len(indexed):
            raise ValueError(f"Missing/duplicate pixel rows: {directory}")
        return indexed

    left, right = per_image(v1_dir), per_image(plus_dir)
    original, plus = (read_json(path / "metrics.json") for path in (v1_dir, plus_dir))
    provenance = [read_json(path / "evaluation_provenance.json") for path in (v1_dir, plus_dir)]
    ground_truth = [item["ground_truth_sha256"] for item in provenance]
    own_files = {"metrics": "metrics.json", "per_image": "per_image.csv"}
    hashes_resolve = all(record["artifact_sha256"].get(key) == sha256_file(path / filename)
                         for path, record in zip((v1_dir, plus_dir), provenance, strict=True)
                         for key, filename in own_files.items())
    match = (hashes_resolve and left == right and ground_truth[0] == ground_truth[1]
             and original["metric_protocol"] == plus["metric_protocol"]
             and all(original[key] == plus[key] for key in ("pixel_f1", "iou")))
    return {"passed": match, "compared_pixel_samples": len(right), "same_ground_truth": ground_truth[0] == ground_truth[1],
            "same_per_image_metrics": left == right, "source_hashes_verified": hashes_resolve,
            "pixel_f1": plus["pixel_f1"], "iou": plus["iou"],
            "casia_v1_metrics_sha256": sha256_file(v1_dir / "metrics.json"),
            "casia_v1plus_metrics_sha256": sha256_file(plus_dir / "metrics.json")}


def stage_output(destination: Path, marker: str, resume: bool, script: str, *args, log) -> None:
    if destination.exists():
        if resume and (destination / marker).is_file():
            return
        raise FileExistsError(f"Retained existing output: {destination}")
    pending = destination.with_name(f"{destination.name}.pending.{uuid4().hex}")
    run_python(script, *args, "--output-dir", pending, log=log)
    if not (pending / marker).is_file():
        raise RuntimeError(f"Stage did not produce {marker}: {pending}")
    pending.rename(destination)


def run_method(method, args, manifest, image_root, mask_root, proposals, metadata, mcg_receipt) -> None:
    output = artifact_dir(method, args.dataset)
    sop, evaluation, visuals = (output.with_name(output.name + suffix)
                                for suffix in ("_sop", "_sop_evaluation", "_sop_visualizations"))
    has_outputs = any(path.exists() for path in (output, sop, evaluation, visuals))
    if not args.resume and has_outputs:
        raise FileExistsError(f"Outputs retained for {output}; use --resume")
    edge, finer = (artifact_dir(name, args.dataset) for name in ("edgecam", "finer_cam"))
    log_root = output.parent / "logs" / output.name
    plan = log_root / "pipeline_contract.json"
    contract = {
        "schema_version": 1, "method": method, "dataset": args.dataset,
        "audit_sha256": sha256_file(args.audit), "manifest_sha256": sha256_file(manifest),
        "mcg_cache": mcg_receipt, "sop_kernel": 3, "sop_iterations": 1,
        "pixel_scope": "valid_fake", "validation_pixel_threshold": VALIDATION_PIXEL_THRESHOLD,
    }
    if plan.is_file():
        if read_json(plan) != contract:
            raise ValueError(f"Pipeline inputs changed; existing output retained: {plan}")
    elif has_outputs:
        raise FileExistsError(f"Outputs have no benchmark pipeline contract: {plan}")
    else:
        atomic_json(plan, contract)
    attempt = log_root / f"run.{uuid4().hex}"
    attempt.mkdir(parents=True)
    atomic_json(attempt / "mcg_verify.json", {"status": "verified", **mcg_receipt})
    log = attempt / "run.log"
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    common = ["--manifest", manifest, "--image-root", image_root]
    cache = ["--proposal-dir", proposals, "--proposal-metadata-dir", metadata]
    streaming = ["--checkpoint-dir", args.checkpoint_dir, "--output-dir", output, "--benchmark-audit", args.audit]
    if args.resume and (output / ".streaming_state/run_contract.json").is_file():
        streaming.append("--resume")
    if args.dataset == PLUS and method != "map_average":
        streaming += ["--reuse-from", artifact_dir(method, V1)]
    prior_completed = all(path.is_file() for path in (
        output / "completed.json", sop / "completed.json", evaluation / "metrics.json",
        visuals / "visualization_manifest.json",
    )) and (args.dataset != PLUS or (evaluation / "casia_pixel_parity.json").is_file())

    def publish(status: str, stage: str | None = None):
        flags = ["--failed-stage", stage] if stage else []
        if args.resume:
            flags.append("--resume-used")
        if prior_completed:
            flags.append("--prior-completed")
        run_python("build_experiment_summary.py", "--run-dir", output, "--attempt-dir", attempt,
                   "--outcome", status, "--started-at", started, *flags, log=log)

    stage = "streaming_or_map_fusion"
    try:
        if method == "edgecam":
            run_python("stream_edgecam_fusion.py", *common, *streaming, "--split", "test", "--config",
                       "configs/experiment1_edgecam.toml", "--threshold", VALIDATION_PIXEL_THRESHOLD, log=log)
        else:
            arguments = [*common, *cache, *streaming, "--dataset", args.dataset,
                         "--mask-root", mask_root, "--mcg-root", args.mcg_root]
            if method == "finer_cam":
                run_python("stream_finer_cam_fusion.py", *arguments, "--baseline-dir", edge, log=log)
            else:
                run_python("run_hybrid_fusion.py", *arguments, "--method", method,
                           "--edgecam-dir", edge, "--finer-cam-dir", finer, log=log)
        stage = "sop"
        run_python("apply_sop.py", "--manifest", manifest, "--split", "test", "--fused-cam-dir", output, *cache,
                   "--proposal-format", "mcg_hwk", "--expected-count", 50, "--kernel-size", 3, "--iterations", 1,
                   "--output-dir", sop, *(["--resume"] if args.resume and sop.exists() else []), log=log)
        stage = "evaluation"
        stage_output(evaluation, "evaluation_provenance.json", args.resume, "evaluate.py",
                     "--manifest", manifest, "--split", "test", "--mask-root", mask_root,
                     "--prediction-dir", sop, "--image-predictions", output / "image_predictions.csv",
                     "--prediction-suffix", "__post_sop.npy", "--pixel-scope", "valid_fake", "--report-provenance", log=log)
        if args.dataset == PLUS:
            stage = "casia_pixel_parity"
            original = artifact_dir(method, V1)
            original_eval = original.with_name(original.name + "_sop_evaluation")
            parity = verify_pixel_parity(original_eval, evaluation)
            parity_path = evaluation / "casia_pixel_parity.json"
            if parity_path.is_file() and read_json(parity_path) != parity:
                raise ValueError(f"Existing CASIA pixel parity receipt differs: {parity_path}")
            atomic_json(parity_path, parity)
            if not parity["passed"]:
                raise ValueError(f"CASIA fake pixel parity failed: {parity_path}")
        stage = "visualizations"
        stage_output(visuals, "visualization_manifest.json", args.resume, "visualize_sop_results.py",
                     *common, "--split", "test", "--mask-root", mask_root,
                     "--fused-cam-dir", output, "--prediction-dir", sop, "--sample-count", 20, log=log)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError):
        try:
            publish("failed", stage)
        except subprocess.CalledProcessError:
            print("Automatic error report failed. Retry build_experiment_summary.py --all.", file=sys.stderr)
        raise
    publish("completed")
    print(evaluation / "metrics.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify or evaluate published CASIAv1/CASIAv1plus benchmarks")
    parser.add_argument("--dataset", choices=tuple(CASIA_TAGS), required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("results/01_shared_training/checkpoints"))
    parser.add_argument("--mcg-root", type=Path, default=Path.home() / "edgecam_tools/mcg/pre-trained")
    parser.add_argument("--matlab-bin", type=Path, default=Path.home() / "edgecam_tools/MATLAB/bin/matlab")
    parser.add_argument("--reuse-completed", action="store_true",
                        help="Use verified archived evaluations from an older commit")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--prepare-mcg", action="store_true", help="Generate only missing, audited MCG entries")
    mode.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for key in ("audit", "checkpoint_dir", "mcg_root", "matlab_bin"):
        setattr(args, key, getattr(args, key).resolve())
    manifest, image_root, mask_root, rows = review_inputs(args)
    paths = discover_epoch_checkpoints(args.checkpoint_dir, expected_epochs=100)
    checkpoint_hashes = [sha256_file(path) for path in paths]
    reference = read_json(RESULTS / "02_edgecam/casia_v2_val/run_metadata.json")
    if reference.get("status") != "completed" or checkpoint_hashes != reference.get("checkpoint_sha256"):
        raise ValueError("Checkpoint set differs from completed CASIAv2 validation")
    shared = RESULTS / "06_shared_sop/mcg_reconstructed"
    proposals, metadata = shared / "casia_benchmarks", shared / "metadata/casia_benchmarks"
    contract_path = metadata / "benchmark_mcg_protocol.json"
    signature = mcg_protocol(args)
    with report_lock(shared / ".casia_benchmark.lock"):
        if contract_path.is_file():
            if read_json(contract_path) != signature:
                raise ValueError(f"MCG installation/protocol differs from the shared cache: {contract_path}")
        elif any(path.is_dir() and any(path.iterdir()) for path in (proposals, metadata)):
            raise ValueError("Shared MCG entries lack the benchmark cache protocol receipt")
        elif args.prepare_mcg:
            atomic_json(contract_path, signature)
        else:
            raise FileNotFoundError("Shared benchmark MCG cache missing; use --prepare-mcg")
        if args.dataset == PLUS:
            require_original_cache(rows, mask_root, checkpoint_hashes, verify_states=args.verify_only)
        if args.prepare_mcg:
            run_python("generate_mcg_proposals.py", "--manifest", manifest, "--image-root", image_root,
                       "--split", "test", "--output-dir", proposals, "--metadata-dir", metadata,
                       "--mcg-root", args.mcg_root, "--matlab-bin", args.matlab_bin)
        receipt = verify_cache(rows, image_root, proposals, metadata, args.mcg_root)
        print(json.dumps({"status": "verified", "dataset": args.dataset, "checkpoint_count": len(paths),
                          "checkpoint_set_sha256": fingerprint(checkpoint_hashes), "mcg": receipt}, indent=2), flush=True)
        if not args.verify_only and not args.prepare_mcg:
            archived = set()
            if args.reuse_completed:
                from edge_finer_research.reporting.experiment_summary import build_summary
                manifest_sha = sha256_file(manifest)
                checkpoint_set = fingerprint(checkpoint_hashes)
                for run in build_summary(REPO, RESULTS)["runs"]:
                    identity = run["identity"]
                    cache = run["sop"]
                    if (identity["dataset"] == args.dataset and identity["status"] == "completed"
                            and run["dataset"]["manifest_sha256"] == manifest_sha
                            and run["model"]["checkpoints"]["checkpoint_set_sha256"] == checkpoint_set
                            and cache["mcg_cache_path"] == str(proposals)
                            and cache["mcg_cache_sha256"] in (None, receipt["sample_npz_and_metadata_sha256"])):
                        archived.add(Path(run["run_directory"]))
            for method in METHODS:
                if artifact_dir(method, args.dataset) in archived:
                    print(f"Reusing verified CASIA evaluation: {artifact_dir(method, args.dataset)}")
                else:
                    run_method(method, args, manifest, image_root, mask_root, proposals, metadata, receipt)


if __name__ == "__main__":
    main()
