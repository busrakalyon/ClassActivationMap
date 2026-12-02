"""Fill missing baseline stages and leave completed experiment files untouched."""
from __future__ import annotations

import argparse
import hashlib
import subprocess
from pathlib import Path

from attention_inputs import BENCHMARKS, REPO, paths_for, validate_rows
from attention_metrics import check_evaluation
from attention_selection import save_checked_json
from finer_cam_inputs import read_predictions, verify_cache
from hybrid_inputs import map_inputs, read_json, require_fields
from run_attention_benchmark import BASE_CONFIG, FINER_CONFIG, stage_directory
from run_casia_benchmark import run_python, stage_output
from run_hybrid_fusion import run_average
from stream_finer_cam_fusion import apply_profile, checkpoint_hashes, run_stream

from edge_finer_research.cams.contrastive_edgecam import ContrastiveEdgeCAM
from edge_finer_research.cams.streaming_fusion import discover_epoch_checkpoints
from edge_finer_research.config import load_toml
from edge_finer_research.data.dataset import build_transforms
from edge_finer_research.data.manifest import read_manifest, sha256_file
from edge_finer_research.reporting.experiment_summary import git_information
from edge_finer_research.reporting.provenance import report_lock

METHODS = {
    "paper_edgecam": "02_edgecam", "paper_finer_cam_gradcam_single_reference": "03_finer_cam",
    "map_average": "04_fusion/map_average", "contrastive_edgecam": "04_fusion/contrastive_edgecam",
}


def run_baselines(args):
    manifest, image_root, mask_root, split, pixel_scope, tag, _audit = paths_for(args)
    rows = [row for row in read_manifest(manifest) if row.split == split]
    authentic, fake = BENCHMARKS[args.dataset]
    if len(rows) != authentic + fake or tuple(sum(row.label == label for row in rows) for label in (0, 1)) != (authentic, fake):
        raise ValueError("Baseline bootstrap manifest population differs from benchmark")
    validate_rows(rows, image_root, mask_root, pixel_scope, set())
    coverage_edge = args.results_root / "02_edgecam" / args.dataset
    if args.dataset == "coverage_hifi_test" and not (stage_directory(coverage_edge, "evaluation") / "metrics.json").is_file():
        if args.results_root != REPO / "results" or not args.coverage_review_sha256:
            raise FileNotFoundError("Supply the reviewed COVERAGE build SHA256 per RUNBOOK §13")
        subprocess.run(["bash", "scripts/run_coverage_baseline.sh", "--reviewed-build-sha256",
                        args.coverage_review_sha256], cwd=REPO, check=True)
    cache_root = args.results_root / "06_shared_sop/mcg_reconstructed"
    proposals, proposal_metadata = cache_root / tag, cache_root / "metadata" / tag
    if args.prepare_mcg:
        run_python("generate_mcg_proposals.py", "--manifest", manifest, "--split", split, "--image-root", image_root,
                   "--output-dir", proposals, "--metadata-dir", proposal_metadata, "--mcg-root", args.mcg_root,
                   "--matlab-bin", args.matlab_bin)
    mcg = verify_cache(rows, image_root, proposals, proposal_metadata, args.mcg_root)
    shared, finer = load_toml(BASE_CONFIG), load_toml(FINER_CONFIG)
    total = shared["training"]["epochs"]
    checkpoints = discover_epoch_checkpoints(args.checkpoint_dir, expected_epochs=total)
    checkpoint_sha = checkpoint_hashes(checkpoints)
    val_metadata = args.results_root / "02_edgecam/casia_v2_val/run_metadata.json"
    if val_metadata.is_file():
        require_fields(read_json(val_metadata), {"checkpoint_sha256": checkpoint_sha}, "CASIAv2 validation checkpoint set")
    elif args.dataset != "casia_v2_val":
        raise FileNotFoundError("Complete CASIAv2 validation EdgeCAM first to anchor the shared checkpoint hashes")
    shared_contract = {
        "format_version": 1, "split": split, "dataset": args.dataset, "samples": len(rows),
        "image_root": str(image_root), "manifest_path": str(manifest), "manifest_sha256": sha256_file(manifest),
        "sample_ids_sha256": hashlib.sha256("\n".join(row.sample_id for row in rows).encode()).hexdigest(),
        "checkpoint_sha256": checkpoint_sha, "checkpoint_epochs": list(range(1, total + 1)),
        "total_checkpoints": total, "image_size": shared["experiment"]["image_size"], "positive_class": 1,
        "batch_size": 1, "dtype": "float32", "normalize": True, "final_relu": True,
        "classification_gate": 0.5, "fusion": "gated_streaming_pixelwise_max", "mcg_cache": mcg,
        "normalization_epsilon": shared["edgecam"]["epsilon"], "model": shared["model"],
        "normalization_order": "ReLU, per-image min-max, model-size bilinear, gated max, native-size bilinear",
        "epoch_selection_policy": "softmax(label-free logits)[fake] >= classification_gate",
        "shared_config_path": str(BASE_CONFIG), "shared_config_sha256": sha256_file(BASE_CONFIG),
        "code_commit": git_information(REPO)["commit"],
    }
    if _audit is not None:
        shared_contract["source_audit"] = {"path": str(_audit), "sha256": sha256_file(_audit)}
    profile = None
    root = {provider: args.results_root / path / args.dataset for provider, path in METHODS.items()}
    baseline = root["paper_edgecam"]
    common = ["--manifest", manifest, "--split", split]
    for method, output in root.items():
        directory = stage_directory(output, "evaluation")
        if (args.results_root == REPO / "results" and args.dataset in {"casia_v2_val", "coverage_hifi_test"}
                and method != "paper_edgecam" and not (directory / "metrics.json").is_file()):
            script = "run_finer_cam_experiment.sh" if method.startswith("paper_finer") else "run_hybrid_experiment.sh"
            extra = [] if method.startswith("paper_finer") else ["--method", method]
            if output.exists() or stage_directory(output, "").exists():
                extra.append("--resume")
            subprocess.run(["bash", "scripts/" + script, "--dataset", args.dataset, *extra], cwd=REPO, check=True)
        if (directory / "metrics.json").is_file():
            check_evaluation(directory, output, stage_directory(output, ""), manifest, rows, split)
        if not (output / "completed.json").is_file():
            resume = (output / ".streaming_state/run_contract.json").is_file()
            if method == "paper_edgecam":
                previous = read_json(output / ".streaming_state/run_contract.json") if resume else {}
                threshold = str(previous.get("final_threshold", 0.5 if split == "val" else 0.05))
                cmd = ["--num-workers", previous.get("num_workers", 0)]
                if previous.get("metadata_output"):
                    cmd += ["--metadata-output", previous["metadata_output"]]
                run_python("stream_edgecam_fusion.py", *common, "--image-root", image_root, "--config", BASE_CONFIG,
                           "--output-dir", output, "--checkpoint-dir", args.checkpoint_dir, "--threshold", threshold,
                           *cmd, *(["--resume"] if resume else []))
            else:
                edge_data = read_json(baseline / "run_metadata.json")
                contract = {**shared_contract, "cam_provider": method, "final_threshold": edge_data["final_threshold"]}
                predictions = read_predictions(baseline / "image_predictions.csv", rows)
                counts = {row.sample_id: read_json(baseline / f"{row.sample_id}.json")["valid_epochs"] for row in rows}
                parameters = {key: finer["finer_cam"][key] for key in ("gamma", "target_class", "reference_class", "target_layer")}
                options = argparse.Namespace(output_dir=output, image_root=image_root, resume=resume,
                                             edgecam_dir=baseline, finer_cam_dir=root["paper_finer_cam_gradcam_single_reference"])
                hybrid_config = REPO / "configs/experiment3_fusion.toml"
                if method == "map_average":
                    maps = map_inputs(baseline, options.finer_cam_dir, rows, predictions, counts, image_root,
                                      total=total, image_size=contract["image_size"])
                    contract.update(config_path=str(hybrid_config), config_sha256=sha256_file(hybrid_config),
                                    method_parameters=load_toml(hybrid_config)["map_average"],
                                    reference_runs={"edgecam": str(baseline), "finer_cam": str(options.finer_cam_dir)},
                                    fusion="equal_weight_map_average_after_baseline_epoch_max")
                    run_average(options, rows, contract, predictions, counts, maps)
                else:
                    if profile is None:
                        profile = apply_profile(finer["runtime"])
                    path = FINER_CONFIG if method.startswith("paper_finer") else hybrid_config
                    contract.update(config_path=str(path), config_sha256=sha256_file(path),
                                    method_parameters=parameters, finer_cam=finer["finer_cam"],
                                    computation_profile=profile, checkpoint_paths=[str(path) for path in checkpoints],
                                    preprocessing={"color_mode": "RGB", "transform": repr(build_transforms(shared, train=False))})
                    kwargs = {"extractor_type": ContrastiveEdgeCAM} if method == "contrastive_edgecam" else {}
                    run_stream(options, shared, finer, rows, checkpoints, contract, predictions, counts,
                               candidate_name=method, cam_options=parameters, **kwargs)
        cam_metadata = read_json(output / "run_metadata.json")
        require_fields(cam_metadata, {"checkpoint_sha256": checkpoint_sha, "manifest_sha256": sha256_file(manifest),
                                      "split": split, "status": "completed"}, str(output))
        sop = stage_directory(output, "")
        if not (sop / "completed.json").is_file():
            run_python("apply_sop.py", *common, "--fused-cam-dir", output, "--proposal-dir", proposals,
                       "--proposal-metadata-dir", proposal_metadata, "--proposal-format", "mcg_hwk", "--output-dir", sop,
                       *(["--resume"] if sop.exists() else []))
        if not directory.exists():
            stage_output(directory, "metrics.json", False, "evaluate.py", *common, "--mask-root", mask_root,
                         "--prediction-dir", sop, "--image-predictions", output / "image_predictions.csv",
                         "--pixel-scope", pixel_scope, "--prediction-suffix", "__post_sop.npy",
                         "--strict-benchmark", "--report-provenance", log=output / "benchmark_bootstrap.log")
        check_evaluation(directory, output, sop, manifest, rows, split)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(BENCHMARKS), required=True)
    parser.add_argument("--results-root", type=Path, default=REPO / "results")
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--mcg-root", type=Path, default=Path.home() / "edgecam_tools/mcg/pre-trained")
    parser.add_argument("--matlab-bin", type=Path, default=Path.home() / "edgecam_tools/MATLAB/bin/matlab")
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--coverage-review-sha256")
    parser.add_argument("--prepare-mcg", action="store_true")
    args = parser.parse_args()
    args.results_root = args.results_root.resolve()
    args.checkpoint_dir = (args.checkpoint_dir or args.results_root / "01_shared_training/checkpoints").resolve()
    args.mcg_root = args.mcg_root.resolve()
    if args.dataset in {"casia_v1_benchmark", "casia_v1plus_benchmark"}:
        if args.results_root != REPO / "results":
            parser.error("The existing CASIA benchmark runner uses the repository results directory")
        *_, audit = paths_for(args)
        if args.prepare_mcg:
            run_python("run_casia_benchmark.py", "--dataset", args.dataset, "--audit", audit,
                       "--checkpoint-dir", args.checkpoint_dir, "--mcg-root", args.mcg_root, "--matlab-bin",
                       args.matlab_bin, "--prepare-mcg")
        run_python("run_casia_benchmark.py", "--dataset", args.dataset, "--audit", audit,
                   "--checkpoint-dir", args.checkpoint_dir, "--mcg-root", args.mcg_root, "--matlab-bin", args.matlab_bin,
                   "--reuse-completed", "--resume")
    else:
        with report_lock(args.results_root / "00_metadata/baseline_bootstrap" / f"{args.dataset}.lock"):
            run_baselines(args)


if __name__ == "__main__":
    main()
