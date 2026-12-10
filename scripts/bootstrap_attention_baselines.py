"""Fill missing baseline stages and leave completed experiment files untouched."""
from __future__ import annotations

import argparse
import hashlib
import subprocess
from pathlib import Path

from attention_inputs import BENCHMARKS, REPO, SOP_EQ, SOP_SETTINGS, benchmark_rows, cache_paths, paths_for
from attention_metrics import check_evaluation
from attention_selection import save_checked_json
from finer_cam_inputs import read_predictions, verify_cache
from hybrid_inputs import map_inputs, read_json, require_fields
from run_attention_benchmark import BASE_CONFIG, FINER_CONFIG, stage_directory
from benchmark_cam_cache import method_source_hash
from run_casia_benchmark import run_python, stage_output, verify_pixel_parity
from run_hybrid_fusion import run_average
from stream_finer_cam_fusion import apply_profile, checkpoint_hashes, run_stream

from edge_finer_research.cams.contrastive_edgecam import ContrastiveEdgeCAM
from edge_finer_research.cams.streaming_fusion import discover_epoch_checkpoints
from edge_finer_research.config import load_toml
from edge_finer_research.data.dataset import build_transforms
from edge_finer_research.data.manifest import sha256_file
from edge_finer_research.reporting.experiment_summary import git_information
from edge_finer_research.reporting.provenance import fingerprint, report_lock

METHODS = {
    "paper_edgecam": "02_edgecam", "paper_finer_cam_gradcam_single_reference": "03_finer_cam",
    "map_average": "04_fusion/map_average", "contrastive_edgecam": "04_fusion/contrastive_edgecam",
}


def casia_reuse(output, dataset, resume):
    if dataset != "casia_v1plus_benchmark":
        return None
    source = output.with_name("casia_v1_benchmark")
    if resume:
        previous = read_json(output / ".streaming_state/run_contract.json").get("benchmark", {}).get("cache_source")
        if previous and Path(previous) != source:
            raise ValueError("CASIAv1plus may only reuse the local model's CASIAv1 stage")
        return source if previous else None
    if (source / "completed.json").is_file() and (source / ".streaming_state/benchmark_cache.json").is_file():
        return source
    return None


def run_baselines(args):
    manifest, image_root, mask_root, split, pixel_scope, tag, _audit = paths_for(args)
    isolated = getattr(args, "isolated", False)
    rows, _, identities = benchmark_rows(args, manifest, image_root, mask_root, split, pixel_scope, _audit)
    coverage_edge = args.results_root / "02_edgecam" / args.dataset
    if not isolated and args.dataset == "coverage_hifi_test" and not (stage_directory(coverage_edge, "evaluation") / "metrics.json").is_file():
        if args.results_root != REPO / "results" or not args.coverage_review_sha256:
            raise FileNotFoundError("Supply the reviewed COVERAGE build SHA256 per RUNBOOK §13")
        subprocess.run(["bash", "scripts/run_coverage_baseline.sh", "--reviewed-build-sha256",
                        args.coverage_review_sha256], cwd=REPO, check=True)
    proposals, proposal_metadata = cache_paths(args, tag)
    if args.prepare_mcg:
        run_python("generate_mcg_proposals.py", "--manifest", manifest, "--split", split, "--image-root", image_root,
                   "--output-dir", proposals, "--metadata-dir", proposal_metadata, "--mcg-root", args.mcg_root,
                   "--matlab-bin", args.matlab_bin)
    mcg = verify_cache(rows, image_root, proposals, proposal_metadata, args.mcg_root)
    shared, finer = load_toml(BASE_CONFIG), load_toml(FINER_CONFIG)
    total = shared["training"]["epochs"]
    checkpoints = discover_epoch_checkpoints(args.checkpoint_dir, expected_epochs=total)
    checkpoint_sha = getattr(args, "checkpoint_sha", None) or checkpoint_hashes(checkpoints)
    val_metadata = args.results_root / "02_edgecam/casia_v2_val/run_metadata.json"
    if val_metadata.is_file():
        require_fields(read_json(val_metadata), {"checkpoint_sha256": checkpoint_sha}, "CASIAv2 validation checkpoint set")
    elif args.dataset != "casia_v2_val":
        anchor = getattr(args, "checkpoint_anchor", None)
        if not isolated or anchor is None:
            raise FileNotFoundError("Complete CASIAv2 validation EdgeCAM first to anchor the shared checkpoint hashes")
        require_fields(read_json(anchor), {"checkpoint_sha256": checkpoint_sha,
                                         "checkpoint_dir": str(args.checkpoint_dir)}, str(anchor))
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
    if isolated:
        save_checked_json(args.results_root / "00_metadata/baseline_bootstrap" / f"{args.dataset}.json", {
            **{key: value for key, value in shared_contract.items() if key != "code_commit"},
            "source_config_sha256": {name: sha256_file(REPO / "configs" / name) for name in (
                "experiment2_finer_cam.toml", "experiment3_fusion.toml",
            )},
            "image_gt_sha256": fingerprint(identities), "mask_root": str(mask_root),
            "pixel_scope": pixel_scope, "checkpoint_paths": [str(path) for path in checkpoints],
            "cam_source_sha256": method_source_hash(),
        })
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
            is_casia = args.dataset in {"casia_v1_benchmark", "casia_v1plus_benchmark"}
            reuse = casia_reuse(output, args.dataset, resume) if is_casia and method != "map_average" else None
            if method == "paper_edgecam":
                previous = read_json(output / ".streaming_state/run_contract.json") if resume else {}
                threshold = str(previous.get("final_threshold", 0.5 if split == "val" else 0.05))
                cmd = ["--num-workers", previous.get("num_workers", 0)]
                if previous.get("metadata_output"):
                    cmd += ["--metadata-output", previous["metadata_output"]]
                if is_casia:
                    cmd += ["--benchmark-audit", _audit]
                    if reuse:
                        cmd += ["--reuse-from", reuse]
                run_python("stream_edgecam_fusion.py", *common, "--image-root", image_root, "--config", BASE_CONFIG,
                           "--output-dir", output, "--checkpoint-dir", args.checkpoint_dir, "--threshold", threshold,
                           *cmd, *(["--deterministic"] if isolated else []), *(["--resume"] if resume else []))
            else:
                edge_data = read_json(baseline / "run_metadata.json")
                contract = {**shared_contract, "cam_provider": method, "final_threshold": edge_data["final_threshold"]}
                predictions = read_predictions(baseline / "image_predictions.csv", rows)
                counts = {row.sample_id: read_json(baseline / f"{row.sample_id}.json")["valid_epochs"] for row in rows}
                parameters = {key: finer["finer_cam"][key] for key in ("gamma", "target_class", "reference_class", "target_layer")}
                options = argparse.Namespace(output_dir=output, image_root=image_root, resume=resume,
                                             edgecam_dir=baseline, finer_cam_dir=root["paper_finer_cam_gradcam_single_reference"],
                                             benchmark_audit=_audit if is_casia else None, reuse_from=reuse)
                hybrid_config = REPO / "configs/experiment3_fusion.toml"
                if method == "map_average":
                    if is_casia:
                        contract["benchmark"] = {"audit_path": str(_audit), "audit_sha256": sha256_file(_audit)}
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
                       *(["--recover-interrupted"] if isolated else []),
                       *(["--resume"] if sop.exists() else []))
        if isolated:
            require_fields(read_json(sop / "completed.json"), {
                **SOP_SETTINGS, "status": "completed", "samples": len(rows), "split": split,
                "scoring": SOP_EQ, "proposal_metadata_dir": str(proposal_metadata.resolve()),
            }, str(sop))
        if not directory.exists():
            stage_output(directory, "metrics.json", False, "evaluate.py", *common, "--mask-root", mask_root,
                         "--prediction-dir", sop, "--image-predictions", output / "image_predictions.csv",
                         "--pixel-scope", pixel_scope, "--prediction-suffix", "__post_sop.npy",
                         "--strict-benchmark", "--report-provenance", log=output / "benchmark_bootstrap.log")
        _measured, settings, gt, binding, pixels = check_evaluation(directory, output, sop, manifest, rows, split)
        if isolated:
            expected = {sid: item["gt_sha256"] for sid, item in identities.items() if item["gt_sha256"] is not None}
            if (binding != "hash_bound" or settings.get("pixel_scope") != pixel_scope
                    or pixels.keys() != expected.keys() or gt != fingerprint(expected)):
                raise ValueError(f"Evaluation isn't bound to the audited GT: {directory}")
            if args.dataset == "casia_v1plus_benchmark":
                source_eval = stage_directory(output.with_name("casia_v1_benchmark"), "evaluation")
                if (source_eval / "evaluation_provenance.json").is_file():
                    parity = verify_pixel_parity(source_eval, directory)
                    save_checked_json(directory / "casia_pixel_parity.json", parity)
                    if not parity["passed"]:
                        raise ValueError("Audited CASIAv1 and CASIAv1plus pixel evaluations disagree")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(BENCHMARKS), required=True)
    parser.add_argument("--results-root", type=Path, default=REPO / "results")
    parser.add_argument("--shared-results-root", type=Path)
    parser.add_argument("--isolated", action="store_true",
                        help="Use the generic bootstrap, never dispatch a legacy fixed-output runner")
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--checkpoint-anchor", type=Path, help="Optional hash-bound seed training certificate for isolated runs")
    parser.add_argument("--mcg-root", type=Path, default=Path.home() / "edgecam_tools/mcg/pre-trained")
    parser.add_argument("--matlab-bin", type=Path, default=Path.home() / "edgecam_tools/MATLAB/bin/matlab")
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--coverage-review-sha256")
    parser.add_argument("--prepare-mcg", action="store_true")
    args = parser.parse_args()
    args.results_root = args.results_root.resolve()
    if args.shared_results_root:
        args.shared_results_root = args.shared_results_root.resolve()
    if args.isolated and (args.shared_results_root is None or args.results_root == args.shared_results_root
                          or args.results_root == REPO / "results" or args.checkpoint_dir is None):
        parser.error("--isolated requires distinct output and shared results roots and an explicit checkpoint directory")
    args.checkpoint_dir = (args.checkpoint_dir or args.results_root / "01_shared_training/checkpoints").resolve()
    args.mcg_root = args.mcg_root.resolve()
    if not args.isolated and args.dataset in {"casia_v1_benchmark", "casia_v1plus_benchmark"}:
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
