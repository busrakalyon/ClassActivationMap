from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from edge_finer_research.cams.contrastive_edgecam import ContrastiveEdgeCAM
from edge_finer_research.cams.map_average import equal_weight_average
from edge_finer_research.cams.streaming_fusion import (
    discover_epoch_checkpoints, write_json_atomic, write_npy_atomic,
)
from edge_finer_research.config import load_toml
from edge_finer_research.data.dataset import build_transforms
from edge_finer_research.data.manifest import ManifestRow, sha256_file
from finer_cam_inputs import checked_rows, compare_classification, read_predictions, verify_cache
from hybrid_inputs import load_native_map, map_inputs, read_json, read_references
from stream_edgecam_fusion import write_csv_atomic
from stream_finer_cam_fusion import (
    apply_profile, checkpoint_hashes, initialize_output, protocol, run_stream,
)
from benchmark_cam_cache import add_cache_args, dataset_for


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment 3 CAM stages")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment3_fusion.toml"))
    parser.add_argument("--method", choices=("map_average", "contrastive_edgecam"), required=True)
    parser.add_argument("--dataset", required=True, help="Dataset section from the selected config")
    for name in ("manifest", "image-root", "mask-root", "edgecam-dir", "finer-cam-dir",
                 "proposal-dir", "proposal-metadata-dir", "mcg-root", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("results/01_shared_training/checkpoints"))
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--verify-only", "--prepare-only", action="store_true")
    action.add_argument("--resume", action="store_true")
    add_cache_args(parser)
    return parser.parse_args()


def preserve_json(path: Path, data: dict) -> None:
    if path.is_file():
        if read_json(path) != data:
            raise ValueError(f"Existing output metadata differs: {path}")
    else:
        write_json_atomic(path, data)


def preserve_array(path: Path, data: np.ndarray) -> None:
    if path.is_file():
        previous = np.load(path, allow_pickle=False)
        if previous.dtype != data.dtype or not np.array_equal(previous, data):
            raise ValueError(f"Existing output array differs: {path}")
    else:
        write_npy_atomic(path, data)


def run_average(
    args: argparse.Namespace, rows: list[ManifestRow], contract: dict, predictions: list[dict],
    counts: dict[str, int], input_maps: dict[str, dict],
) -> None:
    output = args.output_dir
    if initialize_output(output, contract, resume=args.resume):
        print(json.dumps({"status": "already_completed", "output": str(output)}))
        return
    parity = compare_classification(predictions, predictions, counts, counts, candidate_name="map_average")
    for row in rows:
        sid = row.sample_id
        expected = input_maps[sid]
        edge, edge_hash = load_native_map(args.edgecam_dir / f"{sid}.npy", row)
        finer, finer_hash = load_native_map(args.finer_cam_dir / f"{sid}.npy", row)
        if expected["map_sha256"] != {"edgecam": edge_hash, "finer_cam": finer_hash}:
            raise ValueError(f"Parent CAM file changed after preflight: {sid}")
        fused = equal_weight_average(edge, finer)
        preserve_array(output / f"{sid}.npy", fused)
        preserve_array(output / f"{sid}__pre_sop.npy", fused >= contract["final_threshold"])
        preserve_json(output / f"{sid}.json", {
            "sample_id": sid, **expected, "valid_epochs": counts[sid],
            "total_epochs": contract["total_checkpoints"], "dtype": "float32",
            "method": "map_average", "stage": "after_epoch_max_and_native_resize",
        })
    predictions_path = output / "image_predictions.csv"
    if predictions_path.is_file():
        if read_predictions(predictions_path, rows) != predictions:
            raise ValueError(f"Existing image predictions differ: {predictions_path}")
    else:
        write_csv_atomic(predictions_path, predictions)
    preserve_json(output / "classification_parity.json", parity)
    preserve_json(output / "run_metadata.json", {
        "status": "completed", **contract, "classification_parity": parity,
        "classification_prediction_policy": "reuse the two verified identical baseline predictions",
    })
    preserve_json(output / "completed.json", {
        "status": "completed", "samples": len(rows), "total_epochs": contract["total_checkpoints"],
        "fusion": "equal_weight_map_average", "state_retained": False,
    })
    print(json.dumps({"status": "completed", "output": str(output)}))


def main() -> None:
    args = parse_args()
    config = load_toml(args.config)
    finer_path = args.config.parent / config["finer_baseline_config"]
    finer_config = load_toml(finer_path)
    shared_path = finer_path.parent / finer_config["baseline_config"]
    shared = load_toml(shared_path)
    protocol(finer_config, shared)
    if config["map_average"] != {
        "edgecam_weight": 0.5, "finer_cam_weight": 0.5,
        "stage": "after_epoch_max_and_native_resize_before_sop",
    } or config["contrastive_edgecam"] != {
        key: finer_config["finer_cam"][key]
        for key in ("gamma", "target_class", "reference_class", "target_layer")
    }:
        raise ValueError("Experiment 3 weights, gamma, classes and target layer are fixed")
    inputs = (args.edgecam_dir, args.finer_cam_dir, args.image_root, args.mask_root, args.checkpoint_dir,
              args.proposal_dir, args.proposal_metadata_dir, args.mcg_root, args.manifest)
    siblings = [parent.with_name(parent.name + suffix) for parent in inputs[:2]
                for suffix in ("_sop", "_sop_evaluation", "_sop_visualizations")]
    output = args.output_dir.resolve()
    for path in (*inputs, *siblings):
        resolved = path.resolve()
        if output.is_relative_to(resolved) or resolved.is_relative_to(output):
            raise ValueError(f"Hybrid output overlaps protected input: {path}")

    dataset = dataset_for(args, finer_config)
    pixel_scope = dataset.get("pixel_scope", "fake")
    rows = checked_rows(args.manifest, args.image_root, args.mask_root, split=dataset["split"],
                        expected_samples=dataset["expected_samples"], inspect_masks=False,
                        allow_unmasked_fake=pixel_scope == "valid_fake")
    total = int(shared["training"]["epochs"])
    image_size = int(shared["experiment"]["image_size"])
    same = {
        "manifest_sha256": sha256_file(args.manifest), "split": dataset["split"], "samples": len(rows),
        "image_root": str(args.image_root.resolve()),
        "sample_ids_sha256": hashlib.sha256("\n".join(row.sample_id for row in rows).encode()).hexdigest(),
        "total_checkpoints": total, "checkpoint_epochs": list(range(1, total + 1)),
        "image_size": image_size, "positive_class": 1, "batch_size": 1, "dtype": "float32",
        "classification_gate": float(shared["edgecam"]["classification_gate"]),
        "fusion": "gated_streaming_pixelwise_max", "normalize": True, "final_relu": True,
    }
    normalization_order = "ReLU, per-image min-max, model-size bilinear, gated max, native-size bilinear"
    finer_fields = {
        "normalization_order": normalization_order, "finer_cam": finer_config["finer_cam"],
        "normalization_epsilon": float(shared["edgecam"]["epsilon"]), "model": shared["model"],
    }
    sop = {
        "proposal_format": "mcg_hwk", "proposal_metadata_dir": str(args.proposal_metadata_dir.resolve()),
        "expected_count": 50, "kernel_size": 3, "morphology_iterations": 1,
        "scoring": "paper_eq_7_8_sum(proposal_boundary * continuous_fused_cam)",
    }
    mcg = verify_cache(rows, args.image_root, args.proposal_dir, args.proposal_metadata_dir, args.mcg_root)
    same, predictions, counts, references = read_references(
        args.edgecam_dir, args.finer_cam_dir, rows, same, sha256_file(shared_path),
        finer_fields, sha256_file(finer_path), mcg, sop, pixel_scope=pixel_scope,
    )

    input_maps = {}
    checkpoints = []
    if args.method == "map_average":
        input_maps = map_inputs(args.edgecam_dir, args.finer_cam_dir, rows, predictions, counts,
                                args.image_root, total=total, image_size=image_size)
    else:
        checkpoints = discover_epoch_checkpoints(args.checkpoint_dir, expected_epochs=total)
        if checkpoint_hashes(checkpoints) != same["checkpoint_sha256"]:
            raise ValueError("Current checkpoint SHA256 list differs from both baselines")

    if args.verify_only:
        print(json.dumps({
            "status": "verified", "method": args.method, "dataset": args.dataset,
            "samples": len(rows), "checkpoint_count": total, "map_pairs_verified": len(input_maps),
            "mcg_cache": mcg, "pre_sop_pixel_threshold": same["final_threshold"],
        }, indent=2))
        return

    repo = Path(__file__).resolve().parents[1]
    contract = {
        **same, "format_version": 1, "dataset": args.dataset,
        "cam_provider": args.method, "method_parameters": config[args.method],
        "config_sha256": sha256_file(args.config), "shared_config_sha256": sha256_file(shared_path),
        "code_commit": subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip(),
        "manifest_path": str(args.manifest.resolve()), "reference_runs": references,
        "normalization_epsilon": finer_fields["normalization_epsilon"],
        "baseline_normalization_order": normalization_order,
        "final_threshold_role": "pre-SOP pixel threshold from EdgeCAM run",
        "epoch_selection_policy": "softmax(label-free logits)[fake] >= classification_gate",
        "mcg_cache": mcg, "sop": sop,
    }
    if args.method == "map_average":
        if args.reuse_from is not None:
            raise ValueError("Map Average reuses the two parent CAMs directly")
        if args.benchmark_audit is not None:
            contract["benchmark"] = {
                "audit_path": str(args.benchmark_audit.resolve()), "audit_sha256": sha256_file(args.benchmark_audit),
                "parent_cams_reused": True, "new_checkpoint_inference_samples": 0,
            }
        contract.update(
            fusion="equal_weight_map_average_after_baseline_epoch_max",
            source_maps_sha256=hashlib.sha256(json.dumps(input_maps, sort_keys=True).encode()).hexdigest(),
            normalization_order=normalization_order + ", equal-weight average",
        )
        run_average(args, rows, contract, predictions, counts, input_maps)
    else:
        profile = apply_profile(finer_config["runtime"])
        contract.update(
            computation_profile=profile, checkpoint_paths=[str(path) for path in checkpoints],
            model=shared["model"], preprocessing={"color_mode": "RGB",
                                                   "transform": repr(build_transforms(shared, train=False))},
            normalization_order=normalization_order,
            torch_version=torch.__version__, cuda_runtime=torch.version.cuda, num_workers=0,
        )
        run_stream(args, shared, finer_config, rows, checkpoints, contract, predictions, counts,
                   extractor_type=ContrastiveEdgeCAM, cam_options=config["contrastive_edgecam"],
                   candidate_name="contrastive_edgecam")


if __name__ == "__main__":
    main()
