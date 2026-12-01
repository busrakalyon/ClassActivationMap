from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from edge_finer_research.cams.computation_profile import (
    apply_scientific_cam_profile, verify_scientific_cam_runtime,
)
from edge_finer_research.cams.finer_cam import PaperFinerCAM
from edge_finer_research.cams.streaming_fusion import (
    StreamingMaxState, discover_epoch_checkpoints, load_state, save_state_atomic,
    update_streaming_max, write_json_atomic, write_npy_atomic,
)
from edge_finer_research.config import load_toml
from edge_finer_research.data.dataset import ManifestClassificationDataset, build_transforms
from edge_finer_research.data.manifest import ManifestRow, sha256_file
from edge_finer_research.models.checkpoints import load_checkpoint
from edge_finer_research.models.training import build_model
from finer_cam_inputs import checked_rows, compare_classification, read_baseline, verify_cache
from stream_edgecam_fusion import load_or_initialize_state, resize_native, state_path, write_csv_atomic
from benchmark_cam_cache import add_cache_args, configure_cache, dataset_for, save_cache_receipt, seed_states


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stream single-reference Finer-CAM epoch max fusion")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment2_finer_cam.toml"))
    parser.add_argument("--dataset", required=True, help="Dataset section from the selected config")
    for name in ("manifest", "image-root", "mask-root", "checkpoint-dir", "baseline-dir",
                 "proposal-dir", "proposal-metadata-dir", "mcg-root", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--verify-only", "--prepare-only", action="store_true")
    action.add_argument("--resume", action="store_true")
    add_cache_args(parser)
    return parser.parse_args()


def protocol(config: dict, shared: dict) -> None:
    cam = config["finer_cam"]
    if (cam["method"], cam["gamma"], cam["target_class"], cam["reference_class"]) != (
        "cvpr2025_gradcam_single_reference", 0.6, 1, 0
    ):
        raise ValueError("Experiment 2 requires the preregistered gamma=0.6, fake=1, reference real=0")
    if (shared["experiment"]["class_names"] != ["real", "fake"]
            or shared["experiment"]["positive_class"] != 1
            or shared["data"]["fake_label"] != 1):
        raise ValueError("Shared classifier must use authentic=0 and tampered=1")
    if (cam["target_layer"] != shared["model"]["target_layer"]
            or cam["normalization"] != "edgecam_per_sample_minmax"
            or not shared["edgecam"]["normalize"] or not shared["edgecam"]["final_relu"]
            or shared["edgecam"]["epoch_fusion"] != "max"
            or shared["edgecam"]["classification_gate"] != 0.5
            or shared["training"]["epochs"] != 100):
        raise ValueError("Finer-CAM protocol differs from the shared layer, CAM profile or epoch policy")
    if config["runtime"] != {
        "device": "cuda", "batch_size": 1, "dtype": "float32", "model_eval": True,
        "amp": False, "tf32": False, "deterministic": True, "cublas_workspace_config": ":4096:8",
    }:
        raise ValueError("Unexpected Experiment 2 computation profile")
    if config["sop"] != {"mode": "accurate", "top_k": 50, "kernel_size": 3, "iterations": 1}:
        raise ValueError("Finer-CAM requires the common SOP policy")


def apply_profile(runtime: dict) -> dict:
    workspace = runtime["cublas_workspace_config"]
    if torch.cuda.is_initialized():
        raise RuntimeError("Apply the deterministic profile before CUDA initialization")
    if os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", workspace) != workspace:
        raise RuntimeError(f"Set CUBLAS_WORKSPACE_CONFIG={workspace} before scientific CAM")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    profile = apply_scientific_cam_profile(runtime["device"], batch_size=runtime["batch_size"])
    actual = profile["actual_backend"]
    if not actual["deterministic_algorithms"] or not actual["cudnn_deterministic"] or actual["cudnn_benchmark"]:
        raise RuntimeError(f"Deterministic settings did not take effect: {actual}")
    return {**profile, "cublas_workspace_config": workspace, "deterministic_required": True}


def checkpoint_hashes(paths: list[Path]) -> list[str]:
    hashes = []
    for path in paths:
        digest = sha256_file(path)
        sidecar = path.with_suffix(".pt.sha256")
        if sidecar.exists() and sidecar.read_text(encoding="ascii").split() != [digest, path.name]:
            raise ValueError(f"Checkpoint SHA256 sidecar mismatch: {path}")
        hashes.append(digest)
    return hashes


def load_shared_model(path: Path, shared: dict, *, epoch: int, device: torch.device) -> torch.nn.Module:
    saved = load_checkpoint(path, map_location="cpu")
    if saved.get("epoch") != epoch or saved.get("inference_policy") != "label_free_scaled_cosine":
        raise ValueError(f"Checkpoint epoch or label-free inference policy mismatch: {path}")
    if saved["config"]["model"] != shared["model"] or any(
        saved["config"]["experiment"][key] != shared["experiment"][key]
        for key in ("class_names", "positive_class", "image_size")
    ):
        raise ValueError(f"Checkpoint model configuration mismatch: {path}")
    model = build_model(shared, pretrained=False)
    model.load_state_dict(saved["model_state"], strict=True)
    return model.to(device=device, dtype=torch.float32).eval()


def pending_rows(state_dir: Path, rows: list[ManifestRow], index: int, total: int, *, reused=()) -> list[int]:
    """Read only counters at the epoch boundary, allowing partial-epoch resume."""
    pending = []
    for item, row in enumerate(rows):
        if row.sample_id in reused:
            continue
        path = state_path(state_dir, row.sample_id)
        count = 0
        if path.is_file():
            with np.load(path, allow_pickle=False) as state:
                if state["sample_id"].item() != row.sample_id:
                    raise RuntimeError(f"Unexpected sample in streaming state: {path}")
                count = int(state["processed_checkpoint_count"])
        if not index <= count <= total:
            raise RuntimeError(f"Streaming state counter {count} inconsistent for {row.sample_id}")
        if count == index:
            pending.append(item)
    return pending


def update_from_cam(state: StreamingMaxState, result: Any, *, target: int, gate: float) -> StreamingMaxState:
    # Same FP32 softmax and inclusive gate as stream_edgecam_fusion.py.
    probability = float(result.logits.softmax(dim=1).cpu().numpy()[0, target])
    return update_streaming_max(
        state, result.maps[0].cpu().numpy(), valid=probability >= gate,
        logits=result.logits[0].cpu().numpy(), predicted_class=int(result.predicted_classes[0]),
        fake_score=probability,
    )


def initialize_output(output: Path, contract: dict, *, resume: bool) -> bool:
    state_dir = output / ".streaming_state"
    path = state_dir / "run_contract.json"
    if resume:
        if json.loads(path.read_text(encoding="utf-8")) != contract:
            raise RuntimeError("CAM resume contract changed; existing output retained")
        if (output / "completed.json").is_file():
            metadata = json.loads((output / "run_metadata.json").read_text(encoding="utf-8"))
            if (metadata.get("status") != "completed"
                    or not metadata.get("classification_parity", {}).get("passed")
                    or not (output / "image_predictions.csv").is_file()):
                raise RuntimeError("Completed CAM run is missing verified classification output")
            return True
        return False
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"CAM output exists: {output}; specify --resume")
    write_json_atomic(path, contract)
    return False


def run_stream(
    args: argparse.Namespace, shared: dict, config: dict, rows: list[ManifestRow],
    checkpoints: list[Path], contract: dict, baseline_predictions: list[dict],
    baseline_counts: dict[str, int], *, extractor_type=PaperFinerCAM,
    cam_options: dict | None = None, candidate_name: str = "finer_cam",
) -> None:
    output, state_dir = args.output_dir, args.output_dir / ".streaming_state"
    reused = configure_cache(args, rows, contract)
    if initialize_output(output, contract, resume=args.resume):
        print(json.dumps({"status": "already_completed", "output": str(output)}))
        return
    write_json_atomic(output / "run_metadata.json", {"status": "running", **contract})
    seed_states(args, rows, contract, reused, state_path)
    device = torch.device(config["runtime"]["device"])
    dataset = ManifestClassificationDataset(rows, args.image_root, build_transforms(shared, train=False))
    cam = config["finer_cam"] if cam_options is None else cam_options
    target, image_size, gate = cam["target_class"], contract["image_size"], contract["classification_gate"]
    total = len(checkpoints)
    verification = None
    for index, path in enumerate(checkpoints):
        pending = pending_rows(state_dir, rows, index, total, reused=reused)
        if not pending:
            continue
        model = load_shared_model(path, shared, epoch=index + 1, device=device)
        loader = DataLoader(Subset(dataset, pending), batch_size=1, shuffle=False,
                            num_workers=0, pin_memory=True)
        layer = model.resolve_target_layer(cam["target_layer"])
        with extractor_type(
            model, layer, gamma=cam["gamma"], target_class=target,
            reference_class=cam["reference_class"], epsilon=contract["normalization_epsilon"],
            output_size=(image_size, image_size),
        ) as extractor:
            for position, (inputs, _labels, ids) in enumerate(loader):
                row = rows[pending[position]]
                if ids[0] != row.sample_id:
                    raise RuntimeError("CAM loader sample order changed")
                state_file = state_path(state_dir, row.sample_id)
                state = load_or_initialize_state(state_file, row, image_size=image_size, checkpoint_index=index)
                if state.processed_checkpoint_count != index:
                    raise RuntimeError(f"Concurrent CAM update detected for {row.sample_id}")
                images = inputs.to(device=device, dtype=torch.float32)
                if position == 0:
                    verification = verify_scientific_cam_runtime(model, images)
                    write_json_atomic(state_dir / "runtime_verification.json", verification)
                result = extractor.extract(images, target)
                state = update_from_cam(state, result, target=target, gate=gate)
                save_state_atomic(state_file, state, sample_id=row.sample_id)
                if (position + 1) % 25 == 0:
                    write_json_atomic(state_dir / "progress.json", {
                        "current_epoch": index + 1, "total_epochs": total,
                        "processed_pending_samples": position + 1, "pending_samples": len(pending),
                    })
        del extractor, model
        torch.cuda.empty_cache()
        progress = {"completed_checkpoint_count": index + 1, "total_checkpoints": total,
                    "checkpoint": path.name, "status": "checkpoint_complete"}
        write_json_atomic(state_dir / "progress.json", progress)
        print(json.dumps(progress), flush=True)

    if verification is None and (state_dir / "runtime_verification.json").is_file():
        verification = json.loads((state_dir / "runtime_verification.json").read_text(encoding="utf-8"))
    predictions, counts = [], {}
    for row in rows:
        state = load_state(state_path(state_dir, row.sample_id), expected_sample_id=row.sample_id)
        if state.processed_checkpoint_count != total:
            raise RuntimeError(f"Incomplete CAM state: {row.sample_id}")
        predictions.append({"sample_id": row.sample_id, "label": row.label,
                            "predicted_label": state.predicted_class, "fake_score": state.fake_score})
        counts[row.sample_id] = state.valid_count
    classification = compare_classification(
        baseline_predictions, predictions, baseline_counts, counts, candidate_name=candidate_name
    )
    write_json_atomic(output / "classification_parity.json", classification)
    if not classification["passed"]:
        raise RuntimeError(f"{candidate_name} vs EdgeCAM parity failed: {output / 'classification_parity.json'}")

    for row in rows:
        state = load_state(state_path(state_dir, row.sample_id), expected_sample_id=row.sample_id)
        fused = resize_native(state.map, row)
        if fused.dtype != np.float32 or not np.isfinite(fused).all():
            raise RuntimeError(f"Invalid final CAM for {row.sample_id}")
        write_npy_atomic(output / f"{row.sample_id}.npy", fused)
        write_npy_atomic(output / f"{row.sample_id}__pre_sop.npy", fused >= contract["final_threshold"])
        write_json_atomic(output / f"{row.sample_id}.json", {
            "valid_epochs": state.valid_count, "total_epochs": total, "method": "max",
            "streaming": True, "dtype": "float32",
        })
    write_csv_atomic(output / "image_predictions.csv", predictions)
    save_cache_receipt(output, rows, contract, state_path)
    write_json_atomic(output / "run_metadata.json", {
        "status": "completed", **contract, "runtime_verification": verification,
        "classification_parity": classification,
    })
    write_json_atomic(output / "completed.json", {
        "status": "completed", "samples": len(rows), "total_epochs": total,
        "last_checkpoint": checkpoints[-1].name, "fusion": contract["fusion"], "state_retained": True,
    })
    print(json.dumps({"status": "completed", "output": str(output)}))


def main() -> None:
    args = parse_args()
    config = load_toml(args.config)
    shared_path = args.config.parent / config["baseline_config"]
    shared = load_toml(shared_path)
    protocol(config, shared)
    dataset = dataset_for(args, config)
    pixel_scope = dataset.get("pixel_scope", "fake")
    output = args.output_dir.resolve()
    for protected in (args.baseline_dir, args.image_root, args.mask_root, args.checkpoint_dir,
                      args.proposal_dir, args.proposal_metadata_dir, args.mcg_root):
        if output.is_relative_to(protected.resolve()) or protected.resolve().is_relative_to(output):
            raise ValueError(f"Finer-CAM output overlaps protected input: {protected}")
    rows = checked_rows(args.manifest, args.image_root, args.mask_root, split=dataset["split"],
                        expected_samples=dataset["expected_samples"], allow_unmasked_fake=pixel_scope == "valid_fake")
    epochs = int(shared["training"]["epochs"])
    checkpoints = discover_epoch_checkpoints(args.checkpoint_dir, expected_epochs=epochs)
    shared_contract = {
        "manifest_sha256": sha256_file(args.manifest), "split": dataset["split"],
        "image_root": str(args.image_root.resolve()), "samples": len(rows),
        "sample_ids_sha256": hashlib.sha256("\n".join(row.sample_id for row in rows).encode()).hexdigest(),
        "total_checkpoints": epochs, "checkpoint_epochs": list(range(1, epochs + 1)),
        "checkpoint_sha256": checkpoint_hashes(checkpoints),
        "batch_size": 1, "dtype": "float32", "positive_class": 1,
        "image_size": int(shared["experiment"]["image_size"]),
        "classification_gate": float(shared["edgecam"]["classification_gate"]),
        "fusion": "gated_streaming_pixelwise_max",
        "normalize": True, "final_relu": True, "epsilon": float(shared["edgecam"]["epsilon"]),
    }
    predictions, counts, baseline = read_baseline(
        args.baseline_dir, rows, {**shared_contract, "config_sha256": sha256_file(shared_path)},
        require_sop=dataset["require_sop_baseline"],
        pixel_scope=pixel_scope,
        expected_sop={
            "proposal_format": "mcg_hwk",
            "proposal_metadata_dir": str(args.proposal_metadata_dir.resolve()),
            "expected_count": config["sop"]["top_k"], "kernel_size": config["sop"]["kernel_size"],
            "morphology_iterations": config["sop"]["iterations"],
            "scoring": "paper_eq_7_8_sum(proposal_boundary * continuous_fused_cam)",
        },
    )
    threshold = float(baseline["pre_sop_pixel_threshold"])
    mcg = verify_cache(rows, args.image_root, args.proposal_dir, args.proposal_metadata_dir, args.mcg_root)
    if args.verify_only:
        print(json.dumps({"status": "verified", "dataset": args.dataset, "rows": len(rows),
                          "checkpoint_count": epochs, "pre_sop_pixel_threshold": threshold,
                          "mcg_cache": mcg}, indent=2))
        return
    profile = apply_profile(config["runtime"])
    code_commit = subprocess.check_output(
        ["git", "-C", str(Path(__file__).resolve().parent.parent), "rev-parse", "HEAD"], text=True
    ).strip()
    transform = build_transforms(shared, train=False)
    epsilon = shared_contract.pop("epsilon")
    contract = {
        **shared_contract, "format_version": 1, "dataset": args.dataset,
        "cam_provider": "paper_finer_cam_gradcam_single_reference",
        "code_commit": code_commit, "config_path": str(args.config.resolve()),
        "config_sha256": sha256_file(args.config), "shared_config_path": str(shared_path.resolve()),
        "shared_config_sha256": sha256_file(shared_path), "manifest_path": str(args.manifest.resolve()),
        "checkpoint_paths": [str(path) for path in checkpoints], "model": shared["model"],
        "finer_cam": config["finer_cam"], "preprocessing": {"color_mode": "RGB", "transform": repr(transform)},
        "num_workers": 0, "computation_profile": profile,
        "torch_version": torch.__version__, "cuda_runtime": torch.version.cuda,
        "epoch_selection_policy": "softmax(label-free logits)[fake] >= classification_gate",
        "classification_prediction_policy": "argmax label-free logits at final numerical checkpoint",
        "final_threshold": threshold, "final_threshold_role": "pre-SOP pixel threshold from EdgeCAM run",
        "normalization_epsilon": epsilon, "normalization_order": "ReLU, per-image min-max, model-size bilinear, gated max, native-size bilinear",
        "edgecam_reference_dir": str(args.baseline_dir.resolve()), "edgecam_reference": baseline,
        "mcg_cache": mcg, "sop": {**config["sop"], "scoring": "EdgeCAM paper Eq. 7–8", "input": "continuous fused CAM"},
    }
    run_stream(args, shared, config, rows, checkpoints, contract, predictions, counts)


if __name__ == "__main__":
    main()
