"""Validate the two existing CAM runs and bind a native map to its streaming sample."""
from __future__ import annotations

import hashlib
import io
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from edge_finer_research.cams.map_average import validate_normalized_map
from edge_finer_research.cams.streaming_fusion import load_state
from edge_finer_research.data.manifest import ManifestRow, sha256_file
from finer_cam_inputs import classification_metrics, read_baseline, read_predictions
from stream_edgecam_fusion import resize_native, state_path


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def require_fields(record: dict, expected: dict, source: str) -> None:
    differing = [key for key, value in expected.items() if record.get(key) != value]
    if differing:
        raise ValueError(f"{source} does not match the experiment contract: {', '.join(differing)}")


def read_references(
    edge: Path, finer: Path, rows: list[ManifestRow], shared: dict, shared_sha256: str,
    finer_config: dict, finer_config_sha256: str, mcg: dict, sop: dict, *, pixel_scope: str = "fake",
) -> tuple[dict, list[dict], dict[str, int], dict]:
    """Compare the recorded checkpoint and input identities without opening checkpoints."""
    edge_meta_path = edge / "run_metadata.json"
    edge_meta = read_json(edge_meta_path)
    hashes = edge_meta.get("checkpoint_sha256")
    total = shared["total_checkpoints"]
    if (not isinstance(hashes, list) or len(hashes) != total
            or any(not isinstance(item, str) or not re.fullmatch(r"[0-9a-f]{64}", item) for item in hashes)):
        raise ValueError("EdgeCAM is missing a valid ordered checkpoint SHA256 list")
    protocol = {**shared, "checkpoint_sha256": hashes}
    predictions, counts, edge_reference = read_baseline(
        edge, rows, {**protocol, "config_sha256": shared_sha256,
                     "epsilon": finer_config["normalization_epsilon"]},
        require_sop=True, expected_sop=sop, pixel_scope=pixel_scope,
    )
    threshold = edge_reference["pre_sop_pixel_threshold"]
    finer_meta_path = finer / "run_metadata.json"
    finer_meta = read_json(finer_meta_path)
    require_fields(finer_meta, {
        **protocol, "status": "completed",
        "cam_provider": "paper_finer_cam_gradcam_single_reference",
        "config_sha256": finer_config_sha256, "shared_config_sha256": shared_sha256,
        "final_threshold": threshold, **finer_config,
    }, "Finer-CAM run")
    recorded_backend = finer_meta.get("computation_profile", {}).get("actual_backend", {})
    fp32_backend = {
        "cuda_matmul_allow_tf32": False, "cudnn_allow_tf32": False, "cuda_autocast_enabled": False,
        "float32_matmul_precision": "highest",
    }
    require_fields(edge_reference["actual_backend"], fp32_backend, "EdgeCAM runtime")
    require_fields(recorded_backend, {
        **fp32_backend,
        "deterministic_algorithms": True, "cudnn_deterministic": True, "cudnn_benchmark": False,
    }, "Finer-CAM runtime")
    require_fields(finer_meta.get("mcg_cache", {}), {
        key: mcg[key] for key in ("mode", "top_k", "proposal_dir", "metadata_dir",
                                 "sample_npz_and_metadata_sha256")
    }, "Finer-CAM MCG cache")
    require_fields(read_json(finer / "completed.json"), {
        "status": "completed", "samples": len(rows), "total_epochs": total,
    }, "Finer-CAM completion marker")
    recorded_parity = read_json(finer / "classification_parity.json")
    if not recorded_parity.get("passed"):
        raise ValueError("Finer-CAM classification parity did not pass")
    if read_predictions(finer / "image_predictions.csv", rows) != predictions:
        raise ValueError("EdgeCAM and Finer-CAM image predictions or fake probabilities differ")
    for row in rows:
        require_fields(read_json(finer / f"{row.sample_id}.json"), {
            "total_epochs": total, "method": "max", "dtype": "float32",
            "valid_epochs": counts[row.sample_id],
        }, f"Finer-CAM sample {row.sample_id}")
    sop_path = finer.with_name(finer.name + "_sop") / "completed.json"
    evaluate_path = finer.with_name(finer.name + "_sop_evaluation") / "metrics.json"
    require_fields(read_json(sop_path), {
        **sop, "status": "completed", "samples": len(rows), "split": shared["split"],
    }, "Finer-CAM SOP")
    measured = read_json(evaluate_path)
    pixel_count = sum(row.label == 1 and (pixel_scope != "valid_fake" or bool(row.mask_relpath)) for row in rows)
    require_fields(measured, {**classification_metrics(predictions),
                              "samples": pixel_count}, "Finer-CAM evaluation")
    require_fields(measured.get("metric_protocol", {}), {"pixel_scope": pixel_scope}, "Finer-CAM metric protocol")
    if any(not isinstance(measured.get(key), (int, float)) or not math.isfinite(measured[key])
           for key in ("pixel_f1", "iou", "c_f1")):
        raise ValueError("Finer-CAM evaluation is incomplete")
    reference = {
        "edgecam": {"path": str(edge.resolve()), **edge_reference},
        "finer_cam": {
            "path": str(finer.resolve()), "run_metadata_sha256": sha256_file(finer_meta_path),
            "predictions_sha256": sha256_file(finer / "image_predictions.csv"),
            "sop_metadata_sha256": sha256_file(sop_path), "sop_metrics_sha256": sha256_file(evaluate_path),
            "backend": recorded_backend,
        },
    }
    return {**protocol, "final_threshold": threshold}, predictions, counts, reference


def load_native_map(path: Path, row: ManifestRow) -> tuple[np.ndarray, str]:
    try:
        payload = path.read_bytes()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Missing continuous CAM for {row.sample_id}: {path}") from exc
    values = np.load(io.BytesIO(payload), allow_pickle=False)
    if not isinstance(values, np.ndarray):
        values.close()
        raise ValueError(f"Expected one NPY map: {path}")
    validate_normalized_map(values, (row.height, row.width), source=str(path))
    return values, hashlib.sha256(payload).hexdigest()


def check_source_map(
    directory: Path, row: ManifestRow, prediction: dict, *, total: int, valid_epochs: int, image_size: int
) -> str:
    """Existing final .npy files lack embedded IDs. Cross-check their retained ID-tagged state."""
    final, digest = load_native_map(directory / f"{row.sample_id}.npy", row)
    state_file = state_path(directory / ".streaming_state", row.sample_id)
    if not state_file.is_file():
        raise FileNotFoundError(f"Missing ID-bound streaming state for {row.sample_id}: {state_file}")
    state = load_state(state_file, expected_sample_id=row.sample_id)
    validate_normalized_map(state.map, (image_size, image_size), source=str(state_file))
    if (state.processed_checkpoint_count, state.valid_count, state.predicted_class, state.fake_score) != (
        total, valid_epochs, prediction["predicted_label"], prediction["fake_score"],
    ):
        raise ValueError(f"State, epoch count or predictions disagree for {row.sample_id}: {directory}")
    if (valid_epochs == 0 and np.any(state.map)) or not np.array_equal(final, resize_native(state.map, row)):
        raise ValueError(f"Native CAM does not match the ID-bound streaming state: {row.sample_id}: {directory}")
    return digest


def map_inputs(
    edge: Path, finer: Path, rows: list[ManifestRow], predictions: list[dict],
    counts: dict[str, int], image_root: Path, *, total: int, image_size: int,
) -> dict[str, dict[str, Any]]:
    for directory in (edge, finer):
        require_fields(read_json(directory / "completed.json"), {"state_retained": True}, str(directory))
    result = {}
    for row, prediction in zip(rows, predictions, strict=True):
        if row.sample_id != prediction["sample_id"]:
            raise ValueError(f"Incorrect prediction order for {row.sample_id}")
        hashes = {
            name: check_source_map(directory, row, prediction, total=total,
                                   valid_epochs=counts[row.sample_id], image_size=image_size)
            for name, directory in (("edgecam", edge), ("finer_cam", finer))
        }
        result[row.sample_id] = {
            "image_sha256": row.image_sha256 or sha256_file(image_root / row.image_relpath),
            "shape_hw": [row.height, row.width], "map_sha256": hashes,
        }
    return result
