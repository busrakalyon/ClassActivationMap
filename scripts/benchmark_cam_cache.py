"""Opt-in state reuse for two audited benchmark manifests using the same CAM method."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
import torchvision

from edge_finer_research.cams.streaming_fusion import load_state
from edge_finer_research.data.benchmarks import CASIA_TAGS
from edge_finer_research.data.manifest import read_manifest, sha256_file
from edge_finer_research.reporting.provenance import atomic_json, fingerprint

REPO = Path(__file__).resolve().parents[1]
PROTOCOL_KEYS = (
    "cam_provider", "dtype", "config_sha256", "shared_config_sha256", "checkpoint_sha256",
    "checkpoint_epochs", "total_checkpoints", "image_size", "positive_class", "epsilon",
    "normalization_epsilon", "classification_gate", "final_threshold", "batch_size", "device",
    "computation_profile", "fusion", "finer_cam", "method_parameters", "preprocessing",
    "normalization_order", "normalize", "final_relu",
)


def add_cache_args(parser) -> None:
    parser.add_argument("--benchmark-audit", type=Path)
    parser.add_argument("--reuse-from", type=Path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def dataset_for(args, config: dict) -> dict:
    if args.dataset in config["datasets"]:
        return config["datasets"][args.dataset]
    if args.dataset not in CASIA_TAGS or getattr(args, "benchmark_audit", None) is None:
        raise ValueError(f"Unsupported dataset without an audited CASIA benchmark: {args.dataset}")
    report = read_json(args.benchmark_audit)
    if (report.get("status"), report.get("dataset"), report.get("manifest_sha256")) != (
        "verified", args.dataset, sha256_file(args.manifest)
    ):
        raise ValueError("Benchmark audit does not match the dataset or manifest")
    return {"split": "test", "expected_samples": 1720, "require_sop_baseline": True, "pixel_scope": "valid_fake"}


def method_source_hash() -> str:
    package = REPO / "src/edge_finer_research"
    roots = [*package.glob("cams/*.py"), *package.glob("models/*.py"), package / "data/dataset.py",
             *(REPO / "scripts" / name for name in (
                 "stream_edgecam_fusion.py", "stream_finer_cam_fusion.py", "run_hybrid_fusion.py",
                 "benchmark_cam_cache.py",
             ))]
    return fingerprint({path.relative_to(REPO).as_posix(): sha256_file(path) for path in sorted(roots)})


def cache_protocol(contract: dict, runtime: dict) -> str:
    return fingerprint({**{key: contract.get(key) for key in PROTOCOL_KEYS}, "runtime": runtime})


def sample_key(row) -> dict:
    return {"image_sha256": row.image_sha256, "shape_hw": [row.height, row.width], "label": row.label}


def validate_state(path: Path, row, contract: dict) -> None:
    size = contract["image_size"]
    state = load_state(path, expected_sample_id=row.sample_id)
    if (state.map.shape != (size, size) or not np.all((0 <= state.map) & (state.map <= 1))
            or state.processed_checkpoint_count != contract["total_checkpoints"]
            or not 0 <= state.valid_count <= state.processed_checkpoint_count
            or (not state.valid_count and np.any(state.map)) or state.logits.shape != (2,)
            or not np.isfinite(state.logits).all() or state.predicted_class not in (0, 1)
            or not 0 <= state.fake_score <= 1):
        raise ValueError(f"Invalid completed streaming state for {row.sample_id}: {path}")


def select_reusable(rows, source_rows, entries: dict) -> dict:
    selected = {}
    for row in rows:
        previous = source_rows.get(row.sample_id)
        if previous is None:
            continue
        key = sample_key(row)
        entry = entries.get(row.sample_id) or {}
        if key != sample_key(previous) or key != entry.get("sample") or not row.image_sha256:
            raise ValueError(f"Cache source image identity mismatch: {row.sample_id}")
        selected[row.sample_id] = entry["state_sha256"]
    return selected


def configure_cache(args, rows, contract: dict) -> dict:
    audit_path = getattr(args, "benchmark_audit", None)
    reuse = getattr(args, "reuse_from", None)
    if audit_path is None:
        if reuse is not None:
            raise ValueError("--reuse-from requires --benchmark-audit")
        return {}
    audit = read_json(audit_path)
    if (audit.get("status"), audit.get("manifest_sha256"), audit.get("image_root"), audit.get("dataset")) != (
        "verified", contract["manifest_sha256"], str(args.image_root.resolve()), rows[0].dataset
    ):
        raise ValueError("Benchmark audit does not match the streaming input")
    device = torch.device(contract.get("device") or contract["computation_profile"]["device"])
    cuda = torch.cuda.get_device_properties(device)
    runtime = {
        "implementation_sha256": method_source_hash(), "torch": str(torch.__version__),
        "torchvision": torchvision.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "gpu": cuda.name, "capability": [cuda.major, cuda.minor],
        "cublas_workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
    protocol_sha = cache_protocol(contract, runtime)
    selected = {}
    source_receipt_sha = None
    if reuse is not None:
        reuse = reuse.resolve()
        if reuse == args.output_dir.resolve():
            raise ValueError("Streaming cache source and destination must differ")
        receipt_path = reuse / ".streaming_state/benchmark_cache.json"
        source_receipt_sha = sha256_file(receipt_path)
        receipt = read_json(receipt_path)
        source_metadata = read_json(reuse / "run_metadata.json")
        source_manifest = Path(source_metadata["manifest_path"])
        marker = read_json(reuse / "completed.json")
        if (receipt.get("schema_version"), receipt.get("protocol_sha256"), marker.get("status"),
                source_metadata.get("status"),
                source_metadata.get("benchmark", {}).get("cam_protocol_sha256"),
                receipt.get("manifest_sha256"), source_metadata.get("manifest_sha256")) != (
            1, protocol_sha, "completed", "completed", protocol_sha,
            sha256_file(source_manifest), sha256_file(source_manifest)
        ) or marker.get("total_epochs") != contract["total_checkpoints"]:
            raise ValueError(f"CAM cache source protocol or completion differs: {reuse}")
        source_rows = {row.sample_id: row for row in read_manifest(source_manifest)}
        selected = select_reusable(rows, source_rows, receipt["samples"])
        if not selected:
            raise ValueError("No reusable samples in the audited source run")
        if any(row.label == 1 and row.sample_id not in selected for row in rows):
            raise ValueError("CASIAv1plus must reuse every CASIAv1 fake CAM")
    contract["benchmark"] = {
        "audit_path": str(audit_path.resolve()), "audit_sha256": sha256_file(audit_path),
        "cam_protocol_sha256": protocol_sha, "runtime": runtime,
        "cache_source": str(reuse) if reuse else None, "cache_source_receipt_sha256": source_receipt_sha,
        "reused_samples": len(selected), "new_samples": len(rows) - len(selected),
    }
    return selected


def seed_states(args, rows, contract: dict, reused: dict, state_path) -> None:
    for row in rows:
        if row.sample_id not in reused:
            continue
        source = state_path(args.reuse_from / ".streaming_state", row.sample_id)
        destination = state_path(args.output_dir / ".streaming_state", row.sample_id)
        payload = source.read_bytes()
        if hashlib.sha256(payload).hexdigest() != reused[row.sample_id]:
            raise ValueError(f"Cached state SHA256 mismatch: {source}")
        if destination.exists():
            if sha256_file(destination) != reused[row.sample_id]:
                raise ValueError(f"Existing seeded state differs: {destination}")
        else:
            with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(payload)
            try:
                validate_state(temporary, row, contract)
                os.replace(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)


def save_cache_receipt(output: Path, rows, contract: dict, state_path) -> None:
    if "benchmark" not in contract:
        return
    directory = output / ".streaming_state"
    samples = {}
    for row in rows:
        path = state_path(directory, row.sample_id)
        validate_state(path, row, contract)
        samples[row.sample_id] = {"sample": sample_key(row), "state_sha256": sha256_file(path)}
    atomic_json(directory / "benchmark_cache.json", {
        "schema_version": 1, "protocol_sha256": contract["benchmark"]["cam_protocol_sha256"],
        "manifest_sha256": contract["manifest_sha256"], "samples": samples,
    })
