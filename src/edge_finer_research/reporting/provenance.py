from __future__ import annotations

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from edge_finer_research.data.manifest import sha256_file


def fingerprint(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def atomic_text(path: Path, text: str) -> None:
    content = text.encode("utf-8")
    if path.is_file() and path.read_bytes() == content:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path: Path, value: dict) -> None:
    atomic_text(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


@contextmanager
def report_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def write_evaluation_provenance(args, ground_truth_hashes: dict[str, str | None]) -> None:
    """Bind saved evaluation files to their exact inputs, without altering metrics.json."""
    artifacts = {
        "manifest": args.manifest,
        "image_predictions": args.image_predictions,
        "sop_completion": args.prediction_dir / "completed.json",
        "sop_selection_index": args.prediction_dir / "selection_index.csv",
        "metrics": args.output_dir / "metrics.json",
        "per_image": args.output_dir / "per_image.csv",
    }
    if args.image_predictions is not None:
        artifacts["cam_metadata"] = args.image_predictions.parent / "run_metadata.json"
    hashes = {key: sha256_file(path) for key, path in artifacts.items()
              if path is not None and path.is_file()}
    atomic_json(args.output_dir / "evaluation_provenance.json", {
        "schema_version": 1, "split": args.split, "pixel_scope": args.pixel_scope,
        "prediction_suffix": args.prediction_suffix,
        "artifact_sha256": hashes,
        "ground_truth_sha256": fingerprint(ground_truth_hashes),
        "ground_truth_hashed_samples": len(ground_truth_hashes),
    })
