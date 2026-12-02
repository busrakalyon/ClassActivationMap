"""Read-only input and baseline checks for Experiment 2."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from PIL import Image

from edge_finer_research.data.manifest import ManifestRow, read_manifest, sha256_file, validate_manifest
from edge_finer_research.evaluation.metrics import image_metrics
from edge_finer_research.proposals.mcg import mcg_git_commit, validate_reusable_cache


FAKE_SCORE_ATOL = 1e-5


def checked_rows(
    manifest: Path, image_root: Path, mask_root: Path, *, split: str, expected_samples: int,
    inspect_masks: bool = True, allow_unmasked_fake: bool = False,
) -> list[ManifestRow]:
    rows = [row for row in read_manifest(manifest) if row.split == split]
    if len(rows) != expected_samples or {row.label for row in rows} != {0, 1}:
        raise ValueError(f"Expected {expected_samples} samples of both classes in split={split}")
    options = {"allow_unmasked_fake": True} if allow_unmasked_fake else {}
    issues = (validate_manifest(rows, image_root=image_root, mask_root=mask_root, verify_hashes=True, **options)
              if inspect_masks else validate_manifest(rows, **options))
    errors = [issue for issue in issues if issue.level == "error"]
    if errors:
        raise ValueError(f"Manifest audit failed: {errors[:5]}")
    image_paths = set()
    for row in rows:
        if row.sample_id in {"", ".", ".."} or any(char in row.sample_id for char in "/\\"):
            raise ValueError(f"Unsafe sample ID: {row.sample_id!r}")
        image = (image_root / row.image_relpath).resolve()
        if not image.is_relative_to(image_root.resolve()) or image in image_paths:
            raise ValueError(f"Unexpected or duplicate image path: {image}")
        image_paths.add(image)
        if not inspect_masks and row.image_sha256 and sha256_file(image) != row.image_sha256:
            raise ValueError(f"Image SHA-256 mismatch: {image}")
        paths = [image]
        if inspect_masks and row.mask_relpath:
            mask = (mask_root / row.mask_relpath).resolve()
            if not mask.is_relative_to(mask_root.resolve()):
                raise ValueError(f"Mask is outside its root: {mask}")
            paths.append(mask)
        for path in paths:
            with Image.open(path) as stream:
                if stream.size != (row.width, row.height):
                    raise ValueError(f"Manifest/image-mask dimensions disagree: {path}")
                stream.load()
    return rows


def verify_cache(
    rows: list[ManifestRow], image_root: Path, proposals: Path, metadata: Path, mcg_root: Path
) -> dict[str, Any]:
    """Run the same cache validator as MCG verify-only, without its recovery writes."""
    for directory in (proposals, metadata, mcg_root):
        if not directory.is_dir():
            raise FileNotFoundError(f"Required existing MCG directory: {directory}")
    commit = mcg_git_commit(mcg_root)
    digest = hashlib.sha256()
    for row in rows:
        sample = row.sample_id
        archive = proposals / f"{sample}.npz"
        info = metadata / f"{sample}.json"
        image_sha = row.image_sha256 or sha256_file(image_root / row.image_relpath)
        valid = validate_reusable_cache(
            archive, info, sample_id=sample, image_sha256=image_sha,
            expected_height=row.height, expected_width=row.width, expected_count=50,
            mode="accurate", mcg_source_commit=commit,
        )
        if not valid:
            raise FileNotFoundError(f"Missing MCG cache pair for {sample}: {archive} and {info}")
        digest.update(f"{sample}\t{sha256_file(archive)}\t{sha256_file(info)}\n".encode())
    return {
        "mode": "accurate", "top_k": 50, "samples": len(rows), "read_only": True,
        "proposal_dir": str(proposals.resolve()), "metadata_dir": str(metadata.resolve()),
        "mcg_root": str(mcg_root.resolve()), "current_mcg_commit": commit,
        "sample_npz_and_metadata_sha256": digest.hexdigest(),
    }


def read_predictions(path: Path, rows: list[ManifestRow]) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as stream:
        items = list(csv.DictReader(stream))
    indexed = {item["sample_id"]: item for item in items}
    if len(items) != len(indexed) or indexed.keys() != {row.sample_id for row in rows}:
        raise ValueError(f"Image predictions do not match the manifest sample IDs: {path}")
    predictions = []
    for row in rows:
        item = indexed[row.sample_id]
        label, predicted, score = int(item["label"]), int(item["predicted_label"]), float(item["fake_score"])
        if label != row.label or predicted not in (0, 1) or not 0.0 <= score <= 1.0:
            raise ValueError(f"Invalid image prediction for {row.sample_id}: {path}")
        predictions.append({"sample_id": row.sample_id, "label": label,
                            "predicted_label": predicted, "fake_score": score})
    return predictions


def read_baseline(
    root: Path, rows: list[ManifestRow], expected: dict[str, Any], *, require_sop: bool,
    expected_sop: dict[str, Any] | None = None, pixel_scope: str = "fake",
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, Any]]:
    path = root / "run_metadata.json"
    done = json.loads((root / "completed.json").read_text(encoding="utf-8"))
    metadata = json.loads(path.read_text(encoding="utf-8"))
    total = expected["total_checkpoints"]
    if (done["status"], done["samples"], done["total_epochs"]) != ("completed", len(rows), total):
        raise ValueError("EdgeCAM baseline streaming output is incomplete or for another dataset")
    if metadata.get("status") != "completed" or metadata.get("cam_provider") != "paper_edgecam":
        raise ValueError("Expected completed paper_edgecam run metadata")
    differences = {key: (metadata.get(key), value) for key, value in expected.items()
                   if metadata.get(key) != value}
    if differences:
        raise ValueError(f"EdgeCAM baseline comparison contract differs: {sorted(differences)}")
    threshold = metadata.get("final_threshold")
    if not isinstance(threshold, (int, float)) or not 0.0 < threshold <= 1.0:
        raise ValueError("Expected a valid EdgeCAM pre-SOP pixel threshold in run metadata")
    sop_path = root.with_name(root.name + "_sop") / "completed.json"
    if require_sop or sop_path.is_file():
        sop = json.loads(sop_path.read_text(encoding="utf-8"))
        if (sop.get("status"), sop.get("samples"), sop.get("split")) != ("completed", len(rows), expected["split"]):
            raise ValueError("EdgeCAM SOP baseline is incomplete")
        differing = [key for key, value in (expected_sop or {}).items() if sop.get(key) != value]
        if differing:
            raise ValueError(f"EdgeCAM SOP cache or protocol differs: {differing}")
    predictions_path = root / "image_predictions.csv"
    predictions = read_predictions(predictions_path, rows)
    counts = {}
    for row in rows:
        meta = json.loads((root / f"{row.sample_id}.json").read_text(encoding="utf-8"))
        valid_count = meta.get("valid_epochs")
        if (meta.get("total_epochs"), meta.get("method")) != (total, "max") or (
            type(valid_count) is not int or not 0 <= valid_count <= total
        ):
            raise ValueError(f"Invalid baseline epoch metadata for {row.sample_id}")
        counts[row.sample_id] = valid_count
    fingerprints = {
        "run_metadata_sha256": sha256_file(path),
        "predictions_sha256": sha256_file(predictions_path),
        "valid_counts_sha256": hashlib.sha256(json.dumps(counts, sort_keys=True).encode()).hexdigest(),
        "actual_backend": metadata["computation_profile"]["actual_backend"],
        "pre_sop_pixel_threshold": threshold,
        "per_epoch_decisions_available": False,
    }
    if require_sop:
        evaluation = root.with_name(root.name + "_sop_evaluation") / "metrics.json"
        measured = json.loads(evaluation.read_text(encoding="utf-8"))
        for key, value in classification_metrics(predictions).items():
            if measured.get(key) != value:
                raise ValueError(f"COVERAGE EdgeCAM metrics do not match its predictions: {key}")
        if (measured.get("metric_protocol", {}).get("pixel_scope") != pixel_scope
                or measured.get("samples") != sum(row.label == 1 and (pixel_scope != "valid_fake" or bool(row.mask_relpath)) for row in rows)
                or any(not isinstance(measured.get(key), (int, float))
                       or not math.isfinite(measured[key]) for key in ("pixel_f1", "iou", "c_f1"))):
            raise ValueError("COVERAGE EdgeCAM evaluation is incomplete")
        fingerprints["sop_metrics_sha256"] = sha256_file(evaluation)
    if sop_path.is_file():
        fingerprints["sop_metadata_sha256"] = sha256_file(sop_path)
    return predictions, counts, fingerprints


def classification_metrics(predictions: list[dict[str, Any]]) -> dict[str, float]:
    metrics = image_metrics(
        [item["label"] for item in predictions],
        [item["predicted_label"] for item in predictions],
        [item["fake_score"] for item in predictions],
    )
    if len({item["label"] for item in predictions}) != 2:
        return {"image_auc": None, "image_f1": None}
    return {"image_auc": metrics.auc, "image_f1": metrics.paper_f1}


def compare_classification(
    baseline: list[dict[str, Any]], candidate: list[dict[str, Any]],
    baseline_counts: dict[str, int], candidate_counts: dict[str, int], *,
    candidate_name: str = "finer_cam",
) -> dict[str, Any]:
    label_diffs, score_diffs, count_diffs = [], [], []
    max_score_diff = 0.0
    for reference, result in zip(baseline, candidate, strict=True):
        sample = reference["sample_id"]
        if (result["sample_id"], result["label"]) != (sample, reference["label"]):
            raise ValueError("Baseline and Finer-CAM predictions are for different samples or labels")
        if reference["predicted_label"] != result["predicted_label"]:
            label_diffs.append(sample)
        difference = abs(reference["fake_score"] - result["fake_score"])
        max_score_diff = max(max_score_diff, difference)
        if difference > FAKE_SCORE_ATOL:
            score_diffs.append(sample)
        if baseline_counts[sample] != candidate_counts[sample]:
            count_diffs.append(sample)
    base_metrics = classification_metrics(baseline)
    candidate_metrics = classification_metrics(candidate)
    return {
        "passed": not (label_diffs or score_diffs or count_diffs) and base_metrics == candidate_metrics,
        "samples": len(baseline), "probability_atol": FAKE_SCORE_ATOL,
        "max_abs_fake_probability_difference": max_score_diff,
        "predicted_label_mismatches": label_diffs, "fake_probability_mismatches": score_diffs,
        "valid_epoch_count_mismatches": count_diffs,
        "baseline_image_metrics": base_metrics, f"{candidate_name}_image_metrics": candidate_metrics,
        "epoch_comparison": "aggregate valid counts only; baseline did not save epoch-by-epoch flags",
    }
