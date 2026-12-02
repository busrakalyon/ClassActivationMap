"""Resumable proposal selection and paired diagnostics for experiments 4–5."""
from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image

from edge_finer_research.cams.streaming_fusion import write_npy_atomic
from edge_finer_research.data.manifest import sha256_file
from edge_finer_research.proposals.mcg import MCGNpzProposalProvider
from edge_finer_research.proposals.sobel_guided import select_sobel_proposal, sobel_support
from edge_finer_research.proposals.sop import SOPResult, select_object_proposal
from edge_finer_research.reporting.provenance import atomic_json, atomic_text, fingerprint
from hybrid_inputs import load_native_map, read_json, require_fields
from attention_inputs import SOP_EQ, SOP_SETTINGS

SOBEL_EQ = "sum(proposal_boundary * continuous_fused_cam * ((1 - lambda) + lambda * sobel_p99))"


def csv_output(path: Path, rows: list[dict]) -> None:
    with io.StringIO(newline="") as buffer:
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        text = buffer.getvalue()
    if path.exists() and path.read_bytes() != text.encode():
        raise ValueError(f"Existing CSV differs: {path}")
    atomic_text(path, text)


def save_checked_json(path: Path, value: dict) -> None:
    if path.exists() and read_json(path) != value:
        raise ValueError(f"Existing metadata differs: {path}")
    atomic_json(path, value)


def baseline_sop(path: Path, sid: str, cam, masks, *, expected: dict, allow_saved: bool) -> SOPResult:
    record, selected = path / f"{sid}.json", path / f"{sid}__post_sop.npy"
    if allow_saved and record.is_file() and selected.is_file():
        item = read_json(record)
        require_fields(item, {"sample_id": sid, "cam_dtype": "float32", "kernel_size": 3,
                             "proposal_format": "mcg_hwk", "morphology_iterations": 1,
                             "ground_truth_used_for_selection": False,
                             "image_label_used_for_selection": False}, f"baseline SOP {sid}")
        scores = np.asarray(item["all_scores"], dtype=np.float64)
        idx = item["proposal_index_zero_based"]
        if scores.shape != (expected["expected_count"],) or not np.isfinite(scores).all():
            raise ValueError("Invalid baseline SOP scores")
        mask = np.load(selected, allow_pickle=False)
        if (idx != int(np.argmax(scores)) or item.get("selected_score") != scores[idx]
                or mask.dtype != np.bool_ or not np.array_equal(mask, masks[idx])):
            raise ValueError("Baseline SOP selection differs from its scores or cached proposal")
        return SOPResult(mask, idx, float(scores[idx]), scores)
    return select_object_proposal(cam, masks, expected_count=expected["expected_count"])


def select_samples(inputs, current_dir: Path, output: Path, *, weight: float | None, resume: bool,
                   run_sha256: str) -> dict:
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError(f"Use --resume for {output}")
    output.mkdir(parents=True, exist_ok=True)
    proposals, metadata = (Path(inputs.mcg[key]) for key in ("proposal_dir", "metadata_dir"))
    provider = MCGNpzProposalProvider(proposals, expected_count=SOP_SETTINGS["expected_count"])
    baseline_dir = inputs.baseline.with_name(inputs.baseline.name + "_sop")
    old_marker = baseline_dir / "completed.json"
    if old_marker.is_file():
        expected = {**SOP_SETTINGS, "proposal_metadata_dir": str(metadata), "split": inputs.split,
                    "status": "completed", "scoring": SOP_EQ, "samples": inputs.baseline_metadata["samples"]}
        require_fields(read_json(old_marker), expected, "Baseline SOP contract")
    else:
        expected = SOP_SETTINGS
    index, records, invalid = [], [], []
    for row in inputs.rows:
        sid = row.sample_id
        try:
            base, base_hash = load_native_map(inputs.baseline / f"{sid}.npy", row)
            if base_hash != inputs.cam_hashes[sid]:
                raise ValueError("Source CAM changed after preflight")
            cam, cam_hash = (base, base_hash) if current_dir == inputs.baseline else load_native_map(
                current_dir / f"{sid}.npy", row,
            )
            mask_file, receipt = output / f"{sid}__post_sop.npy", output / f"{sid}.json"
            sample_binding = {
                "sample_id": sid, "run_sha256": run_sha256, "source_cam_sha256": base_hash, "cam_sha256": cam_hash,
                **inputs.identities[sid], "mcg_npz_sha256": sha256_file(proposals / f"{sid}.npz"),
                "mcg_metadata_sha256": sha256_file(metadata / f"{sid}.json"),
            }
            if receipt.is_file():
                item = read_json(receipt)
                require_fields(item, sample_binding, f"SOP resume {sid}")
                saved = np.load(mask_file, allow_pickle=False)
                if (saved.dtype != np.bool_ or saved.shape != cam.shape
                        or item["output_mask_sha256"] != sha256_file(mask_file)
                        or item.get("record_sha256") != fingerprint({key: value for key, value in item.items()
                                                                    if key != "record_sha256"})):
                    raise ValueError("SOP resume mask/record is incomplete or has changed")
            else:
                masks = provider.get_for_shape(sid, height=row.height, width=row.width)
                baseline = baseline_sop(baseline_dir, sid, base, masks, expected=expected, allow_saved=old_marker.is_file())
                if weight is not None:
                    rgb_bytes = (inputs.image_root / row.image_relpath).read_bytes()
                    if hashlib.sha256(rgb_bytes).hexdigest() != inputs.identities[sid]["image_sha256"]:
                        raise ValueError("Native image changed after preflight")
                    with Image.open(io.BytesIO(rgb_bytes)) as image:
                        rgb = np.asarray(image.convert("RGB"))  # Same orientation as ManifestClassificationDataset.
                    if rgb.shape[:2] != cam.shape:
                        raise ValueError("Native RGB and CAM shapes differ")
                    support, sobel_status = sobel_support(rgb)
                    chosen = select_sobel_proposal(cam, masks, support, weight=weight)
                else:
                    chosen = select_object_proposal(cam, masks)
                    sobel_status = "not_applicable"
                if mask_file.exists():
                    old = np.load(mask_file, allow_pickle=False)
                    if old.dtype != np.bool_ or not np.array_equal(old, chosen.mask):
                        raise ValueError("Incomplete SOP mask differs from deterministic recomputation")
                else:
                    write_npy_atomic(mask_file, chosen.mask)
                item = {
                    **sample_binding, **SOP_SETTINGS, "cam_dtype": "float32", "sobel_status": sobel_status,
                    "proposal_index_zero_based": chosen.proposal_index, "proposal_rank_one_based": chosen.proposal_index + 1,
                    "selected_score": chosen.score, "all_scores": chosen.scores.tolist(),
                    "baseline_proposal_index_zero_based": baseline.proposal_index,
                    "baseline_selected_score": baseline.score, "baseline_all_scores": baseline.scores.tolist(),
                    "proposal_changed": chosen.proposal_index != baseline.proposal_index,
                    "mask_changed": not np.array_equal(chosen.mask, baseline.mask),
                    "native_cam_equal": np.array_equal(cam, base), "zero_cam": not np.any(cam),
                    "output_mask_sha256": sha256_file(mask_file),
                }
                item["record_sha256"] = fingerprint(item)
                atomic_json(receipt, item)
            records.append(item)
            index.append({key: value for key, value in item.items() if key not in {"all_scores", "baseline_all_scores", "shape_hw"}})
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            invalid.append({"sample_id": sid, "stage": "proposal_selection", "reason": str(error),
                            "sobel_status": "invalid" if weight is not None else "not_applicable"})
    if invalid:
        atomic_json(output / "incomplete.json", {"status": "partial", "completed_samples": len(records),
                                                "invalid_samples": len(invalid), "errors": invalid})
        raise RuntimeError(f"proposal_selection sample={invalid[0]['sample_id']}: {invalid[0]['reason']}; {len(invalid)} invalid")

    csv_output(output / "selection_index.csv", index)
    count = len(records)
    changed = sum(item["proposal_changed"] for item in records)
    native_changed = sum(not item["native_cam_equal"] for item in records)
    masks_changed = sum(item["mask_changed"] for item in records)
    diagnostic = {
        "matched_samples": count, "different_proposal_count": changed, "different_proposal_fraction": changed / count,
        "different_final_mask_count": masks_changed, "different_final_mask_fraction": masks_changed / count,
        "native_cam_changed_count": native_changed, "native_cam_changed_fraction": native_changed / count,
        "zero_cam_count": sum(item["zero_cam"] for item in records),
        "sobel_counts": {status: sum(item["sobel_status"] == status for item in records)
                          for status in ("valid", "constant", "invalid", "not_applicable")},
    }
    save_checked_json(output / "selection_diagnostics.json", diagnostic)
    save_checked_json(output / "completed.json", {
        **SOP_SETTINGS, "status": "completed", "samples": count, "split": inputs.split,
        "proposal_metadata_dir": str(metadata), "scoring": SOP_EQ if weight is None else SOBEL_EQ,
        "sobel_weight": weight, "run_sha256": run_sha256,
    })
    return diagnostic
