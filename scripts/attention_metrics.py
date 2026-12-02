"""Compare evaluation artifacts only after their split, hashes and pixel scope agree."""
from __future__ import annotations

import math
from pathlib import Path

from edge_finer_research.data.manifest import sha256_file
from edge_finer_research.reporting.experiment_summary import Issues, Run, evaluate_saved, csv_rows
from edge_finer_research.reporting.provenance import fingerprint
from attention_selection import csv_output, save_checked_json
from hybrid_inputs import read_json


def check_evaluation(directory: Path, cam: Path, sop: Path, manifest: Path, rows: list, split: str):
    issues = Issues()
    provenance_path = directory / "evaluation_provenance.json"
    provenance = read_json(provenance_path) if provenance_path.is_file() else {}
    run = Run(cam, "", "", None, "", "", split, None, cam.parent)
    files = {
        "manifest": manifest, "image_predictions": cam / "image_predictions.csv",
        "cam_metadata": cam / "run_metadata.json", "sop_completion": sop / "completed.json",
        "sop_selection_index": sop / "selection_index.csv", "metrics": directory / "metrics.json",
        "per_image": directory / "per_image.csv",
    }
    result = evaluate_saved(run, files, {row.sample_id: row for row in rows}, split, provenance, issues)
    if issues.has_errors() or result[-1] not in {"hash_bound", "legacy_structural"}:
        raise ValueError(f"Unverified evaluation {directory}: {issues.json()}")
    return (*result, csv_rows(files["per_image"], issues))


def write_paired(inputs, current: dict, reference: dict, output: Path, *, candidate_root: Path) -> dict:
    masks = {row.sample_id: inputs.identities[row.sample_id]["gt_sha256"]
             for row in inputs.rows if row.sample_id in current["pixels"]}
    diagnostic = {"delta_units": "absolute metric units [0,1]", "comparisons": {}}
    rows = []
    for label, parent in reference.items():
        pixels = parent["pixels"]
        if (not pixels or not current["pixels"] or pixels.keys() != current["pixels"].keys()
                or parent["gt"] != current["gt"] or current["gt"] != fingerprint(masks)
                or parent["protocol"].get("pixel_scope") != current["protocol"].get("pixel_scope")
                or parent["protocol"].get("pixel_aggregation") != current["protocol"].get("pixel_aggregation")):
            diagnostic["comparisons"][label] = {"status": "unavailable",
                                                 "reason": parent.get("reason") or "Different/unverified sample, GT or metric scope"}
            continue
        paired = [
            {"reference": label, "sample_id": sid, "pixel_f1_delta": float(result["pixel_f1"]) - float(pixels[sid]["pixel_f1"]),
             "iou_delta": float(result["iou"]) - float(pixels[sid]["iou"])}
            for sid, result in current["pixels"].items()
        ]
        rows.extend(paired)
        diagnostic["comparisons"][label] = {"status": "verified", "samples": len(paired),
                                              **{key: math.fsum(row[key] for row in paired) / len(paired)
                                                 for key in ("pixel_f1_delta", "iou_delta")}}
    if rows:
        csv_output(output / "paired_pixel_differences.csv", rows)
    diagnostic["candidate_metrics_sha256"] = sha256_file(candidate_root / "metrics.json")
    save_checked_json(output / "paired_diagnostics.json", diagnostic)
    return diagnostic
