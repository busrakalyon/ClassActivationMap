from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from edge_finer_research.data.manifest import read_manifest
from edge_finer_research.evaluation.metrics import combined_f1, image_metrics, pixel_metrics
from edge_finer_research.reporting.provenance import write_evaluation_provenance


def finite_or_none(value: float) -> float | None:
    return value if math.isfinite(value) else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--mask-root", type=Path, required=True)
    parser.add_argument("--prediction-dir", type=Path, required=True)
    parser.add_argument("--image-predictions", type=Path)
    parser.add_argument("--skip-image-metrics", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--prediction-suffix", default="__pre_sop.npy")
    parser.add_argument("--pixel-scope", choices=("fake", "all", "valid_fake"), default="fake",
                        help="valid_fake evaluates only fake rows with a reviewed mask in the manifest")
    parser.add_argument("--report-provenance", action="store_true",
                        help="Record the hashes of evaluation inputs in a separate sidecar")
    parser.add_argument("--strict-benchmark", action="store_true",
                        help="Never synthesize missing fake GT; represent undefined metrics as null")
    args = parser.parse_args()
    if args.report_provenance and any((args.output_dir / filename).exists()
                                      for filename in ("metrics.json", "per_image.csv", "evaluation_provenance.json")):
        raise FileExistsError(f"Existing evaluation retained: {args.output_dir}")
    rows = [row for row in read_manifest(args.manifest) if row.split == args.split]
    by_id = {row.sample_id: row for row in rows}
    if not rows:
        raise RuntimeError(f"No manifest rows for split={args.split}")
    measured_image = None
    if not args.skip_image_metrics or (args.strict_benchmark and args.image_predictions is not None):
        if args.image_predictions is None:
            raise ValueError("--image-predictions is required unless --skip-image-metrics is used")
        with args.image_predictions.open("r", newline="", encoding="utf-8") as handle:
            image_rows = list(csv.DictReader(handle))
        if {row["sample_id"] for row in image_rows} != set(by_id):
            raise RuntimeError(
                "Image prediction IDs do not exactly match the selected manifest split"
            )
        diagnostic_image = image_metrics(
            [int(row["label"]) for row in image_rows],
            [int(row["predicted_label"]) for row in image_rows],
            [float(row["fake_score"]) for row in image_rows],
        )
        if not args.skip_image_metrics and (not args.strict_benchmark or {row.label for row in rows} == {0, 1}):
            measured_image = diagnostic_image
    else:
        diagnostic_image = None
    per_image: list[dict[str, object]] = []
    ground_truth_hashes: dict[str, str | None] = {}
    for row in rows:
        if args.pixel_scope in {"fake", "valid_fake"} and row.label == 0:
            continue
        if args.pixel_scope == "valid_fake" and not row.mask_relpath:
            continue
        if row.mask_relpath:
            mask_path = args.mask_root / row.mask_relpath
            if args.report_provenance:
                data = mask_path.read_bytes()
                digest = hashlib.sha256(data).hexdigest()
                if row.mask_sha256 and row.mask_sha256.lower() != digest:
                    raise ValueError(f"Ground-truth mask differs from the manifest SHA256: {mask_path}")
                ground_truth_hashes[row.sample_id] = digest
                with Image.open(io.BytesIO(data)) as source:
                    ground_truth = np.asarray(source.convert("L")) > 0
            else:
                with Image.open(mask_path) as source:
                    ground_truth = np.asarray(source.convert("L")) > 0
        else:
            if args.strict_benchmark and row.label == 1:
                raise ValueError(f"Missing reviewed GT for {row.sample_id}")
            ground_truth = np.zeros((row.height, row.width), dtype=bool)
            if args.report_provenance:
                ground_truth_hashes[row.sample_id] = None
        prediction_path = args.prediction_dir / f"{row.sample_id}{args.prediction_suffix}"
        prediction = np.load(prediction_path, allow_pickle=False).astype(bool)
        result = pixel_metrics(ground_truth, prediction)
        per_image.append(
            {
                "sample_id": row.sample_id,
                "pixel_f1": result.f1,
                "iou": result.iou,
                "tp": result.tp,
                "tn": result.tn,
                "fp": result.fp,
                "fn": result.fn,
            }
        )
    if not per_image and not args.strict_benchmark:
        raise ValueError("Pixel evaluation scope is empty")
    pixel_f1 = float(np.mean([row["pixel_f1"] for row in per_image])) if per_image else None
    iou = float(np.mean([row["iou"] for row in per_image])) if per_image else None
    report = {
        "metric_protocol": {
            "image_f1": (
                "not_computed"
                if measured_image is None
                else "harmonic_mean(sensitivity,specificity)"
            ),
            "pixel_aggregation": "macro_per_image",
            "pixel_scope": args.pixel_scope,
            "mask_foreground": "nonzero",
        },
        "image_f1": measured_image.paper_f1 if measured_image is not None else None,
        "image_auc": finite_or_none(measured_image.auc) if measured_image is not None else None,
        "positive_class_f1_diagnostic": (
            measured_image.positive_class_f1 if measured_image is not None else None
        ),
        "pixel_f1": pixel_f1,
        "iou": iou,
        "c_f1": combined_f1(measured_image.paper_f1, pixel_f1) if measured_image and pixel_f1 is not None else None,
        "image_metrics_note": (
            "Skipped explicitly; a fake-only dataset cannot measure specificity, I-F1, or AUC."
            if measured_image is None
            else None
        ),
        "samples": len(per_image),
    }
    if args.strict_benchmark:
        report.update({
            "image_samples": len(rows) if diagnostic_image else 0,
            "sensitivity_diagnostic": diagnostic_image.sensitivity if diagnostic_image and any(row.label for row in rows) else None,
            "specificity_diagnostic": diagnostic_image.specificity if diagnostic_image and any(not row.label for row in rows) else None,
            "positive_class_f1_diagnostic": diagnostic_image.positive_class_f1 if diagnostic_image and any(row.label for row in rows) else None,
            "pixel_metrics_note": "No eligible GT-labelled samples" if not per_image else None,
        })
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (args.output_dir / "per_image.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("sample_id", "pixel_f1", "iou", "tp", "tn", "fp", "fn"))
        writer.writeheader()
        writer.writerows(per_image)
    if args.report_provenance:
        write_evaluation_provenance(args, ground_truth_hashes)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
