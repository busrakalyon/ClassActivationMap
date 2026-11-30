from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from edge_finer_research.data.manifest import read_manifest, sha256_file, validate_manifest


def coverage_build_summary(path: Path, manifest: Path) -> dict:
    content = path.read_bytes()
    build = json.loads(content)
    if build["dataset"] != "coverage_hifi_test" or build["selected_role"] != "forged":
        raise ValueError("expected COVERAGE build report with forged ground truth")
    if build["manifest_sha256"] != sha256_file(manifest):
        raise ValueError("COVERAGE build report belongs to a different manifest SHA256")
    fields = (
        "selected_role", "images_resolution_checked", "raw_masks_resolution_checked",
        "effective_masks_resolution_checked", "ground_truth_masks_dimension_valid",
        "auxiliary_masks_dimension_valid", "documented_auxiliary_size_exceptions",
        "exception_files", "auxiliary_size_exceptions",
    )
    return {
        **{key: build[key] for key in fields},
        "coverage_build_sha256": hashlib.sha256(content).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--mask-root", type=Path, required=True)
    parser.add_argument("--verify-hashes", action="store_true")
    parser.add_argument("--require-binary-masks", action="store_true")
    parser.add_argument("--require-mixed-masks", action="store_true")
    parser.add_argument("--expected-rows", type=int)
    parser.add_argument("--expected-split")
    parser.add_argument("--expected-label", type=int, choices=(0, 1))
    parser.add_argument("--expected-label-counts", type=int, nargs=2,
                        metavar=("AUTHENTIC", "TAMPERED"))
    parser.add_argument("--require-label-masks", action="store_true",
                        help="Require decoded native-size images, unique paths, and empty real/mixed fake binary masks")
    parser.add_argument("--coverage-build-report", type=Path,
                        help="Include the source mask audit from the matching COVERAGE build report")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = read_manifest(args.manifest)
    issues = validate_manifest(
        rows,
        image_root=args.image_root,
        mask_root=args.mask_root,
        verify_hashes=args.verify_hashes,
    )
    pixel_values: collections.Counter[int] = collections.Counter()
    foreground_fractions: list[float] = []
    binary_mask_count = 0
    mixed_mask_count = 0
    empty_authentic_mask_count = 0
    mixed_tampered_mask_count = 0
    tampered_masks_dimension_valid = 0
    seen_images: set[Path] = set()
    seen_masks: set[Path] = set()

    def error(sample_id: str, message: str) -> None:
        issues.append({"level": "error", "sample_id": sample_id, "message": message})

    for row in rows:
        if args.require_label_masks:
            image_path = (args.image_root / row.image_relpath).resolve()
            if image_path in seen_images:
                error(row.sample_id, "duplicate image path")
            seen_images.add(image_path)
            try:
                with Image.open(image_path) as image:
                    image.load()
                    if image.size != (row.width, row.height):
                        error(row.sample_id, "decoded image/manifest size mismatch")
            except (OSError, ValueError) as exc:
                error(row.sample_id, f"cannot decode image: {exc}")
        if not row.mask_relpath:
            if args.require_label_masks:
                error(row.sample_id, "missing explicit mask")
            continue
        mask_path = (args.mask_root / row.mask_relpath).resolve()
        if args.require_label_masks and mask_path in seen_masks:
            error(row.sample_id, "duplicate mask path")
        seen_masks.add(mask_path)
        try:
            with Image.open(mask_path) as source:
                mask = np.asarray(source.convert("L"))
        except (OSError, ValueError) as exc:
            error(row.sample_id, f"cannot decode mask: {exc}")
            continue
        foreground_fractions.append(float(np.mean(mask > 0)))
        unique_values = set(int(value) for value in np.unique(mask))
        pixel_values.update(unique_values)
        is_binary = unique_values.issubset({0, 255})
        is_mixed = 0 in unique_values and 255 in unique_values
        is_empty = unique_values == {0}
        binary_mask_count += int(is_binary)
        mixed_mask_count += int(is_mixed)
        empty_authentic_mask_count += int(row.label == 0 and is_empty)
        mixed_tampered_mask_count += int(row.label == 1 and is_mixed and is_binary)
        dimensions_match = mask.shape == (row.height, row.width)
        tampered_masks_dimension_valid += int(row.label == 1 and dimensions_match)
        if not dimensions_match:
            issues.append(
                {
                    "level": "error",
                    "sample_id": row.sample_id,
                    "message": "mask/image size mismatch",
                }
            )
        if (args.require_binary_masks or args.require_label_masks) and not is_binary:
            issues.append(
                {
                    "level": "error",
                    "sample_id": row.sample_id,
                    "message": f"mask is not binary 0/255: {sorted(unique_values)}",
                }
            )
        if args.require_label_masks and row.label == 0 and not is_empty:
            error(row.sample_id, "authentic mask must be empty")
        if args.require_label_masks and row.label == 1 and not is_mixed:
            error(row.sample_id, "tampered mask must contain background and foreground")
        if (not args.require_label_masks or args.require_mixed_masks) and (
            not np.any(mask > 0) or np.all(mask > 0)
        ):
            issues.append(
                {
                    "level": "error" if args.require_mixed_masks else "warning",
                    "sample_id": row.sample_id,
                    "message": "empty or full mask",
                }
            )
    if args.expected_rows is not None and len(rows) != args.expected_rows:
        issues.append(
            {
                "level": "error",
                "sample_id": "__manifest__",
                "message": f"expected {args.expected_rows} rows, found {len(rows)}",
            }
        )
    if args.expected_split is not None and any(row.split != args.expected_split for row in rows):
        issues.append(
            {
                "level": "error",
                "sample_id": "__manifest__",
                "message": f"not every row has split={args.expected_split}",
            }
        )
    if args.expected_label is not None and any(row.label != args.expected_label for row in rows):
        issues.append(
            {
                "level": "error",
                "sample_id": "__manifest__",
                "message": f"not every row has label={args.expected_label}",
            }
        )
    labels = collections.Counter(row.label for row in rows)
    if args.expected_label_counts is not None and [
        labels[0], labels[1]
    ] != args.expected_label_counts:
        error("__manifest__", f"expected label counts {args.expected_label_counts}, "
                              f"found {[labels[0], labels[1]]}")
    coverage = {}
    if args.coverage_build_report is not None:
        try:
            coverage = coverage_build_summary(args.coverage_build_report, args.manifest)
            if coverage["ground_truth_masks_dimension_valid"] != tampered_masks_dimension_valid:
                error("__manifest__", "COVERAGE build and decoded forged GT dimension counts differ")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            error("__manifest__", f"Invalid COVERAGE build report: {exc}")
    serialized = [issue.__dict__ if hasattr(issue, "__dict__") else issue for issue in issues]
    error_count = sum(issue["level"] == "error" for issue in serialized)
    report = {
        "rows": len(rows),
        "split_counts": dict(collections.Counter(row.split for row in rows)),
        "label_counts": dict(collections.Counter(str(row.label) for row in rows)),
        "mask_unique_values_frequency": dict(sorted(pixel_values.items())),
        "mask_count": len(foreground_fractions),
        "binary_mask_count": binary_mask_count,
        "mixed_mask_count": mixed_mask_count,
        "empty_authentic_mask_count": empty_authentic_mask_count,
        "mixed_tampered_mask_count": mixed_tampered_mask_count,
        "mask_foreground_fraction_min": min(foreground_fractions, default=None),
        "mask_foreground_fraction_max": max(foreground_fractions, default=None),
        "error_count": error_count,
        "issues": serialized,
        **coverage,
    }
    if args.output is not None:
        if args.output.exists():
            raise FileExistsError(args.output)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if error_count:
        raise RuntimeError(f"Manifest audit found {error_count} errors")


if __name__ == "__main__":
    main()
