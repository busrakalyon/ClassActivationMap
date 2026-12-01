from __future__ import annotations

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path

from PIL import Image

from edge_finer_research.data.benchmarks import files_by_name, under
from edge_finer_research.data.casia_mask_review import (
    DIAGNOSTICS_FILE, IMAGE_NAME, MASK_PATH, PREVIEW_FILE, REFERENCE_IMAGE_SHA256, REFERENCE_IMAGE_URL, REVIEW_FILE, SIZE,
    copy_mask_view, create_overlay, diagnose_mask,
)
from edge_finer_research.data.manifest import read_manifest, sha256_file
from edge_finer_research.reporting.provenance import atomic_json


def preview(args) -> None:
    matches = [row for row in read_manifest(args.manifest) if Path(row.image_relpath).name == IMAGE_NAME]
    if len(matches) != 1 or (matches[0].split, matches[0].label) != ("test", 1):
        raise ValueError(f"Expected exactly one tampered test manifest row for {IMAGE_NAME}")
    row = matches[0]
    source_mask = under(args.mask_root, MASK_PATH)
    if row.mask_relpath and Path(row.mask_relpath).name != MASK_PATH.name:
        raise ValueError("Manifest names a different 0369 ground truth")
    source_image = under(args.image_root, row.image_relpath)
    image_bytes = source_image.read_bytes()
    image_sha = hashlib.sha256(image_bytes).hexdigest()
    if (row.image_sha256 and row.image_sha256.lower() != image_sha) or (row.width, row.height) != SIZE:
        raise ValueError("0369 image provenance differs from the manifest")
    diagnostics, gray, binary = diagnose_mask(source_mask)
    if row.mask_sha256 and row.mask_sha256.lower() != diagnostics["original_mask_sha256"]:
        raise ValueError("0369 original mask SHA256 differs from the manifest")
    with Image.open(BytesIO(image_bytes)) as source:
        if source.size != SIZE:
            raise ValueError(f"0369 image must have native dimensions {SIZE}")
        panel = create_overlay(source.convert("RGB"), gray, binary, diagnostics["intermediate_pixels"])
    output = args.output_dir.resolve()
    if any(output.is_relative_to(root.resolve()) for root in (args.image_root, args.mask_root)):
        raise ValueError("Preview output must be outside the original data roots")
    output.mkdir(parents=True, exist_ok=False)
    path = output / PREVIEW_FILE
    panel.save(path, format="PNG")
    atomic_json(output / DIAGNOSTICS_FILE, {
        **diagnostics, "schema_version": 1, "sample_id": row.sample_id, "image_sha256": image_sha,
        "reference_image_sha256": REFERENCE_IMAGE_SHA256, "reference_image_source": REFERENCE_IMAGE_URL,
        "image_matches_reviewed_reference": image_sha == REFERENCE_IMAGE_SHA256,
        "image_root": str(args.image_root.resolve()), "image_relpath": row.image_relpath,
        "original_mask_root": str(args.mask_root.resolve()),
        "preview_path": str(path), "preview_sha256": sha256_file(path),
        "visual_review": "pending",
    })
    print(path)


def approve(args) -> None:
    data_path = args.preview_dir / DIAGNOSTICS_FILE
    review = json.loads(data_path.read_text(encoding="utf-8"))
    preview_path = args.preview_dir / PREVIEW_FILE
    if (review.get("schema_version"), review.get("visual_review"), review.get("preview_sha256")) != (
        1, "pending", sha256_file(preview_path)
    ):
        raise ValueError("0369 preview checksum or review status differs")
    image_root, original_root = Path(review["image_root"]), Path(review["original_mask_root"])
    source_image = under(image_root, review["image_relpath"])
    image_sha = sha256_file(source_image)
    if source_image.name != IMAGE_NAME or image_sha != review.get("image_sha256"):
        raise ValueError("0369 image changed since preview")
    matches_reference = image_sha == REFERENCE_IMAGE_SHA256
    if not matches_reference and not args.confirm_alignment_and_polarity:
        raise ValueError("View the preview and explicitly confirm alignment and foreground polarity")
    diagnostics, _, binary = diagnose_mask(under(original_root, MASK_PATH))
    if any(review.get(key) != value for key, value in diagnostics.items()):
        raise ValueError("0369 mask changed since preview")
    view = args.output_mask_root.resolve()
    if view.is_relative_to(image_root.resolve()):
        raise ValueError("Mask view must be outside the original image root")
    files = [path for paths in files_by_name(original_root).values() for path in paths]
    derived = copy_mask_view(original_root, view, files, binary)
    receipt_path = view / REVIEW_FILE
    atomic_json(receipt_path, {
        **review, "visual_review": "alignment_and_foreground_polarity_confirmed",
        "visual_review_basis": "verified_archive_image" if matches_reference else "confirmed_local_overlay",
        "preview_path": str(preview_path.resolve()), "diagnostics_sha256": sha256_file(data_path),
        "reviewed_mask_root": str(view), "derived_mask_sha256": sha256_file(derived),
    })
    print(receipt_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=f"Review the published CASIAv1 {MASK_PATH.name} mask")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("preview")
    for filename in ("manifest", "image-root", "mask-root", "output-dir"):
        inspect.add_argument(f"--{filename}", type=Path, required=True)
    accept = commands.add_parser("approve")
    accept.add_argument("--preview-dir", type=Path, required=True)
    accept.add_argument("--output-mask-root", type=Path, required=True)
    accept.add_argument("--confirm-alignment-and-polarity", action="store_true")
    args = parser.parse_args()
    if args.command == "preview":
        preview(args)
    else:
        approve(args)


if __name__ == "__main__":
    main()
