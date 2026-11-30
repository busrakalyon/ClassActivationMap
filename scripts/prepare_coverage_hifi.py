from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Callable
from uuid import uuid4

import numpy as np
from PIL import Image, ImageDraw

from edge_finer_research.data.manifest import ManifestRow, sha256_file, write_manifest


DATASET = "coverage_hifi_test"
TIFF_SUFFIXES = {".tif", ".tiff"}


def tiff_inventory(directory: Path) -> dict[str, Path]:
    entries = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in TIFF_SUFFIXES:
            continue
        stem = path.stem.casefold()
        if stem in entries:
            raise ValueError(f"Duplicate TIFF stem: {entries[stem]} and {path}")
        entries[stem] = path
    return entries


def find_pairs(root: Path, expected_count: int) -> list[tuple[str, Path, Path, dict[str, Path]]]:
    if expected_count < 2 or expected_count % 2:
        raise ValueError("Expected count must be positive and even")
    image_index = tiff_inventory(root / "image")
    files_by_name = {path.name.casefold(): path for path in image_index.values()}
    fake_names = set()
    for line in (root / "fake.txt").read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        name = line.strip().replace("\\", "/").rsplit("/", 1)[-1].casefold()
        if name in fake_names:
            raise ValueError(f"Duplicate fake.txt entry: {name}")
        if name not in files_by_name:
            raise ValueError(f"Missing image referenced by fake.txt: {name}")
        fake_names.add(name)
    if len(image_index) != expected_count or len(fake_names) != expected_count // 2:
        raise ValueError(f"Expected {expected_count} TIFFs and {expected_count // 2} fakes; "
                         f"found {len(image_index)} TIFFs and {len(fake_names)} fakes")

    roles_by_id: dict[str, dict[str, Path]] = {}
    for stem, path in tiff_inventory(root / "mask").items():
        match = re.fullmatch(r"(\d+)[_-]?([a-z][a-z_-]*)", stem)
        if not match:
            raise ValueError(f"Unrecognized mask filename: {path.name}")
        pair_id, role = match.groups()
        roles = roles_by_id.setdefault(pair_id, {})
        if role in roles:
            raise ValueError(f"Duplicate mask role {role} for pair {pair_id}")
        roles[role] = path

    pairs = []
    used_images = set()
    for name in sorted(fake_names):
        fake = files_by_name[name]
        match = re.fullmatch(r"(\d+)t", fake.stem.casefold())
        if not match:
            raise ValueError(f"Unknown HiFi tampered image format in fake.txt: {fake.name}")
        pair_id = match.group(1)
        authentic = image_index.get(pair_id)
        if authentic is None or authentic.name.casefold() in fake_names:
            raise ValueError(f"Missing valid authentic TIFF for {fake.name}")
        masks = roles_by_id.pop(pair_id, {})
        if "forged" not in masks or len(masks) != 3:
            raise ValueError(f"Expected forged GT and two auxiliary masks for {fake.name}; "
                             f"found {sorted(masks)}")
        pairs.append((pair_id, authentic, fake, masks))
        used_images.update((authentic, fake))
    if len(used_images) != expected_count or roles_by_id:
        raise ValueError(f"Unmatched files: images={sorted(set(image_index.values()) - used_images)}, "
                         f"mask group IDs={sorted(roles_by_id)}")
    if len({int(pair[0]) for pair in pairs}) != len(pairs):
        raise ValueError("Duplicate numeric pair ID")
    return sorted(pairs, key=lambda pair: int(pair[0]))


def read_tiff(path: Path, mode: str) -> tuple[np.ndarray, str]:
    with Image.open(path) as source:
        if source.format != "TIFF" or source.n_frames != 1:
            raise ValueError(f"Expected single-frame TIFF: {path}")
        return np.asarray(source.convert(mode)), source.mode


def inspect_masks(
    paths: dict[str, Path], authentic: np.ndarray, fake: np.ndarray
) -> tuple[np.ndarray, dict, np.ndarray]:
    if authentic.shape != fake.shape:
        raise ValueError(f"Authentic/tampered image size mismatch for {paths['forged']}")
    details = {}
    gt = None
    for role, path in sorted(paths.items()):
        values, mode = read_tiff(path, "L")
        if values.shape != fake.shape[:2]:
            raise ValueError(f"Mask/image size mismatch: {path} ({values.shape} vs {fake.shape[:2]})")
        foreground = values >= 128
        details[role] = {
            "file": path.name, "mode": mode, "sha256": sha256_file(path),
            "grayscale_values": np.unique(values).tolist(),
            "foreground_fraction_at_128": float(foreground.mean()),
        }
        if role == "forged":
            gt = foreground
    if gt is None or not gt.any() or gt.all():
        raise ValueError(f"Expected foreground and background in forged mask: {paths['forged']}")

    delta = np.abs(fake.astype(np.int16) - authentic).max(axis=2)
    inside, outside = float(delta[gt].mean()), float(delta[~gt].mean())
    details["forged"]["mean_rgb_change_in_foreground"] = inside
    details["forged"]["mean_rgb_change_in_background"] = outside
    details["forged"]["polarity_supported"] = inside > outside
    return gt, details, delta


def publish(path: Path, write: Callable[[Path], object]) -> None:
    """Publish complete bytes exclusively, allowing retries of identical outputs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        write(temporary)
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != temporary.read_bytes():
                raise FileExistsError(f"Existing output differs; retained: {path}") from None
    finally:
        temporary.unlink(missing_ok=True)


def publish_png(path: Path, source: Image.Image) -> None:
    publish(path, lambda temporary: source.save(temporary, format="PNG"))


def preview(authentic: np.ndarray, fake: np.ndarray, mask: np.ndarray, delta: np.ndarray) -> Image.Image:
    height, width = mask.shape
    overlay = fake.copy()
    overlay[mask] = ((fake[mask].astype(np.uint16) + [255, 0, 0]) // 2).astype(np.uint8)
    canvas = Image.new("RGB", (5 * width, height + 20), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (title, values) in enumerate(zip(
        ("Authentic (empty GT)", "Tampered", "Forged GT", "GT overlay", "RGB change (0-255)"),
        (authentic, fake, mask.astype(np.uint8) * 255, overlay, delta.astype(np.uint8)),
        strict=True,
    )):
        canvas.paste(Image.fromarray(values).convert("RGB"), (index * width, 20))
        draw.text((index * width + 2, 2), title, fill="black")
    return canvas


def prepare(root: Path, mask_root: Path, manifest: Path, metadata: Path, expected_count: int) -> dict:
    root = root.resolve()
    if any(path.resolve().is_relative_to(root) for path in (mask_root, manifest, metadata)):
        raise ValueError("Derived outputs must be outside the source dataset")
    pairs = find_pairs(root, expected_count)
    revision = "hifi_fake_list_sha256_" + sha256_file(root / "fake.txt")
    preview_root = metadata.with_name(f"{metadata.stem}_previews")
    preview_indices = set(np.linspace(0, len(pairs) - 1, min(12, len(pairs)), dtype=int))
    seen_pixels = set()
    prepared = []
    reports = []
    ambiguous = []
    for idx, (pair_id, authentic, fake, paths) in enumerate(pairs):
        original_pixels, _ = read_tiff(authentic, "RGB")
        fake_pixels, _ = read_tiff(fake, "RGB")
        gt, details, delta = inspect_masks(paths, original_pixels, fake_pixels)
        supported = details["forged"]["polarity_supported"]
        if not supported:
            ambiguous.append(pair_id)
        if idx in preview_indices or not supported:
            publish_png(preview_root / f"pair_{pair_id}.png", preview(original_pixels, fake_pixels, gt, delta))
        reports.append({"pair_id": pair_id, "authentic": authentic.name, "tampered": fake.name,
                        "width": gt.shape[1], "height": gt.shape[0], "mask_roles": details})
        for label, path, pixels in ((0, authentic, original_pixels), (1, fake, fake_pixels)):
            digest = hashlib.sha256(str(pixels.shape).encode("ascii"))
            digest.update(pixels.tobytes())
            pixel_key = digest.hexdigest()
            if pixel_key in seen_pixels:
                raise ValueError(f"Duplicate decoded RGB pixels: {path}")
            seen_pixels.add(pixel_key)
            prepared.append((label, path, pair_id, gt if label else np.zeros_like(gt)))

    if ambiguous:
        raise ValueError(f"Forged mask polarity ambiguous or inverted for pairs {ambiguous}. "
                         f"Inspect {preview_root}; no manifest was published by this run.")

    rows = []
    for label, path, pair_id, mask in prepared:
        sample_id = f"{DATASET}__{path.stem.casefold()}"
        mask_name = f"{sample_id}.png"
        derived = mask_root / mask_name
        publish_png(derived, Image.fromarray(mask.astype(np.uint8) * 255))
        rows.append(ManifestRow(
            sample_id=sample_id, dataset=DATASET, split="test", group_id=f"{DATASET}__pair_{pair_id}",
            image_relpath=path.relative_to(root).as_posix(), mask_relpath=mask_name, label=label,
            manipulation_type="copy_move" if label else "authentic", source_ids=pair_id,
            image_sha256=sha256_file(path), mask_sha256=sha256_file(derived),
            width=mask.shape[1], height=mask.shape[0], source_revision=revision,
        ))

    report = {
        "dataset": DATASET, "rows": len(rows), "split_counts": {"test": len(rows)},
        "label_counts": {"0": len(pairs), "1": len(pairs)},
        "dataset_root": str(root), "mask_root": str(mask_root.resolve()),
        "source_revision": revision, "selected_role": "forged",
        "source": "HiFi-IFDL evaluation archive",
        "official_release_byte_equivalence": "not_verified",
        "edgecam_exact_mask_files": "not_specified_in_paper",
        "mask_conversion": "native size; PIL L >= 128 -> 255; authentic -> 0",
        "polarity_check": "mean max-channel absolute authentic/tampered RGB change must be larger inside GT",
        "preview_dir": str(preview_root.resolve()), "preview_count": len(preview_indices),
        "pairs": reports,
    }
    publish(manifest, lambda temporary: write_manifest(rows, temporary))
    publish(metadata, lambda temporary: temporary.write_bytes(
        (json.dumps(report, indent=2) + "\n").encode("utf-8")
    ))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and prepare HiFi-IFDL COVERAGE")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-mask-root", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--metadata-output", type=Path, required=True)
    parser.add_argument("--expected-count", type=int, default=200)
    args = parser.parse_args()
    report = prepare(args.dataset_root, args.output_mask_root, args.output_manifest,
                     args.metadata_output, args.expected_count)
    print(json.dumps({key: value for key, value in report.items() if key != "pairs"}, indent=2))


if __name__ == "__main__":
    main()
