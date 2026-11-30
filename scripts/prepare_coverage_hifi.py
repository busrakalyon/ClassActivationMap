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
MASK_ROLES = ("copy", "forged", "paste")
CORRECTED_PAIR_IDS = ("41", "48", "55", "56", "57", "58", "59", "61", "95")
CORRECTION_DOC = "https://github.com/SunnyHaze/IML-Dataset-Corrections#23-coverage-dataset"
CORRECTION_DOWNLOAD = "https://drive.google.com/file/d/1kZWnj5oWjIOC4oOBRAkXjvmWohao7zrk/view"
PAIR_95_AUXILIARY_FILES = {"copy": "95copy.tif", "paste": "95paste.tif"}
PAIR_95_IMAGE_SHAPE_HW = (314, 579)
PAIR_95_AUXILIARY_SHAPE_HW = (314, 578)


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
        if set(masks) != set(MASK_ROLES):
            raise ValueError(f"Expected forged GT and copy/paste masks for {fake.name}; "
                             f"found {sorted(masks)}")
        pairs.append((pair_id, authentic, fake, masks))
        used_images.update((authentic, fake))
    if len(used_images) != expected_count or roles_by_id:
        raise ValueError(f"Unmatched files: images={sorted(set(image_index.values()) - used_images)}, "
                         f"mask group IDs={sorted(roles_by_id)}")
    if len({int(pair[0]) for pair in pairs}) != len(pairs):
        raise ValueError("Duplicate numeric pair ID")
    return sorted(pairs, key=lambda pair: int(pair[0]))


def find_overrides(root: Path, pair_ids: set[str]) -> dict[tuple[str, str], Path]:
    """Require the complete published TIFF set, including in a ZIP wrapper directory."""
    if not root.is_dir():
        raise FileNotFoundError(f"COVERAGE override directory not found: {root}")
    missing_pairs = set(CORRECTED_PAIR_IDS) - pair_ids
    if missing_pairs:
        raise ValueError(f"Correction set does not match the dataset; missing pairs: {sorted(missing_pairs)}")
    expected = {f"{pair_id}{role}.tif": (pair_id, role)
                for pair_id in CORRECTED_PAIR_IDS for role in MASK_ROLES}
    overrides: dict[tuple[str, str], Path] = {}
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in TIFF_SUFFIXES:
            continue
        if path.name not in expected or path.is_symlink() or not path.is_file():
            raise ValueError(f"Unexpected override TIFF: {path}")
        key = expected[path.name]
        if key in overrides:
            raise ValueError(f"Duplicate override TIFF: {path}")
        overrides[key] = path
    missing = [name for name, key in expected.items() if key not in overrides]
    if missing:
        raise ValueError(f"Missing published override TIFFs under {root}: {', '.join(missing)}")
    return overrides


def read_tiff(path: Path, mode: str) -> tuple[np.ndarray, str]:
    with Image.open(path) as source:
        if source.format != "TIFF" or source.n_frames != 1:
            raise ValueError(f"Expected single-frame TIFF: {path}")
        return np.asarray(source.convert(mode)), source.mode


def mask_details(
    path: Path, root: Path, values: np.ndarray, mode: str, expected: tuple[int, int]
) -> dict:
    return {
        "file": path.name,
        "relative_path": path.relative_to(root).as_posix(),
        "mode": mode,
        "sha256": sha256_file(path),
        "shape_hw": list(values.shape),
        "matches_image_resolution": values.shape == expected,
        "grayscale_values": np.unique(values).tolist(),
        "foreground_fraction_at_128": float((values >= 128).mean()),
    }


def inspect_masks(
    pair_id: str, paths: dict[str, Path], authentic: np.ndarray, fake: np.ndarray,
    *, root: Path, override_root: Path | None, overrides: dict[tuple[str, str], Path],
) -> tuple[np.ndarray, dict, np.ndarray]:
    if authentic.shape != fake.shape:
        raise ValueError(f"Authentic/tampered image size mismatch for {paths['forged']}")
    details = {}
    gt = None
    image_shape = fake.shape[:2]
    for role, path in sorted(paths.items()):
        raw_values, raw_mode = read_tiff(path, "L")
        raw = mask_details(path, root, raw_values, raw_mode, image_shape)
        correction = overrides.get((pair_id, role))
        if correction is None:
            values, selected, selected_path = raw_values, raw, path
        else:
            assert override_root is not None
            values, mode = read_tiff(correction, "L")
            selected = mask_details(correction, override_root, values, mode, image_shape)
            selected_path = correction
        # These two published overrides still lack one column in the tested HiFi archive.
        size_exception = (
            pair_id == "95"
            and correction is not None
            and correction.name == PAIR_95_AUXILIARY_FILES.get(role)
            and image_shape == PAIR_95_IMAGE_SHAPE_HW
            and values.shape == PAIR_95_AUXILIARY_SHAPE_HW
        )
        if not selected["matches_image_resolution"] and not size_exception:
            kind = "Mask" if correction is None else "Override mask"
            hint = (
                " Use the published corrections with --mask-override-root."
                if correction is None and pair_id in CORRECTED_PAIR_IDS else ""
            )
            raise ValueError(f"{kind}/image size mismatch: {selected_path} "
                             f"({values.shape} vs {image_shape}).{hint}")
        details[role] = {
            "raw": raw,
            "override": selected if correction is not None else None,
            "used_source": "published_override" if correction is not None else "hifi_raw",
            "used_for_pixel_evaluation": role == "forged",
            "documented_auxiliary_size_exception": size_exception,
        }
        if role == "forged":
            gt = values >= 128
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


def prepare(
    root: Path, mask_root: Path, manifest: Path, metadata: Path, expected_count: int,
    override_root: Path | None = None,
) -> dict:
    root = root.resolve()
    if override_root is not None:
        override_root = override_root.resolve()
        if override_root.is_relative_to(root) or root.is_relative_to(override_root):
            raise ValueError("Override directory must be separate from the source dataset")
    input_roots = [root] if override_root is None else [root, override_root]
    preview_root = metadata.with_name(f"{metadata.stem}_previews")
    corrected_preview_root = metadata.with_name(f"{metadata.stem}_corrected_previews")
    rejected_preview_root = metadata.with_name(f"{metadata.stem}_rejected_previews")
    if any(path.resolve().is_relative_to(base) for base in input_roots
           for path in (mask_root, manifest, metadata, preview_root,
                        corrected_preview_root, rejected_preview_root)):
        raise ValueError("Derived outputs must be outside the source and override directories")
    pairs = find_pairs(root, expected_count)
    overrides = find_overrides(override_root, {pair[0] for pair in pairs}) if override_root else {}
    fake_list_sha256 = sha256_file(root / "fake.txt")
    preview_indices = set(np.linspace(0, len(pairs) - 1, min(12, len(pairs)), dtype=int))
    seen_pixels = set()
    prepared = []
    reports = []
    ambiguous = []
    previews = {}
    correction_hashes = {}
    raw_resolution_mismatches = []
    raw_masks_checked = 0
    gt_dimension_valid = 0
    auxiliary_dimension_valid = 0
    auxiliary_size_exceptions = []
    for idx, (pair_id, authentic, fake, paths) in enumerate(pairs):
        original_pixels, _ = read_tiff(authentic, "RGB")
        fake_pixels, _ = read_tiff(fake, "RGB")
        gt, details, delta = inspect_masks(
            pair_id, paths, original_pixels, fake_pixels, root=root,
            override_root=override_root, overrides=overrides,
        )
        for role, item in details.items():
            raw_masks_checked += 1
            if not item["raw"]["matches_image_resolution"]:
                raw_resolution_mismatches.append(item["raw"]["relative_path"])
            correction = item["override"]
            if correction is not None:
                correction_hashes[correction["file"]] = correction["sha256"]
            selected = correction if correction is not None else item["raw"]
            if role == "forged":
                gt_dimension_valid += int(selected["matches_image_resolution"])
            elif selected["matches_image_resolution"]:
                auxiliary_dimension_valid += 1
            elif item["documented_auxiliary_size_exception"]:
                auxiliary_size_exceptions.append({
                    "pair_id": pair_id,
                    "role": role,
                    "file": selected["file"],
                    "relative_path": selected["relative_path"],
                    "sha256": selected["sha256"],
                    "source": "published_override",
                    "source_url": CORRECTION_DOWNLOAD,
                    "mask_shape_hw": selected["shape_hw"],
                    "image_shape_hw": list(fake_pixels.shape[:2]),
                    "matches_image_resolution": selected["matches_image_resolution"],
                    "used_for_pixel_evaluation": False,
                })
        authentic_hash, fake_hash = sha256_file(authentic), sha256_file(fake)
        supported = details["forged"]["polarity_supported"]
        if not supported:
            ambiguous.append(pair_id)
            gt_file = details["forged"]["override"] or details["forged"]["raw"]
            fingerprint = hashlib.sha256(
                (authentic_hash + fake_hash + gt_file["sha256"]).encode("ascii")
            ).hexdigest()[:16]
            publish_png(rejected_preview_root / f"pair_{pair_id}_{fingerprint}.png",
                        preview(original_pixels, fake_pixels, gt, delta))
        else:
            destinations = []
            if idx in preview_indices:
                destinations.append(preview_root)
            if (pair_id, "forged") in overrides:
                destinations.append(corrected_preview_root)
            if destinations:
                panel = preview(original_pixels, fake_pixels, gt, delta)
                for destination in destinations:
                    previews[destination / f"pair_{pair_id}.png"] = panel
        reports.append({"pair_id": pair_id, "authentic": authentic.name, "tampered": fake.name,
                        "images": [
                            {"relative_path": authentic.relative_to(root).as_posix(),
                             "sha256": authentic_hash, "label": 0, "shape_hw": list(gt.shape)},
                            {"relative_path": fake.relative_to(root).as_posix(),
                             "sha256": fake_hash, "label": 1, "shape_hw": list(gt.shape)},
                        ],
                        "width": gt.shape[1], "height": gt.shape[0], "mask_roles": details})
        for label, path, pixels, file_hash in (
            (0, authentic, original_pixels, authentic_hash), (1, fake, fake_pixels, fake_hash),
        ):
            digest = hashlib.sha256(str(pixels.shape).encode("ascii"))
            digest.update(pixels.tobytes())
            pixel_key = digest.hexdigest()
            if pixel_key in seen_pixels:
                raise ValueError(f"Duplicate decoded RGB pixels: {path}")
            seen_pixels.add(pixel_key)
            prepared.append((label, path, pair_id, gt if label else np.zeros_like(gt), file_hash))

    if ambiguous:
        raise ValueError(f"Forged mask polarity ambiguous or inverted for pairs {ambiguous}. "
                         f"Inspect {rejected_preview_root}; no manifest was published by this run.")

    revision = "hifi_fake_list_sha256_" + fake_list_sha256
    corrections_digest = None
    if overrides:
        corrections_digest = hashlib.sha256(
            json.dumps(correction_hashes, sort_keys=True).encode("ascii")
        ).hexdigest()
        revision += "_revised_masks_sha256_" + corrections_digest
    rows = []
    for label, path, pair_id, mask, file_hash in prepared:
        sample_id = f"{DATASET}__{path.stem.casefold()}"
        mask_name = f"{sample_id}.png"
        derived = mask_root / mask_name
        publish_png(derived, Image.fromarray(mask.astype(np.uint8) * 255))
        rows.append(ManifestRow(
            sample_id=sample_id, dataset=DATASET, split="test", group_id=f"{DATASET}__pair_{pair_id}",
            image_relpath=path.relative_to(root).as_posix(), mask_relpath=mask_name, label=label,
            manipulation_type="copy_move" if label else "authentic", source_ids=pair_id,
            image_sha256=file_hash, mask_sha256=sha256_file(derived),
            width=mask.shape[1], height=mask.shape[0], source_revision=revision,
        ))

    for path, panel in previews.items():
        publish_png(path, panel)
    publish(manifest, lambda temporary: write_manifest(rows, temporary))
    report = {
        "dataset": DATASET, "rows": len(rows), "split_counts": {"test": len(rows)},
        "label_counts": {"0": len(pairs), "1": len(pairs)},
        "dataset_root": str(root), "mask_root": str(mask_root.resolve()),
        "manifest_sha256": sha256_file(manifest),
        "source_revision": revision, "selected_role": "forged",
        "source": "HiFi-IFDL evaluation archive",
        "raw_source_url": "https://github.com/CHELSEA234/HiFi_IFDL#usage-on-manipulation-localization-eg-columbia-coverage-casia-nist16-and-imd2020",
        "fake_list_sha256": fake_list_sha256,
        "images_resolution_checked": len(rows),
        "raw_masks_resolution_checked": raw_masks_checked,
        "effective_masks_resolution_checked": (
            gt_dimension_valid + auxiliary_dimension_valid + len(auxiliary_size_exceptions)
        ),
        "ground_truth_masks_dimension_valid": gt_dimension_valid,
        "auxiliary_masks_dimension_valid": auxiliary_dimension_valid,
        "documented_auxiliary_size_exceptions": len(auxiliary_size_exceptions),
        "exception_files": [item["file"] for item in auxiliary_size_exceptions],
        "auxiliary_size_exceptions": auxiliary_size_exceptions,
        "raw_mask_resolution_mismatches": raw_resolution_mismatches,
        "mask_override_count": len(overrides),
        "mask_override": {
            "root": str(override_root), "documentation_url": CORRECTION_DOC,
            "download_url": CORRECTION_DOWNLOAD, "pair_ids": list(CORRECTED_PAIR_IDS),
            "sha256_by_filename": correction_hashes, "index_sha256": corrections_digest,
            "corrected_preview_dir": str(corrected_preview_root.resolve()),
            "corrected_preview_count": len(CORRECTED_PAIR_IDS),
        } if overrides else None,
        "official_release_byte_equivalence": "not_verified",
        "edgecam_exact_mask_files": "not_specified_in_paper",
        "mask_conversion": "native size; PIL L >= 128 -> 255; authentic -> 0",
        "polarity_check": "mean max-channel absolute authentic/tampered RGB change must be larger inside GT",
        "preview_dir": str(preview_root.resolve()), "preview_count": len(preview_indices),
        "pairs": reports,
    }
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
    parser.add_argument("--mask-override-root", type=Path,
                        help="Separate directory containing all 27 published COVERAGE corrections")
    args = parser.parse_args()
    report = prepare(args.dataset_root, args.output_mask_root, args.output_manifest,
                     args.metadata_output, args.expected_count, args.mask_override_root)
    print(json.dumps({key: value for key, value in report.items() if key != "pairs"}, indent=2))


if __name__ == "__main__":
    main()
