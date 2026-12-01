"""Read-only benchmark inventory and source-index reconciliation."""
from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath

from PIL import Image

from .casia_mask_review import IMAGE_NAME as REVIEW_IMAGE_NAME, MASK_PATH as REVIEW_MASK_PATH, load_mask_review
from .manifest import ManifestRow, sha256_file
from .overlap import exact_cross_matches, fingerprint_image, perceptual_cross_matches, source_cross_matches

MVSS_REVISION = "cc2aed77a823723015f95e4a6a3e344f3ddb7ccc"
MVSS_BASE = f"https://raw.githubusercontent.com/dong03/MVSS-Net/{MVSS_REVISION}/data"
MVSS_INDEXES = {
    "CASIAv1.txt": "15e0d7616ee88abbbe26bdda9fcd9144a03f579aaac349c79d8218c03fc581f1",
    "CASIAv1plus.txt": "e2c7fcf43837881c0e3ccfb1759feaa41316697982b588230ca4df4bd17983b3",
}
KNOWN_EXTRA = "Sp_D_NRN_A_cha0011_sec0011_0542.jpg"
CASIA_TAGS = {"casia_v1_benchmark": "CASIAv1", "casia_v1plus_benchmark": "CASIAv1plus"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
SOURCES = {
    "casia_v1_benchmark": (800, 920, "https://github.com/namtpham/casia1groundtruth"),
    "casia_v1plus_benchmark": (800, 920, "https://github.com/dong03/MVSS-Net"),
    "columbia_full": (183, 180, "https://www.ee.columbia.edu/ln/dvmm/downloads/authsplcuncmp/"),
    "imd2020_real_life": (414, 2010, "https://staff.utia.cas.cz/novozada/db/"),
    "nist16_nc2016": (0, 564, "https://mfc.nist.gov/?datasets=openmfc"),
}


@dataclass(frozen=True)
class IndexItem:
    image: PurePosixPath
    mask: PurePosixPath | None
    category: int


def normalized_index_digest(content: str) -> str:
    normalized = "\n".join(line for line in content.splitlines() if line.strip()) + "\n"
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def index_path(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "\\" in value or ":" in value or len(path.parts) < 2:
        raise ValueError(f"Invalid index path: {value}")
    return path


def parse_mvss_index(content: str) -> list[IndexItem]:
    items = []
    for line in content.splitlines():
        if not line.strip():
            continue
        image, mask, category = line.split()
        item = IndexItem(index_path(image), None if mask == "None" else index_path(mask), int(category))
        if item.category not in (0, 1, 2) or (item.category == 0) != (item.mask is None):
            raise ValueError(f"Invalid MVSS category/mask pair: {line}")
        if item.image.parts[0] not in {"CASIAv1", "corel-1k"}:
            raise ValueError(f"Unexpected published source: {item.image}")
        if item.image.parts[0] == "corel-1k" and item.mask is not None:
            raise ValueError(f"Unexpected Corel mask: {item.image}")
        items.append(item)
    if len({item.image for item in items}) != len(items):
        raise ValueError("Duplicate published image path")
    return items


def load_mvss_index(path: Path, name: str) -> tuple[list[IndexItem], dict]:
    content = path.read_bytes().decode("utf-8")
    digest = normalized_index_digest(content)
    if digest != MVSS_INDEXES[name]:
        raise ValueError(f"MVSS index checksum mismatch for {path}. Obtain {MVSS_BASE}/{name}")
    return parse_mvss_index(content), {
        "path": str(path.resolve()), "url": f"{MVSS_BASE}/{name}",
        "sha256": sha256_file(path), "normalized_text_sha256": digest,
    }


def reconcile_indexes(original: list[IndexItem], plus: list[IndexItem], *, replacements: int = 782) -> None:
    def fake_pairs(items):
        return {(item.image.name, item.mask.name) for item in items if item.mask is not None}

    authentic = {item.image for item in original if item.mask is None}
    retained = {item.image for item in plus if item.mask is None and item.image.parts[0] == "CASIAv1"}
    corel = [item for item in plus if item.image.parts[0] == "corel-1k"]
    if (fake_pairs(original) != fake_pairs(plus) or not retained <= authentic
            or len(authentic - retained) != replacements or len(corel) != replacements):
        raise ValueError("Published CASIAv1plus replacement or fake image/mask set differs from CASIAv1")


def under(root: Path, name: str | PurePosixPath) -> Path:
    rel = Path(name)
    if rel.is_absolute() or rel.drive or ".." in rel.parts:
        raise ValueError(f"Expected a relative path under {root}: {name}")
    path = (root / rel).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes its source root: {path}")
    return path


def inspect_image(path: Path) -> tuple[tuple[int, int], str]:
    with Image.open(path) as image:
        image.load()
        return image.size, sha256_file(path)


def inspect_mask(path: Path, size: tuple[int, int]) -> str:
    with Image.open(path) as image:
        image.load()
        if image.size != size:
            raise ValueError(f"Mask/image size mismatch: {image.size} vs {size}")
        gray = image.convert("L")
        histogram = gray.histogram()
        if gray.getextrema() not in {(0, 1), (0, 255)} or sum(value > 0 for value in histogram) != 2:
            raise ValueError("Expected reviewed binary foreground and background in mask")
        return sha256_file(path)


def files_by_name(root: Path) -> dict[str, list[Path]]:
    indexed: dict[str, list[Path]] = {}
    if not root.is_dir():
        raise FileNotFoundError(root)
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            indexed.setdefault(path.name, []).append(path)
    return indexed


def build_casia(original_index: list[IndexItem], existing: list[ManifestRow], image_root: Path, mask_root: Path,
                *, allow_pixel_exclusions: bool, reviewed_mask_view: Path | None = None) -> tuple[list[ManifestRow], dict]:
    records = {}
    for row in existing:
        name = Path(row.image_relpath).name
        if row.split != "test" or name in records:
            raise ValueError(f"CASIAv1 source manifest has a duplicate image or non-test row: {name}")
        records[name] = row
    image_files, mask_files = files_by_name(image_root), files_by_name(mask_root)
    review = load_mask_review(reviewed_mask_view, mask_root) if reviewed_mask_view is not None else None
    applied_review = None
    rows, errors, pixel_exclusions = [], [], []
    for item in original_index:
        name = item.image.name
        row = records.get(name)
        label = int(item.mask is not None)
        try:
            if row is None or row.label != label:
                raise ValueError("Missing from source manifest or label differs from the released index")
            image = under(image_root, row.image_relpath)
            size, image_sha = inspect_image(image)
            if (row.image_sha256 and row.image_sha256.lower() != image_sha) or (row.width, row.height) != size:
                raise ValueError("Image hash or dimensions differ from the source manifest")
        except (OSError, ValueError) as error:
            errors.append({"image": name, "stage": "image", "reason": str(error)})
            continue
        mask_relpath, mask_sha = "", ""
        if item.mask is not None:
            try:
                candidates = mask_files.get(item.mask.name, [])
                if len(candidates) != 1:
                    raise ValueError(f"Expected one published mask named {item.mask.name}, found {len(candidates)}")
                candidate = candidates[0].relative_to(mask_root).as_posix()
                if row.mask_relpath and Path(row.mask_relpath).name != item.mask.name:
                    raise ValueError(f"Source manifest mask disagrees with released index: {row.mask_relpath}")
                source = under(mask_root, candidate)
                if review is not None and name == REVIEW_IMAGE_NAME:
                    if (candidate != REVIEW_MASK_PATH.as_posix() or row.sample_id != review["sample_id"]
                            or image_sha != review["image_sha256"]):
                        raise ValueError("0369 approved mask belongs to a different image or manifest row")
                    source_sha = review["original_mask_sha256"]
                else:
                    source_sha = inspect_mask(source, size)
                if row.mask_sha256 and row.mask_sha256.lower() != source_sha:
                    raise ValueError("Mask hash differs from the source manifest")
                mask_sha = source_sha
                if reviewed_mask_view is not None:
                    mask_sha = inspect_mask(under(reviewed_mask_view, candidate), size)
                    if name == REVIEW_IMAGE_NAME:
                        if mask_sha != review["derived_mask_sha256"]:
                            raise ValueError("0369 output differs from the reviewed mask hash")
                        applied_review = review
                    elif mask_sha != source_sha:
                        raise ValueError("Non-0369 mask differs from its original bytes")
                mask_relpath = candidate
            except (OSError, ValueError) as error:
                issue = {"image": name, "expected_mask": item.mask.name, "stage": "pixel", "reason": str(error)}
                pixel_exclusions.append(issue)
                mask_sha = ""
                if not allow_pixel_exclusions or item.mask.name == REVIEW_MASK_PATH.name:
                    errors.append(issue)
        rows.append(replace(row, dataset="casia_v1_benchmark", image_sha256=image_sha,
                            mask_relpath=mask_relpath, mask_sha256=mask_sha,
                            source_revision=f"CASIAv1-Pham-MVSS-{MVSS_REVISION[:12]}"))
    indexed_names = {item.image.name for item in original_index}
    unlisted = sorted((image_files.keys() | records.keys()) - indexed_names)
    excluded = [name for name in unlisted if name in records or name.startswith(("Au_", "Sp_", "Tp_"))]
    known = image_files.get(KNOWN_EXTRA, [])
    possible_masks = [path for name, paths in mask_files.items() if name.startswith(Path(KNOWN_EXTRA).stem)
                      for path in paths]
    details = {
        "errors": errors, "pixel_exclusions": pixel_exclusions, "outside_published_index": excluded,
        "scanned_image_files": sum(map(len, image_files.values())),
        "scanned_mask_files": sum(map(len, mask_files.values())),
        "known_extra": {"name": KNOWN_EXTRA, "present_in_image_root": bool(known),
                        "in_input_manifest": KNOWN_EXTRA in records, "in_published_index": KNOWN_EXTRA in indexed_names,
                        "matching_mask_candidates": [str(path.relative_to(mask_root)) for path in possible_masks]},
    }
    if len({row.sample_id for row in rows}) != len(rows) or len({row.image_relpath for row in rows}) != len(rows):
        errors.append({"stage": "image", "reason": "Duplicate sample ID or image path"})
    if applied_review is not None:
        details["mask_preprocessing"] = [applied_review]
    elif reviewed_mask_view is not None:
        errors.append({"stage": "pixel", "reason": "The reviewed 0369 mask was not applied"})
    return rows, details


def build_plus(plus_index: list[IndexItem], original: list[ManifestRow], image_root: Path, corel_root: Path,
               common_root: Path) -> tuple[list[ManifestRow], list[dict]]:
    indexed = {Path(row.image_relpath).name: row for row in original}
    rows, missing = [], []
    for item in plus_index:
        if item.image.parts[0] == "CASIAv1":
            row = indexed[item.image.name]
            path = under(image_root, row.image_relpath).relative_to(common_root)
            rows.append(replace(row, dataset="casia_v1plus_benchmark", image_relpath=path.as_posix()))
            continue
        rel = PurePosixPath(*item.image.parts[1:])
        try:
            path = under(corel_root, rel)
            (width, height), image_sha = inspect_image(path)
            row_id = "casia_v1plus__corel__" + "__".join(rel.with_suffix("").parts)
            rows.append(ManifestRow(row_id, "casia_v1plus_benchmark", "test", row_id,
                                    path.relative_to(common_root).as_posix(), "", 0, image_sha256=image_sha,
                                    width=width, height=height, source_revision=f"Corel-MVSS-{MVSS_REVISION[:12]}"))
        except (OSError, ValueError) as error:
            missing.append({"image": item.image.as_posix(), "stage": "corel", "reason": str(error)})
    order = {row.sample_id: index for index, row in enumerate(original)}
    rows.sort(key=lambda row: order.get(row.sample_id, len(order)))
    return rows, missing


def inventory_counts(rows: list[ManifestRow]) -> dict:
    counts = Counter(row.label for row in rows)
    return {"images": len(rows), "authentic": counts[0], "fake": counts[1],
            "pixels": sum(row.label == 1 and bool(row.mask_relpath) for row in rows)}


def overlap_counts(left, right, *, distance: int = 8) -> dict:
    raw = exact_cross_matches(left, right, attribute="file_sha256")
    rgb = exact_cross_matches(left, right, attribute="rgb_sha256")
    exact = {(a.row.sample_id, b.row.sample_id) for a, b in [*raw, *rgb]}
    candidates = [(a, b) for a, b, _ in perceptual_cross_matches(left, right, max_distance=distance)
                  if (a.row.sample_id, b.row.sample_id) not in exact]
    sources = source_cross_matches(left, right)
    return {
        "exact_file_pairs": len(raw), "exact_rgb_pairs": len(rgb), "exact_union_pairs": len(exact),
        "phash_candidate_pairs_excluding_exact": len(candidates), "shared_casia_source_id_pairs": len(sources),
        "phash_max_distance": distance, "phash_status": "manual_review_required",
        "exact_right_images_by_label": {
            str(label): len({b.row.sample_id for _, b in [*raw, *rgb] if b.row.label == label}) for label in (0, 1)
        },
        "phash_candidate_right_images_by_label": {
            str(label): len({b.row.sample_id for _, b in candidates if b.row.label == label}) for label in (0, 1)
        },
    }


def fingerprints(rows: list[ManifestRow], root: Path):
    results = []
    for row in rows:
        under(root, row.image_relpath)
        item = fingerprint_image(row, root)
        if row.image_sha256 and row.image_sha256.lower() != item.file_sha256:
            raise ValueError(f"Image has changed since manifest creation: {row.sample_id}")
        results.append(item)
    return results
