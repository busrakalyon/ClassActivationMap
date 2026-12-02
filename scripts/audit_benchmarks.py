from __future__ import annotations

import argparse
import csv
import os
from collections import Counter
from pathlib import Path

from edge_finer_research.data.benchmarks import (
    CASIA_TAGS, SOURCES, build_casia, build_plus, files_by_name, fingerprints,
    inspect_image, inspect_mask, inventory_counts, load_mvss_index, normalized_index_digest, overlap_counts,
    reconcile_indexes, under,
)
from edge_finer_research.data.manifest import read_manifest, sha256_file, write_manifest
from edge_finer_research.reporting.provenance import atomic_json


def inspect_reference_pairs(path: Path, rows, image_root: Path, mask_root: Path) -> dict:
    """Audit a reviewed release crosswalk, retaining native sizes and the original image identity."""
    expected = {row.image_relpath: row for row in rows if row.label == 1}
    seen, errors, original_digests = set(), [], set()
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not {"fake_relpath", "original_relpath", "mask_relpath"} <= set(reader.fieldnames or ()):
            raise ValueError("Reference CSV requires fake_relpath, original_relpath, mask_relpath")
        for item in reader:
            name = item["fake_relpath"]
            try:
                row = expected[name]
                if name in seen or row.mask_relpath != item["mask_relpath"]:
                    raise ValueError("Duplicate pair or reference mask differs from manifest")
                seen.add(name)
                original = under(image_root, item["original_relpath"])
                _, digest = inspect_image(original)
                if not item["original_relpath"] or digest == row.image_sha256:
                    raise ValueError("Original image is missing or is identical to the fake")
                if inspect_mask(under(mask_root, item["mask_relpath"]), (row.width, row.height)) != row.mask_sha256:
                    raise ValueError("Reference mask bytes differ from manifest")
                original_digests.add(digest)
            except (OSError, ValueError, KeyError, TypeError) as error:
                errors.append({"image": name, "reason": str(error)})
    return {"path": str(path.resolve()), "sha256": sha256_file(path), "reviewed_fakes": len(seen),
            "unique_original_bytes": len(original_digests), "missing_fake_references": sorted(expected.keys() - seen),
            "errors": errors}


def scan_external(args) -> dict:
    real, fake, source = SOURCES[args.dataset]
    result = {
        "dataset": args.dataset, "source": source, "expected": {"authentic": real, "fake": fake},
        "status": "source_review_required", "image_root": str(args.image_root), "mask_root": str(args.mask_root),
        "benchmark_ready": False,
    }
    for name, root in (("image", args.image_root), ("mask", args.mask_root)):
        if root is None or not root.is_dir():
            result[f"{name}_inventory"] = None
            continue
        paths = [path for entries in files_by_name(root).values() for path in entries]
        result[f"{name}_inventory"] = {
            "files": len(paths),
            "by_directory": dict(sorted(Counter(str(path.relative_to(root).parent) for path in paths).most_common(25))),
            "by_extension": dict(Counter(path.suffix.lower() for path in paths)),
        }
        if name == "image" and args.dataset == "columbia_full":
            result["official_columbia_directory_counts"] = {
                group: sum(group in path.relative_to(root).parts and path.suffix.lower() in {".tif", ".tiff", ".bmp"}
                           and "_edgemask" not in path.stem.lower() for path in paths)
                for group in ("4cam_auth", "4cam_splc")
            }
    messages = {
        "columbia_full": "Need official 183/180 images and independently verified region-mask provenance; edgemasks encode camera regions/boundaries.",
        "imd2020_real_life": "Need author release originals, pair index and ground truth; HiFi fake-only is insufficient. Check z14/00030_fake.jpg.",
        "nist16_nc2016": "Need authorized NC2016 Kickoff release, reference files and the published 564-probe subset; image AUC and I-F1 are undefined on that subset.",
    }
    result["required_review"] = messages[args.dataset]
    if args.reviewed_manifest:
        if args.image_root is None or args.mask_root is None or not args.reviewed_source:
            raise ValueError("A reviewed manifest requires both roots and --reviewed-source")
        rows = read_manifest(args.reviewed_manifest)
        counts, errors = inventory_counts(rows), []
        seen_ids, seen_paths = set(), set()
        for row in rows:
            try:
                path = under(args.image_root, row.image_relpath)
                if row.sample_id in seen_ids or path in seen_paths or row.split != "test" or row.label not in (0, 1):
                    raise ValueError("Duplicate record, unexpected split or label")
                seen_ids.add(row.sample_id)
                seen_paths.add(path)
                size, digest = inspect_image(path)
                if (size, digest) != ((row.width, row.height), row.image_sha256):
                    raise ValueError("Image size/hash differs from reviewed manifest")
                if row.label:
                    mask = under(args.mask_root, row.mask_relpath)
                    if "_edgemask" in mask.stem.lower() and args.dataset == "columbia_full":
                        raise ValueError("Original Columbia edgemask is not a binary region GT")
                    if inspect_mask(mask, size) != row.mask_sha256:
                        raise ValueError("Mask hash differs from reviewed manifest")
                elif row.mask_relpath or row.mask_sha256:
                    raise ValueError("Authentic sample must have no GT")
            except (ValueError, OSError) as error:
                errors.append({"sample_id": row.sample_id, "reason": str(error)})
        if (counts["authentic"], counts["fake"]) != (real, fake):
            errors.append({"reason": f"Expected {real} authentic and {fake} fake"})
        result["reviewed_manifest"] = {
            "path": str(args.reviewed_manifest.resolve()), "sha256": sha256_file(args.reviewed_manifest),
            "source_document": str(args.reviewed_source.resolve()),
            "source_document_sha256": sha256_file(args.reviewed_source), "counts": counts, "errors": errors,
            "file_audit_passed": not errors,
        }
        if getattr(args, "reference_pairs", None):
            result["reference_pairs"] = inspect_reference_pairs(
                args.reference_pairs, rows, args.image_root, args.mask_root,
            )
        if getattr(args, "confirm_source_provenance", False):
            blockers = []
            if errors:
                blockers.append("Reviewed manifest failed the native image and GT audit")
            if args.dataset == "columbia_full" and result.get("official_columbia_directory_counts") != {
                "4cam_auth": real, "4cam_splc": fake
            }:
                blockers.append("Original Columbia TIFF/BMP distribution counts differ")
            if args.dataset == "imd2020_real_life":
                pairs = result.get("reference_pairs") or {}
                if pairs.get("reviewed_fakes") != fake or pairs.get("errors") or pairs.get("missing_fake_references"):
                    blockers.append("A complete, reviewed IMD original/fake crosswalk is required")
            if args.dataset == "nist16_nc2016":
                index = getattr(args, "published_index", None)
                digest = "d710a195f73d8982824864f25e3a54cd46fcefc4ec6d173beb2a51880b241794"
                if not index or normalized_index_digest(index.read_text(encoding="utf-8")) != digest:
                    blockers.append("The pinned MVSS-Net 564-probe NIST16 index is required")
                else:
                    pairs = {(Path(img).name, Path(mask).name) for img, mask, _ in
                             (line.split() for line in index.read_text(encoding="utf-8").splitlines() if line.strip())}
                    if pairs != {(Path(row.image_relpath).name, Path(row.mask_relpath).name) for row in rows}:
                        blockers.append("NIST16 probe/GT names differ from the published subset")
                    result["published_index"] = {"path": str(index.resolve()), "normalized_sha256": digest}
            result["blockers"] = blockers
            if not blockers:
                result.update(status="verified", benchmark_ready=True, source_provenance_confirmed=True,
                              image_root=str(args.image_root.resolve()), mask_root=str(args.mask_root.resolve()))
    return result


def audit_casia(args) -> int:
    args.output_dir.mkdir(parents=True, exist_ok=False)
    common = {
        "schema_version": 1, "expected": {"authentic": 800, "fake": 920},
        "source_manifest": str(args.casia_manifest.resolve()),
        "source_manifest_sha256": sha256_file(args.casia_manifest),
        "ground_truth_source": SOURCES["casia_v1_benchmark"][2],
        "mask_root": str((args.reviewed_mask_view or args.mask_root).resolve()),
        "original_mask_root": str(args.mask_root.resolve()), "split": "test",
    }
    original_index, original_ref = load_mvss_index(args.v1_index, "CASIAv1.txt")
    v1, details = build_casia(original_index, read_manifest(args.casia_manifest), args.image_root,
                             args.mask_root, allow_pixel_exclusions=args.allow_pixel_exclusions,
                             reviewed_mask_view=args.reviewed_mask_view)
    sets = {"casia_v1_benchmark": (v1, args.image_root.resolve(), original_ref, details)}
    if args.corel_root is not None or args.plus_index is not None:
        if args.plus_index is None or args.corel_root is None or not args.corel_source:
            raise ValueError("Supply --plus-index, --corel-root and its recorded --corel-source for CASIAv1plus")
        plus_index, plus_ref = load_mvss_index(args.plus_index, "CASIAv1plus.txt")
        reconcile_indexes(original_index, plus_index)
        common_root = Path(os.path.commonpath([args.image_root.resolve(), args.corel_root.resolve()]))
        if details["errors"]:
            plus, errors = [], [{"reason": "Base CASIAv1 audit has errors"}]
        else:
            plus, errors = build_plus(plus_index, v1, args.image_root, args.corel_root, common_root)
        sets["casia_v1plus_benchmark"] = (plus, common_root, plus_ref, {
            **details, "errors": errors, "published_corel_replacements": 782,
            "corel_root": str(args.corel_root.resolve()), "corel_source": args.corel_source, "base_index": original_ref,
            "corel_provenance": "Exact published relative paths. MVSS-Net does not publish per-image checksums; local SHA256 recorded.",
        })
    training, previous, cross = None, None, None
    all_ready = True
    for tag, (rows, root, index_ref, info) in sets.items():
        counts = inventory_counts(rows)
        if (counts["authentic"], counts["fake"]) != (800, 920):
            info["errors"].append({"reason": "Expected 800 authentic and 920 tampered published samples"})
        if not counts["pixels"]:
            info["errors"].append({"reason": "No valid tampered GT masks"})
        manifest = args.output_dir / f"{tag}.csv"
        comparisons = None
        if not info["errors"]:
            if training is None:
                v2_rows = [r for r in read_manifest(args.casia_v2_manifest) if r.split in {"train", "val"}]
                if {r.split for r in v2_rows} != {"train", "val"}:
                    raise ValueError("CASIAv2 overlap audit requires both train and val")
                training = fingerprints(v2_rows, args.casia_v2_image_root)
            selected = fingerprints(rows, root)
            comparisons = {split: overlap_counts([r for r in training if r.row.split == split], selected)
                           for split in ("train", "val")}
            if previous is not None:
                cross = overlap_counts(previous, selected)
                corel = [item for item in selected if item.row.source_revision.startswith("Corel-MVSS-")]
                corel_checks = {"vs_casia_v1": overlap_counts(previous, corel),
                                "vs_casia_v2": overlap_counts(training, corel)}
                info["corel_overlap"] = corel_checks
                if any(item["exact_union_pairs"] for item in corel_checks.values()):
                    info["errors"].append({"reason": "Corel replacement bytes/RGB overlap CASIA files; review the distribution"})
            previous = selected
            if not info["errors"]:
                write_manifest(rows, manifest)
        if info["errors"]:
            all_ready = False
        label = "literature-comparable / overlap-known" if tag == "casia_v1_benchmark" else "MVSS-Net CASIAv1plus / overlap-audited"
        receipt = {
            **common, **info, "dataset": tag, "dataset_name": CASIA_TAGS[tag], "benchmark_label": label,
            "counts": counts, "error_count": len(info["errors"]), "image_root": str(root),
            "mask_status": "reviewed_binary_native", "pixel_scope": "valid_fake",
            "index": index_ref, "manifest": str(manifest.resolve()) if manifest.is_file() else None,
            "manifest_sha256": sha256_file(manifest) if manifest.is_file() else None,
            "casia_v2_manifest_sha256": sha256_file(args.casia_v2_manifest) if training is not None else None,
            "overlap_vs_casia_v2": comparisons,
            "overlap_vs_casia_v1": cross if tag == "casia_v1plus_benchmark" else None,
            "status": "verified" if not info["errors"] else "blocked",
        }
        atomic_json(args.output_dir / f"{tag}.json", receipt)
        print(tag, receipt["status"], counts, f"errors={receipt['error_count']}")
    return 0 if all_ready else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Inventory local benchmark data and audit published CASIA indexes")
    commands = parser.add_subparsers(dest="command", required=True)
    casia = commands.add_parser("casia")
    for name in ("image-root", "mask-root", "casia-manifest", "v1-index",
                 "casia-v2-manifest", "casia-v2-image-root", "output-dir"):
        casia.add_argument(f"--{name}", type=Path, required=True)
    casia.add_argument("--plus-index", type=Path)
    casia.add_argument("--corel-root", type=Path)
    casia.add_argument("--corel-source", help="Source URL or release identifier of the actual Corel files")
    casia.add_argument("--allow-pixel-exclusions", action="store_true")
    casia.add_argument("--reviewed-mask-view", type=Path, help="Approved 0369 view; --mask-root stays the Pham source")
    external = commands.add_parser("external")
    external.add_argument("--dataset", choices=tuple(name for name in SOURCES if name not in CASIA_TAGS), required=True)
    external.add_argument("--image-root", type=Path)
    external.add_argument("--mask-root", type=Path)
    external.add_argument("--reviewed-manifest", type=Path)
    external.add_argument("--reviewed-source", type=Path)
    external.add_argument("--reference-pairs", type=Path,
                          help="Reviewed release crosswalk: fake_relpath,original_relpath,mask_relpath")
    external.add_argument("--published-index", type=Path, help="Pinned MVSS-Net NIST16.txt")
    external.add_argument("--confirm-source-provenance", action="store_true",
                          help="Confirm the reviewed source evidence including authorization, edition and GT semantics")
    external.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "casia":
        return audit_casia(args)
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.reference_pairs is not None and args.reviewed_manifest is None:
        parser.error("--reference-pairs requires --reviewed-manifest")
    if args.confirm_source_provenance and args.reviewed_manifest is None:
        parser.error("--confirm-source-provenance requires the reviewed manifest and evidence")
    data = scan_external(args)
    atomic_json(args.output, data)
    print(f"{data['status']}: {data['required_review']} ({args.output})")
    return 0 if data["benchmark_ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
