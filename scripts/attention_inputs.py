"""Read-only validation for the inference-only attention experiments."""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from edge_finer_research.config import load_toml
from edge_finer_research.data.benchmarks import CASIA_TAGS, inspect_mask, under
from edge_finer_research.data.manifest import ManifestRow, read_manifest, sha256_file
from edge_finer_research.reporting.experiment_summary import DATASETS
from edge_finer_research.reporting.provenance import fingerprint
from finer_cam_inputs import read_predictions, verify_cache
from hybrid_inputs import check_source_map, read_json, require_fields

REPO = Path(__file__).resolve().parents[1]
BENCHMARKS = {
    "casia_v2_val": (682, 219), "casia_v1_benchmark": (800, 920), "casia_v1plus_benchmark": (800, 920),
    "coverage_hifi_test": (100, 100), "columbia_full": (183, 180),
    "imd2020_real_life": (414, 2010), "nist16_nc2016": (0, 564),
}
SOURCE_BLOCKERS = {
    "columbia_full": "Need original Columbia 183/180 TIFF/BMP and verified region GT, per runbook §17.4",
    "imd2020_real_life": "Need author real-life release, 414/2010 population, GT and original/fake crosswalk",
    "nist16_nc2016": "Need authorized NC2016 archive, 564-probe MVSS-Net index and verified masks",
}
SOP_SETTINGS = {"proposal_format": "mcg_hwk", "expected_count": 50, "kernel_size": 3,
                "morphology_iterations": 1, "ground_truth_used_for_selection": False,
                "image_label_used_for_selection": False}
SOP_EQ = "paper_eq_7_8_sum(proposal_boundary * continuous_fused_cam)"


@dataclass(frozen=True)
class Inputs:
    manifest: Path
    image_root: Path
    mask_root: Path
    split: str
    pixel_scope: str
    rows: list[ManifestRow]
    identities: dict
    mcg: dict
    baseline: Path
    baseline_metadata: dict
    predictions: list[dict]
    counts: dict[str, int]
    cam_hashes: dict[str, str]
    audit: Path | None


def shared_results(args):
    return getattr(args, "shared_results_root", None) or args.results_root


def cache_paths(args, tag):
    root = shared_results(args) / "06_shared_sop/mcg_reconstructed"
    return root / tag, root / "metadata" / tag


def paths_for(args):
    dataset = args.dataset
    split = DATASETS[dataset][1]
    base = Path.home() / "edgecam_data"
    audit = args.audit
    if dataset in CASIA_TAGS:
        if audit is None:
            found = sorted((shared_results(args) / "00_metadata/benchmark_audit").glob(f"**/{dataset}.json"))
            candidates = [path for path in found if read_json(path).get("status") == "verified"
                          and read_json(path).get("mask_preprocessing")]
            if not candidates:
                raise FileNotFoundError(f"{dataset}: verified audit with the approved 0369 mask required")
            # A completed baseline pins its audit. In its absence use the latest eligible audit.
            source = args.results_root / "04_fusion/contrastive_edgecam" / dataset / "run_metadata.json"
            recorded = read_json(source).get("benchmark", {}).get("audit_path") if source.is_file() else None
            audit = Path(recorded) if recorded else candidates[-1]
        receipt = read_json(audit)
        if (receipt.get("status"), receipt.get("dataset"), receipt.get("error_count")) != ("verified", dataset, 0):
            raise ValueError(f"Invalid CASIA audit: {audit}")
        from edge_finer_research.data.casia_mask_review import SOURCE_SHA256
        if not any(item.get("original_mask_sha256") == SOURCE_SHA256 and item.get("derived_mask_sha256")
                   for item in receipt.get("mask_preprocessing", [])):
            raise ValueError(f"Approved 0369 transformation is missing: {audit}")
        manifest, image_root, mask_root = (Path(receipt[key]) for key in ("manifest", "image_root", "mask_root"))
        require_fields(receipt, {"manifest_sha256": sha256_file(manifest)}, str(audit))
        v2_manifest = REPO / "manifests/casia_v2.csv"
        if (not v2_manifest.is_file() or receipt.get("casia_v2_manifest_sha256") != sha256_file(v2_manifest)
                or set(receipt.get("overlap_vs_casia_v2") or {}) != {"train", "val"}
                or dataset == "casia_v1plus_benchmark" and not receipt.get("overlap_vs_casia_v1")):
            raise ValueError("Missing or stale CASIAv2 train/val or CASIAv1plus overlap audit")
        cache_tag, scope = "casia_benchmarks", "valid_fake"
    elif dataset in SOURCE_BLOCKERS:
        if audit is None:
            raise FileNotFoundError(SOURCE_BLOCKERS[dataset])
        receipt = read_json(audit)
        require_fields(receipt, {"status": "verified", "dataset": dataset, "benchmark_ready": True,
                                 "source_provenance_confirmed": True}, str(audit))
        evidence = receipt["reviewed_manifest"]
        manifest, image_root, mask_root = (Path(value) for value in
                                           (evidence["path"], receipt["image_root"], receipt["mask_root"]))
        if (not evidence.get("file_audit_passed") or sha256_file(manifest) != evidence["sha256"]
                or sha256_file(Path(evidence["source_document"])) != evidence["source_document_sha256"]):
            raise ValueError("External benchmark manifest/source review changed")
        if dataset == "columbia_full":
            require_fields(receipt, {"official_columbia_directory_counts": {"4cam_auth": 183, "4cam_splc": 180}},
                           str(audit))
        cache_tag, scope = dataset, "fake"
        if dataset == "columbia_full":
            cache_tag = os.environ.get("COLUMBIA_MCG_CACHE_TAG", cache_tag)
            if not re.fullmatch(r"columbia[a-zA-Z0-9_-]*", cache_tag, re.IGNORECASE):
                raise ValueError("COLUMBIA_MCG_CACHE_TAG must name a Columbia cache edition directory")
    elif dataset == "casia_v2_val":
        manifest = REPO / "manifests/casia_v2.csv"
        image_root = Path(os.environ.get("CASIA_V2_ROOT", base / "datasets/CASIA2_corrected/casia"))
        mask_root = Path(os.environ.get("CASIA_V2_MASK_ROOT", image_root / "Gt"))
        cache_tag, scope = dataset, "fake"
    else:
        manifest = REPO / "manifests/coverage_hifi_test.csv"
        image_root = Path(os.environ.get("COVERAGE_ROOT", base / "datasets/HiFi_IFDL/data/Coverage"))
        mask_root = Path(os.environ.get("COVERAGE_MASK_ROOT", base / "derived_masks/coverage_hifi_png"))
        audit = audit or shared_results(args) / "00_metadata/datasets/coverage_hifi_test_build.json"
        require_fields(read_json(audit), {"manifest_sha256": sha256_file(manifest), "selected_role": "forged",
                                        "mask_override_count": 27, "documented_auxiliary_size_exceptions": 2}, str(audit))
        if args.coverage_review_sha256 and args.coverage_review_sha256 != sha256_file(audit):
            raise ValueError("COVERAGE build sha256 differs from the reviewed build")
        cache_tag, scope = dataset, "fake"
    return manifest.resolve(), image_root.resolve(), mask_root.resolve(), split, scope, cache_tag, audit


def inspect_nonzero_mask(path: Path, size: tuple[int, int]) -> str:
    """Match evaluate.py for the CASIAv2 edition, without rewriting the masks."""
    with Image.open(path) as image:
        if image.size != size:
            raise ValueError("GT dimensions differ from image")
        foreground = np.asarray(image.convert("L")) > 0
        if not foreground.any() or foreground.all():
            raise ValueError("GT must have both foreground and background")
    return sha256_file(path)


def validate_rows(rows, image_root: Path, mask_root: Path, scope: str, exclusions: set[str], *, dataset=None) -> dict:
    identities, images = {}, set()
    for row in rows:
        try:
            sid = row.sample_id
            if not sid or sid in {".", ".."} or any(char in sid for char in "/\\") or sid in identities:
                raise ValueError("Duplicate or unsafe sample ID")
            path = under(image_root, row.image_relpath)
            if dataset == "columbia_full":
                group = "4cam_splc" if row.label == 1 else "4cam_auth"
                if (group not in path.relative_to(image_root).parts or path.suffix.lower() not in {".tiff", ".tif", ".bmp"}
                        or "_edgemask" in path.stem.lower()
                        or "_edgemask" in Path(row.mask_relpath).stem.lower()):
                    raise ValueError("Expected an original Columbia image for this label and reviewed region GT")
            if path in images:
                raise ValueError("Duplicate image path")
            images.add(path)
            image_sha = sha256_file(path)
            with Image.open(path) as image:
                image.load()
                if image.size != (row.width, row.height):
                    raise ValueError("Native image size differs from manifest")
            if row.image_sha256 and row.image_sha256 != image_sha:
                raise ValueError("Image hash differs")
            mask_sha = None
            if row.label == 1:
                if row.mask_relpath:
                    inspect = inspect_nonzero_mask if dataset == "casia_v2_val" else inspect_mask
                    mask_sha = inspect(under(mask_root, row.mask_relpath), (row.width, row.height))
                    if row.mask_sha256 and row.mask_sha256 != mask_sha:
                        raise ValueError("GT hash differs")
                elif scope != "valid_fake" or Path(row.image_relpath).name not in exclusions:
                    raise ValueError("Missing GT has no audited exclusion")
            identities[sid] = {"image_sha256": image_sha, "gt_sha256": mask_sha, "shape_hw": [row.height, row.width]}
        except (ValueError, OSError) as error:
            raise ValueError(f"data_preflight sample={row.sample_id}: {error}") from error
    return identities


def benchmark_rows(args, manifest, image_root, mask_root, split, scope, audit, *, pilot_ids=None):
    rows = [row for row in read_manifest(manifest) if row.split == split]
    expected = BENCHMARKS[args.dataset]
    if tuple(sum(row.label == label for row in rows) for label in (0, 1)) != expected or len(rows) != sum(expected):
        raise ValueError(f"{args.dataset}: manifest class census differs from {expected}")
    selected = rows if pilot_ids is None else [row for row in rows if row.sample_id in pilot_ids]
    if pilot_ids is not None and (len(selected) != len(pilot_ids) or not selected):
        raise ValueError("Unknown or empty pilot sample selection")
    exclusions = {item["image"] for item in read_json(audit).get("pixel_exclusions", [])} if scope == "valid_fake" else set()
    return rows, selected, validate_rows(selected, image_root, mask_root, scope, exclusions, dataset=args.dataset)


def preflight(args, *, pilot_ids=None) -> Inputs:
    dataset = args.dataset
    manifest, image_root, mask_root, split, scope, cache_tag, audit = paths_for(args)
    rows, selected, identities = benchmark_rows(args, manifest, image_root, mask_root, split, scope, audit, pilot_ids=pilot_ids)
    proposals, proposal_metadata = cache_paths(args, cache_tag)
    mcg = verify_cache(selected, image_root, proposals, proposal_metadata, args.mcg_root)
    mcg["verified_subset"] = pilot_ids is not None
    baseline = args.results_root / "04_fusion/contrastive_edgecam" / dataset
    metadata = read_json(baseline / "run_metadata.json")
    shared = REPO / "configs/experiment1_edgecam.toml"
    hybrid = REPO / "configs/experiment3_fusion.toml"
    require_fields(metadata, {
        "status": "completed", "cam_provider": "contrastive_edgecam", "image_root": str(image_root),
        "split": split, "samples": len(rows), "dataset": dataset, "manifest_sha256": sha256_file(manifest),
        "sample_ids_sha256": hashlib.sha256("\n".join(row.sample_id for row in rows).encode()).hexdigest(),
        "shared_config_sha256": sha256_file(shared), "config_sha256": sha256_file(hybrid),
        "classification_gate": 0.5,
        "dtype": "float32", "batch_size": 1, "positive_class": 1, "normalize": True, "final_relu": True,
        "normalization_epsilon": 1e-8, "fusion": "gated_streaming_pixelwise_max",
        "method_parameters": load_toml(hybrid)["contrastive_edgecam"],
    }, "Contrastive EdgeCAM CAM contract")
    if not re.fullmatch(r"[0-9a-f]{40,64}", metadata.get("code_commit") or ""):
        raise ValueError("Contrastive EdgeCAM code revision identity is missing")
    epochs = load_toml(shared)["training"]["epochs"]
    hashes = metadata.get("checkpoint_sha256", [])
    if metadata.get("checkpoint_epochs") != list(range(1, epochs + 1)) or len(hashes) != epochs or any(
        len(h) != 64 or any(c not in "0123456789abcdef" for c in h) for h in hashes
    ):
        raise ValueError("Contrastive EdgeCAM checkpoint order/hash record invalid")
    require_fields(read_json(baseline / "completed.json"),
                   {"status": "completed", "total_epochs": epochs, "samples": len(rows), "state_retained": True},
                   "Contrastive EdgeCAM completion")
    profile = metadata["computation_profile"]["actual_backend"]
    require_fields(profile, {"cuda_autocast_enabled": False, "cuda_matmul_allow_tf32": False,
                            "cudnn_allow_tf32": False, "deterministic_algorithms": True}, "CAM inference profile")
    recorded_mcg = metadata["mcg_cache"]
    keys = ("mode", "top_k", "proposal_dir", "metadata_dir", "current_mcg_commit")
    require_fields(recorded_mcg, {key: mcg[key] for key in keys}, "Contrastive EdgeCAM MCG")
    if pilot_ids is None and recorded_mcg["sample_npz_and_metadata_sha256"] != mcg["sample_npz_and_metadata_sha256"]:
        raise ValueError("Contrastive EdgeCAM MCG cache content changed")
    all_predictions = {row["sample_id"]: row for row in read_predictions(baseline / "image_predictions.csv", rows)}
    predictions = [all_predictions[row.sample_id] for row in selected]
    if not read_json(baseline / "classification_parity.json").get("passed"):
        raise ValueError("Contrastive EdgeCAM image-level parity did not pass")
    counts, cam_hashes = {}, {}
    for row, prediction in zip(selected, predictions, strict=True):
        try:
            item = read_json(baseline / f"{row.sample_id}.json")
            count = item["valid_epochs"]
            if type(count) is not int or not 0 <= count <= epochs or item.get("total_epochs") != epochs:
                raise ValueError("Invalid epoch count")
            counts[row.sample_id] = count
            cam_hashes[row.sample_id] = check_source_map(
                baseline, row, prediction, total=epochs, valid_epochs=count, image_size=metadata["image_size"],
            )
        except (ValueError, OSError, KeyError, RuntimeError) as error:
            raise ValueError(f"cam_preflight sample={row.sample_id}: {error}") from error
    return Inputs(manifest, image_root, mask_root, split, scope, selected, identities, mcg,
                  baseline, metadata, predictions, counts, cam_hashes, audit)


def input_fingerprint(inputs: Inputs) -> dict:
    return {
        "image_gt_set_sha256": fingerprint(inputs.identities), "source_cam_set_sha256": fingerprint(inputs.cam_hashes),
        "source_cam_metadata_sha256": sha256_file(inputs.baseline / "run_metadata.json"),
        "proposal_cache_sha256": inputs.mcg["sample_npz_and_metadata_sha256"],
        "audit_sha256": sha256_file(inputs.audit) if inputs.audit else None,
        "mask_root": str(inputs.mask_root), "pixel_scope": inputs.pixel_scope,
    }
