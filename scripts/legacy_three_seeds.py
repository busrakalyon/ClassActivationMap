"""Orchestrate three independent original-protocol seeds using existing benchmark engines."""
from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import io
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse
from uuid import uuid4

import torch
from torchvision.models import EfficientNet_B0_Weights

from attention_inputs import BENCHMARKS, REPO, SOP_EQ, SOP_SETTINGS, benchmark_rows, cache_paths, paths_for
from attention_metrics import check_evaluation
from attention_selection import SOBEL_EQ, save_checked_json
from bootstrap_attention_baselines import METHODS as FIRST_FOUR
from finer_cam_inputs import verify_cache
from hybrid_inputs import read_json, require_fields
from run_attention_benchmark import ABLATIONS, BASE_CONFIG, CONFIG as ATTENTION_CONFIG, FINER_CONFIG, stage_directory
from run_balanced_benchmark import COLUMBIA, RESULTS, checkpoint_series
from run_casia_benchmark import run_python, stage_output
from run_danet_edgecam import CONFIG as DANET_CONFIG, stream_maps, train_adapters

from edge_finer_research.cams.computation_profile import apply_scientific_cam_profile
from edge_finer_research.config import load_toml
from edge_finer_research.data.manifest import read_manifest, sha256_file, validate_manifest
from edge_finer_research.models.checkpoints import load_checkpoint
from edge_finer_research.reporting.provenance import atomic_json, atomic_text, fingerprint, report_lock

ROOT = RESULTS / "09_legacy_three_seeds"
REPORT = RESULTS / "raporlar/eski_protokol_uc_seed"
LEGACY_ROOT = RESULTS / "01_shared_training"
DATASETS = tuple(BENCHMARKS)
METRICS = ("pixel_f1", "iou", "image_f1", "image_auc")
METHODS = {
    "paper_edgecam": ("02_edgecam", "EdgeCAM"),
    "paper_finer_cam_gradcam_single_reference": ("03_finer_cam", "Finer-CAM"),
    "map_average": ("04_fusion/map_average", "Map Average"),
    "contrastive_edgecam": ("04_fusion/contrastive_edgecam", "Contrastive EdgeCAM"),
    "sg_cecam": ("07_attention/sg_cecam", "SG-CECAM"),
    "gda_cecam": ("07_attention/gda_cecam", "GDA-CECAM"),
    "danet_edgecam": ("08_danet", "DANet-EdgeCAM"),
    "gda_sobel": ("07_attention/gda_sobel", "GDA + Sobel (ablation)"),
    "contrastive_sqrt_sop": ("09_sqrt_sop", "Contrastive EdgeCAM + karekök SOP"),
}
ERRORS = (OSError, RuntimeError, ValueError, TypeError, KeyError, subprocess.CalledProcessError)
CUDA = "cuda:0"


@dataclass
class Dataset:
    tag: str
    manifest: Path
    images: Path
    masks: Path
    split: str
    scope: str
    rows: list
    identities: dict
    cache: dict
    audit: Path | None

    @property
    def gt(self):
        return fingerprint({sid: value["gt_sha256"] for sid, value in self.identities.items()
                            if value["gt_sha256"] is not None})

    @property
    def loc(self):
        return Path(self.cache["proposal_dir"]), Path(self.cache["metadata_dir"])


def stable_output(path):
    if path.absolute() != path.resolve():
        raise ValueError(f"Refusing a linked output: {path}")
    return path


def seeded_toml(path, seed):
    with path.open(encoding="utf-8", newline="") as handle:
        original = handle.read()
    begin = re.search(r"^[ \t]*\[experiment\][ \t\r]*(?:#.*)?$", original, re.M)
    if begin is None:
        raise ValueError(f"Missing [experiment]: {path}")
    next_header = re.search(r"^[ \t]*\[", original[begin.end():], re.M)
    end = begin.end() + next_header.start() if next_header else len(original)
    block = original[begin.end():end]
    block, count = re.subn(r"^([ \t]*seed[ \t]*=[ \t]*)[+-]?\d+(?=[ \t\r]*(?:#|$))",
                           lambda match: match[1] + str(seed), block, flags=re.M)
    output = original[:begin.end()] + block + original[end:]
    expected = copy.deepcopy(tomllib.loads(original))
    expected["experiment"]["seed"] = seed
    if count != 1 or tomllib.loads(output) != expected:
        raise ValueError(f"Seed cannot be changed without touching other TOML settings: {path}")
    return output


def legacy_protocol():
    config_path, manifest = (LEGACY_ROOT / name for name in ("resolved_experiment_config.toml", "training_manifest.csv"))
    saved = load_toml(config_path)
    seed = saved["experiment"]["seed"]
    if type(seed) is not int or seed < 0 or saved["training"]["epochs"] != 100 or saved["training"]["checkpoint_every"] != 1:
        raise ValueError(f"Expected a recorded seed and 100 saved epochs: {config_path}")
    metadata = read_json(LEGACY_ROOT / "run_metadata.json")
    require_fields(metadata, {"seed": seed, "manifest_sha256": sha256_file(manifest),
                              "initialization": "torchvision_efficientnet_b0_imagenet1k_v1"},
                   str(LEGACY_ROOT / "run_metadata.json"))
    if metadata.get("sampling", {}).get("method", "uniform_shuffle") != "uniform_shuffle":
        raise ValueError("The original run is not an unbalanced/uniform sampler run")
    canonical = load_toml(BASE_CONFIG)
    # The established benchmark engines use BASE_CONFIG only for inference.
    # Enforce equality of every inference-dependent field before using them.
    if (saved["model"] != canonical["model"] or saved["edgecam"] != canonical["edgecam"]
            or any(saved["experiment"][key] != canonical["experiment"][key]
                   for key in ("image_size", "positive_class", "class_names"))
            or saved["training"]["epochs"] != canonical["training"]["epochs"]):
        raise ValueError(f"Saved CNN/preprocessing/CAM protocol differs from {BASE_CONFIG}; not comparable")
    rows = read_manifest(manifest)
    if {row.split for row in rows} != {"val", "train"}:
        raise ValueError(f"Expected archived train/val split without test rows: {manifest}")
    return config_path, manifest, saved, seed


def weights_cache():
    url = EfficientNet_B0_Weights.IMAGENET1K_V1.url
    filename = Path(urlparse(url).path).name
    path = Path(torch.hub.get_dir()) / "checkpoints" / filename
    if not path.is_file():
        raise FileNotFoundError(f"ImageNet initialization is not cached (no download): {path}")
    prefix = filename.rsplit("-", 1)[-1].split(".", 1)[0]
    digest = sha256_file(path)
    if not digest.startswith(prefix):
        raise ValueError(f"Cached ImageNet initialization checksum mismatch: {path}")
    return path, digest


def complete_cnn(folder, config, manifest, *, original):
    paths = checkpoint_series(folder / "checkpoints")
    metadata = read_json(folder / "run_metadata.json")
    expected = {"seed": config["experiment"]["seed"], "manifest_sha256": sha256_file(manifest),
                "initialization": "torchvision_efficientnet_b0_imagenet1k_v1"}
    require_fields(metadata, expected, str(folder))
    if metadata.get("sampling", {}).get("method", "uniform_shuffle" if original else None) != "uniform_shuffle":
        raise ValueError(f"Expected uniform shuffle: {folder}")
    if load_toml(folder / "resolved_experiment_config.toml") != config or (
        sha256_file(folder / "training_manifest.csv") != expected["manifest_sha256"]
    ):
        raise ValueError(f"Saved settings/split differ: {folder}")
    history = read_json(folder / "training_metrics.json")["epochs"]
    if [item["epoch"] for item in history] != list(range(1, 101)):
        raise ValueError(f"Interrupted training, missing completed epochs: {folder / 'training_metrics.json'}")
    require_fields(load_checkpoint(paths[-1]), {"epoch": 100, "config": config}, str(paths[-1]))
    hashes = []
    for path in paths:
        sidecar = path.with_suffix(".pt.sha256")
        digest = sha256_file(path)
        if (sidecar.is_file() or not original) and sidecar.read_text(encoding="ascii").strip() != f"{digest}  {path.name}":
            raise ValueError(f"Incorrect checkpoint checksum: {sidecar}")
        hashes.append(digest)
    return paths, hashes


def training_inputs(args, manifest):
    issues = validate_manifest(
        read_manifest(manifest), image_root=args.train_image_root, mask_root=args.train_mask_root, verify_hashes=True
    )
    if errors := [issue for issue in issues if issue.level == "error"]:
        raise ValueError(f"{manifest}: {errors[0].sample_id}: {errors[0].message}")


def audit_for(args, tag):
    if tag in args.audits:
        return args.audits[tag]
    if tag in ("columbia_full", "imd2020_real_life", "nist16_nc2016"):
        ledger = RESULTS / "02_balanced_benchmark/00_metadata/baseline_bootstrap" / f"{tag}.json"
        if ledger.is_file():
            return Path(read_json(ledger)["source_audit"]["path"])
        for path in sorted((RESULTS / "00_metadata/benchmark_audit").glob(f"**/{tag}.json"), reverse=True):
            receipt = read_json(path)
            if receipt.get("dataset") == tag and receipt.get("status") == "verified" and receipt.get("benchmark_ready"):
                return path
        if tag == "columbia_full":
            return COLUMBIA
    return None


def dataset_inputs(args, tag, train_manifest):
    item = SimpleNamespace(dataset=tag, results_root=RESULTS, shared_results_root=RESULTS,
                           audit=audit_for(args, tag), coverage_review_sha256=None)
    manifest, images, masks, split, scope, cache_tag, audit = paths_for(item)
    rows, _, identities = benchmark_rows(item, manifest, images, masks, split, scope, audit)
    if tag == "casia_v2_val" and train_manifest and sha256_file(manifest) != sha256_file(train_manifest):
        # Accept a byte-different copy only when the whole manifest/split is semantically identical.
        if read_manifest(manifest) != read_manifest(train_manifest):
            raise ValueError(f"CASIAv2 validation does not match archived train/val split: {manifest}")
    proposals, metadata = cache_paths(item, cache_tag)
    cache = verify_cache(rows, images, proposals, metadata, args.mcg_root)
    return Dataset(tag, manifest, images, masks, split, scope, rows, identities, cache, audit)


def metric_values(values):
    return {key: value if type(value := values.get(key)) in (float, int)
            and math.isfinite(value) and 0 <= value <= 1 else None for key in METRICS}


def verified_metrics(root, method, data, hashes, *, adapter_hashes=None, scorer_sha=None):
    cam = root / METHODS[method][0] / data.tag
    sop, output = stage_directory(cam, ""), stage_directory(cam, "evaluation")
    actual_cam = cam
    scoring = SOP_EQ
    if method in ("sg_cecam", "gda_sobel"):
        scoring = SOBEL_EQ
    if method == "contrastive_sqrt_sop":
        actual_cam = root / METHODS["contrastive_edgecam"][0] / data.tag
        scoring = "legacy_sqrt_sop"
    require_fields(read_json(actual_cam / "completed.json"),
                   {"status": "completed", "samples": len(data.rows)}, str(actual_cam))
    info = read_json(actual_cam / "run_metadata.json")
    require_fields(info, {"status": "completed", "manifest_sha256": sha256_file(data.manifest),
                          "split": data.split, "cam_provider": ("contrastive_edgecam" if scorer_sha else method)},
                   str(actual_cam))
    if method == "danet_edgecam":
        require_fields(info, {"base_checkpoint_sha256": hashes[-1], "adapter_checkpoint_sha256": adapter_hashes,
                              "proposal_cache": data.cache, "image_gt_set_sha256": fingerprint(data.identities)}, str(cam))
    else:
        require_fields(info, {"checkpoint_sha256": hashes, "classification_gate": 0.5}, str(actual_cam))
        config_file = (BASE_CONFIG if method == "paper_edgecam" else FINER_CONFIG
                       if method == "paper_finer_cam_gradcam_single_reference" else ATTENTION_CONFIG
                       if method in ("sg_cecam", "gda_cecam", "gda_sobel")
                       else REPO / "configs/experiment3_fusion.toml")
        require_fields(info, {"config_sha256": sha256_file(config_file)}, str(actual_cam))
        ledger = root / "00_metadata/baseline_bootstrap" / f"{data.tag}.json"
        dataset_hash = data.cache["sample_npz_and_metadata_sha256"]
        seen = info.get("proposal_cache_sha256") or (info.get("mcg_cache") or {}).get("sample_npz_and_metadata_sha256")
        if seen != dataset_hash:
            if not ledger.is_file():
                raise ValueError(f"Cannot prove proposal-cache equality: {actual_cam / 'run_metadata.json'}")
            require_fields(read_json(ledger), {"checkpoint_sha256": hashes, "mcg_cache": data.cache,
                                               "image_gt_sha256": fingerprint(data.identities)}, str(ledger))
    _, metadata_dir = data.loc
    require_fields(read_json(sop / "completed.json"), {**SOP_SETTINGS, "status": "completed",
                   "samples": len(data.rows), "split": data.split, "scoring": scoring,
                   "proposal_metadata_dir": str(metadata_dir),
                   **({"scorer_sha256": scorer_sha} if scorer_sha else {})}, str(sop))
    values, protocol, gt, binding, pixels = check_evaluation(output, actual_cam, sop, data.manifest, data.rows, data.split)
    if binding != "hash_bound" or gt != data.gt or protocol.get("pixel_scope") != data.scope:
        raise ValueError(f"Evaluation/GT is not hash-bound under the same protocol: {output}")
    return {"status": "completed", "metrics": metric_values(values), "source": str(output / "metrics.json"),
            "images": len(data.rows), "pixels": len(pixels)}


def seed_config(source, saved, seed):
    config = copy.deepcopy(saved)
    config["experiment"]["seed"] = seed
    return seeded_toml(source, seed), config


def training_pin(args, seed_root, seed, manifest, weights):
    settings = seed_root / "config.toml"
    return {"seed": seed, "config_sha256": sha256_file(settings), "manifest_sha256": sha256_file(manifest),
            "training_sampler": "uniform_shuffle", "image_root": str(args.train_image_root),
            "mask_root": str(args.train_mask_root), **({"initialization_sha256": weights[1]} if weights else {})}


def complete_attempt(args, attempt, seed_root, config, manifest, weights):
    recorded = read_json(attempt / "inputs.json")
    require_fields(recorded, training_pin(args, seed_root, config["experiment"]["seed"], manifest, weights), str(attempt))
    if not re.fullmatch(r"[0-9a-f]{64}", recorded.get("initialization_sha256") or ""):
        raise ValueError(f"Missing initialization identity: {attempt / 'inputs.json'}")
    return complete_cnn(attempt, config, manifest, original=False)


def train_cnn(args, seed_root, seed, original_source, saved, manifest, weights):
    seed_text, expected = seed_config(original_source, saved, seed)
    settings = stable_output(seed_root / "config.toml")
    if settings.is_file() and settings.read_bytes() != seed_text.encode("utf-8"):
        raise ValueError(f"Can't overwrite conflicting seed config: {settings}")
    atomic_text(settings, seed_text)
    pin = training_pin(args, seed_root, seed, manifest, weights)
    attempts = seed_root / "cnn_training"
    for stamp in sorted(attempts.glob("attempt-*"), reverse=True):
        try:
            return complete_attempt(args, stamp, seed_root, expected, manifest, weights)
        except ERRORS as error:
            print(f"Retained old/incomplete CNN attempt {stamp}: {error}", flush=True)
    run = stable_output(attempts / timestamp())
    old_checkpoint = LEGACY_ROOT / "checkpoints/epoch_100.pt"
    if old_checkpoint.is_file():
        needed = 102 * old_checkpoint.stat().st_size
        free = shutil.disk_usage(RESULTS).free
        if free < needed:
            raise ValueError(f"Insufficient space for 100 new epoch checkpoints: {free} free, ≈{needed} bytes required")
    save_checked_json(run / "inputs.json", pin)
    run_python("train_edgecam_classifier.py", "--config", settings, "--manifest", manifest,
               "--image-root", args.train_image_root, "--mask-root", args.train_mask_root,
               "--device", CUDA, "--output-dir", run, log=run / "training.log")
    return complete_attempt(args, run, seed_root, expected, manifest, weights)


def timestamp():
    return "attempt-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:7]


def deterministic_device():
    if os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8") != ":4096:8":
        raise ValueError("CUBLAS_WORKSPACE_CONFIG must be :4096:8")
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    device = torch.device(CUDA)
    return device, apply_scientific_cam_profile(device, batch_size=1)


def adapter_train(args, root, config, seed, manifest, base, base_hash):
    options = {**load_toml(DANET_CONFIG)["adapter"], "seed": seed}
    # This stage resumes epoch-wise through the existing DANet adapter trainer.
    device, profile = deterministic_device()
    settings = root / "adapter_base_config.toml"
    source = LEGACY_ROOT / "resolved_experiment_config.toml"
    if settings.exists() and load_toml(settings) != config:
        raise ValueError(f"Adapter settings changed: {settings}")
    atomic_text(settings, seeded_toml(source, seed))
    training_args = SimpleNamespace(train_manifest=manifest, train_image_root=args.train_image_root,
                                    output_root=root / "08_danet")
    paths = train_adapters(config, options, training_args, base, base_hash, device,
                           balanced=False, shared_config=settings)
    hashes = [sha256_file(path) for path in paths]
    return device, profile, options, paths, hashes


def eval_sop(data, cam, sop, evaluate, log, *, scorer=None):
    proposals, metadata = data.loc
    common = ["--manifest", data.manifest, "--split", data.split]
    if not (sop / "completed.json").is_file():
        run_python("apply_sop.py", *common, "--fused-cam-dir", cam, "--proposal-dir", proposals,
                   "--proposal-metadata-dir", metadata, "--proposal-format", "mcg_hwk",
                   "--expected-count", 50, "--kernel-size", 3, "--iterations", 1, "--output-dir", sop,
                   "--recover-interrupted", *(["--resume"] if sop.exists() else []),
                   *(["--sqrt-scorer", scorer[0], "--sqrt-scorer-sha256", scorer[1]] if scorer else []), log=log)
    stage_output(evaluate, "evaluation_provenance.json", True, "evaluate.py", *common, "--mask-root", data.masks,
                 "--prediction-dir", sop, "--image-predictions", cam / "image_predictions.csv",
                 "--prediction-suffix", "__post_sop.npy", "--pixel-scope", data.scope,
                 "--strict-benchmark", "--report-provenance", log=log)


def danet_dataset(root, data, config, base, base_hash, prepared, log):
    device, profile, options, paths, adapter_hashes = prepared
    out = root / METHODS["danet_edgecam"][0] / data.tag
    stable_output(out)
    contract = {"dataset": data.tag, "split": data.split, "manifest_sha256": sha256_file(data.manifest),
                "manifest_path": str(data.manifest), "base_checkpoint_sha256": base_hash,
                "adapter_checkpoint_sha256": adapter_hashes, "proposal_cache": data.cache,
                "image_gt_set_sha256": fingerprint(data.identities), "computation_profile": profile,
                "config_sha256": sha256_file(DANET_CONFIG), "seed": options["seed"],
                "adapter_training_protocol": "5 epochs, uniform shuffle, frozen seed epoch 100",
                "target_layer": config["model"]["target_layer"], "classification_gate": config["edgecam"]["classification_gate"],
                "metric_scope": data.scope, "runtime_sha256": sha256_file(REPO / "scripts/run_danet_edgecam.py")}
    edge = root / METHODS["paper_edgecam"][0] / data.tag / "run_metadata.json"
    threshold = read_json(edge).get("final_threshold") if edge.is_file() else (0.5 if data.split == "val" else 0.05)
    if type(threshold) not in (int, float) or not 0 < threshold <= 1:
        raise ValueError(f"Invalid pre-SOP diagnostic threshold: {edge}")
    contract["pre_sop_pixel_threshold"] = threshold
    stream_maps(config, {**options, "pre_sop_pixel_threshold": threshold}, None,
                device, out, data.rows, data.images, base, paths, contract)
    sop, evaluation = stage_directory(out, ""), stage_directory(out, "evaluation")
    eval_sop(data, out, sop, evaluation, log)


def copy_attested(source, dest):
    """Independent metadata/protection; hard-link only immutable large arrays."""
    if dest.exists():
        return
    pending = dest.with_name(dest.name + ".pending." + uuid4().hex)
    def copy_file(left, right):
        source_file = Path(left)
        if source_file.suffix in (".npy", ".npz"):
            try:
                os.link(left, right)
                return right
            except OSError:
                pass
        return shutil.copy2(left, right)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, pending, copy_function=copy_file)
    pending.rename(dest)


def reuse_old(root, data, hashes):
    for method in (*FIRST_FOUR, "sg_cecam", "gda_cecam", "gda_sobel"):
        old = RESULTS / METHODS[method][0] / data.tag
        new = stable_output(root / METHODS[method][0] / data.tag)
        try:
            verified_metrics(RESULTS, method, data, hashes)
            if method in ("paper_edgecam", "paper_finer_cam_gradcam_single_reference", "contrastive_edgecam"):
                require_fields(read_json(old / "completed.json"), {"state_retained": True}, str(old))
                if not (old / ".streaming_state").is_dir():
                    raise FileNotFoundError(old / ".streaming_state")
            for source, dest in ((old, new), (stage_directory(old, ""), stage_directory(new, "")),
                                 (stage_directory(old, "evaluation"), stage_directory(new, "evaluation"))):
                copy_attested(source, stable_output(dest))
            print(f"Reused verified original outputs: {old}", flush=True)
        except ERRORS as error:
            print(f"Original {data.tag}/{method}: no verified reusable copy ({error})", flush=True)


def run_dataset(args, root, data, paths, hashes, anchor, seed, original_seed, config, prepared, statuses, log):
    if seed == original_seed:
        reuse_old(root, data, hashes)
    common = ["--dataset", data.tag, "--results-root", root, "--shared-results-root", RESULTS,
              "--checkpoint-dir", paths[0].parent, "--mcg-root", args.mcg_root]
    if data.audit:
        common += ["--audit", data.audit]
    errors = {}
    try:
        run_python("bootstrap_attention_baselines.py", *common, "--isolated", "--checkpoint-anchor", anchor, log=log)
    except ERRORS as error:
        errors["bootstrap"] = f"{error}; log: {log}"
    for method in ("sg_cecam", "gda_cecam", "gda_sobel"):
        try:
            verified_metrics(root, method, data, hashes)
            continue
        except ERRORS:
            pass
        try:
            if method == "gda_sobel" and method not in ABLATIONS:
                raise ValueError("Existing GDA + Sobel entry point is unavailable")
            run_python("run_attention_benchmark.py", *common, "--method", method, "--resume", "--defer-report", log=log)
        except ERRORS as error:
            errors[method] = f"{error}; log: {log}"
    for method in METHODS:
        key = (data.tag, method, seed)
        try:
            if method == "danet_edgecam":
                if isinstance(prepared, str):
                    raise ValueError(prepared)
                try:
                    statuses[key] = verified_metrics(root, method, data, hashes, adapter_hashes=prepared[-1])
                    continue
                except ERRORS:
                    danet_dataset(root, data, config, paths[-1], hashes[-1], prepared, log)
                statuses[key] = verified_metrics(root, method, data, hashes, adapter_hashes=prepared[-1])
            elif method == "contrastive_sqrt_sop":
                scorer = args.scorer
                if not scorer:
                    raise FileNotFoundError("Original sqrt SOP scorer not found; supply --sqrt-scorer PATH (see runbook)")
                cam = root / METHODS["contrastive_edgecam"][0] / data.tag
                prefix = stable_output(root / METHODS[method][0] / data.tag)
                save_checked_json(prefix / "inputs.json", {
                    "contrastive_cam_meta_sha256": sha256_file(cam / "run_metadata.json"),
                    "fused_map_sha256": {row.sample_id: sha256_file(cam / f"{row.sample_id}.npy") for row in data.rows},
                    "proposal_cache": data.cache, "scorer_sha256": scorer[1],
                    "manifest_sha256": sha256_file(data.manifest), "ground_truth_sha256": data.gt,
                })
                eval_sop(data, cam, stage_directory(prefix, ""), stage_directory(prefix, "evaluation"), log, scorer=scorer)
                statuses[key] = verified_metrics(root, method, data, hashes, scorer_sha=scorer[1])
            else:
                statuses[key] = verified_metrics(root, method, data, hashes)
        except ERRORS as error:
            detail = errors.get(method) or (errors.get("bootstrap") if method in FIRST_FOUR else None)
            statuses[key] = {"status": "blocked", "reason": f"{error}" + (f"; {detail}" if detail else "")}
            print(data.tag, method, statuses[key]["reason"], flush=True)


def render_report(seeds, statuses, log):
    def label(value):
        return str(value).replace("|", "/").replace("\n", " ")

    header = ["dataset", "split", "method", "seed", "status", "images", "pixels", *METRICS, "source_or_reason"]
    csv_stream = io.StringIO(newline="")
    writer = csv.writer(csv_stream)
    writer.writerow(header)
    lines = ["# Eski protokol — üç seed", "", f"Log: {log}", "",
             "CNN: kayıtlı CASIAv2 ayrımı, ImageNet EfficientNet-B0 + ArcFace, uniform shuffle, 100 epoch.",
             "CASIAv2 satırları **doğrulama**. CASIAv1 ve CASIAv1plus ortak manipüle görüntüler/maskeler içerir; "
             "bağımsız piksel tekrarları değildir.",
             "Standart SOP: aynı veri setinde aynı mevcut MCG accurate/top-50, 3×3/1 iterasyon ve sabit karar protokolü. "
             "GDA + Sobel ve karekök SOP ayrı satırlardır.",
             "DANet: her seed'in donmuş epoch_100 CNN'i + beş seed'e özel adaptör checkpoint'i; diğer CAM yöntemleri "
             "100 CNN checkpoint'i kullanır. Adaptör görüntü etiketleriyle ve uniform shuffle ile eğitilir.",
             "Özet istatistikleri yalnız üç kayıt da tamamlandığında; std örnek standart sapmasıdır (n−1).", "",
             "| Veri seti | Ayrım | Yöntem | Seed | Durum | Görüntü n | Piksel n | P-F1 | IoU | I-F1 | AUC | Kaynak / neden |",
             "|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|"]
    for tag in DATASETS:
        split = "doğrulama" if tag == "casia_v2_val" else "test"
        for method, (_, name) in METHODS.items():
            entries = []
            for seed in seeds:
                record = statuses.get((tag, method, seed), {"status": "bekliyor", "reason": "Aşama tamamlanmadı"})
                entries.append(record)
                values = record.get("metrics", {})
                row = [tag, split, name, seed, record["status"], record.get("images"), record.get("pixels"),
                       *(values.get(key) for key in METRICS), record.get("source") or record.get("reason")]
                writer.writerow(row)
                lines.append("| " + " | ".join("" if item is None else f"{item:.6f}" if isinstance(item, float)
                                                else label(item) for item in row) + " |")
            if all(item["status"] == "completed" for item in entries):
                for label_, aggregate in (("mean", statistics.fmean), ("std", statistics.stdev)):
                    values = [[item["metrics"][key] for item in entries] for key in METRICS]
                    row = [tag, split, name, label_, "3/3", None, None,
                           *(aggregate(group) if all(item is not None for item in group) else None for group in values),
                           "Bazı metrikler bu split için tanımsız olabilir"]
                    writer.writerow(row)
                    lines.append("| " + " | ".join("" if item is None else f"{item:.6f}" if isinstance(item, float)
                                                    else label(item) for item in row) + " |")
    md, csv_path = REPORT.with_suffix(".md"), REPORT.with_suffix(".csv")
    stable_output(md)
    stable_output(csv_path)
    atomic_text(md, "\n".join(lines) + "\n")
    atomic_text(csv_path, csv_stream.getvalue())


def by_dataset_status(statuses, tag, seed, reason):
    for method in METHODS:
        statuses[tag, method, seed] = {"status": "blocked", "reason": reason}


def orchestrate(args):
    protocol_error, training_error, initialization_error = None, None, None
    try:
        source, manifest, config, original_seed = legacy_protocol()
        seeds = [original_seed, original_seed + 1, original_seed + 2]
    except ERRORS as error:
        protocol_error = str(error)
        manifest = None
        seeds = ["eski (doğrulanmadı)", "eski+1", "eski+2"]
    if not protocol_error:
        try:
            training_inputs(args, manifest)
        except ERRORS as error:
            training_error = str(error)
    try:
        weights = weights_cache()
    except ERRORS as error:
        initialization_error = str(error)
        weights = None
    available, absent = {}, {}
    for tag in DATASETS:
        try:
            available[tag] = dataset_inputs(args, tag, manifest)
        except ERRORS as error:
            absent[tag] = str(error)
    print("Datasets:", flush=True)
    for tag in DATASETS:
        if tag in available:
            data = available[tag]
            print(f"  {tag}: verified {data.split}; {data.manifest}; {data.cache['proposal_dir']}", flush=True)
        else:
            print(f"  {tag}: blocked — {absent[tag]}", flush=True)
    print("Methods:", ", ".join(name for _, name in METHODS.values()), flush=True)
    if not args.scorer:
        print("  Contrastive + sqrt SOP blocked: exact historic scorer absent; optional --sqrt-scorer PATH", flush=True)
    print("Seeds:", seeds, "| archived protocol:", protocol_error or str(LEGACY_ROOT), flush=True)
    if training_error or initialization_error:
        print("New training inputs:", training_error or initialization_error, flush=True)
    if not torch.cuda.is_available():
        print("CUDA unavailable", flush=True)
    statuses = {}
    for seed in seeds:
        root = stable_output(ROOT / f"seed_{seed}") if type(seed) is int else None
        series = None
        if not protocol_error:
            try:
                if seed == original_seed:
                    series = complete_cnn(LEGACY_ROOT, config, manifest, original=True)
                else:
                    _, expected = seed_config(source, config, seed)
                    for attempt in sorted((root / "cnn_training").glob("attempt-*"), reverse=True):
                        try:
                            series = complete_attempt(args, attempt, root, expected, manifest, weights)
                            break
                        except ERRORS as error:
                            print(f"  Retained incomplete {attempt}: {error}", flush=True)
            except ERRORS as error:
                series_error = str(error)
            else:
                series_error = None
        else:
            series_error = protocol_error
        if args.plan:
            if series:
                print(f"seed {seed}: reuse {series[0][0].parent} ({len(series[0])} epochs)", flush=True)
                for tag, data in available.items():
                    for method in (*FIRST_FOUR, "sg_cecam", "gda_cecam", "gda_sobel"):
                        for location in (root, RESULTS) if seed == original_seed else (root,):
                            try:
                                reuse = verified_metrics(location, method, data, series[1])
                                print(f"  reuse {tag}/{method}: {reuse['source']}", flush=True)
                                break
                            except ERRORS:
                                continue
                    for method in ("danet_edgecam", "contrastive_sqrt_sop"):
                        candidate = root / METHODS[method][0] / tag
                        if stage_directory(candidate, "evaluation").is_dir():
                            print(f"  existing {tag}/{method}: {stage_directory(candidate, 'evaluation')} (verify on launch)", flush=True)
            else:
                print(f"seed {seed}: {series_error or training_error or initialization_error or 'new separate 100-epoch attempt'}",
                      flush=True)
            continue
        reason = protocol_error or series_error
        if not reason and not series:
            reason = training_error or initialization_error
            if not reason:
                if not available:
                    reason = "No verified evaluation dataset; training was not started"
                elif not torch.cuda.is_available():
                    reason = "CUDA unavailable"
                else:
                    try:
                        series = train_cnn(args, root, seed, source, config, manifest, weights)
                    except ERRORS as error:
                        reason = f"Training stopped; untouched partial attempt under {root / 'cnn_training'}: {error}"
        if not series:
            for tag in DATASETS:
                details = [item for item in (reason, absent.get(tag)) if item]
                by_dataset_status(statuses, tag, seed, "; ".join(details) or "CNN not completed")
            render_report(seeds, statuses, args.log)
            continue
        paths, hashes = series
        anchor = root / "checkpoint_certificate.json"
        save_checked_json(anchor, {"seed": seed, "checkpoint_sha256": hashes, "checkpoint_dir": str(paths[0].parent),
                                  "training_manifest_sha256": sha256_file(manifest),
                                  "archived_config_sha256": sha256_file(source)})
        if not torch.cuda.is_available():
            for tag in DATASETS:
                by_dataset_status(statuses, tag, seed, absent.get(tag) or "CUDA unavailable")
            render_report(seeds, statuses, args.log)
            continue
        prepared = "No verified dataset or training data"
        seed_settings = copy.deepcopy(config)
        seed_settings["experiment"]["seed"] = seed
        if available and not training_error:
            try:
                prepared = adapter_train(args, root, seed_settings, seed, manifest, paths[-1], hashes[-1])
            except ERRORS as error:
                prepared = f"DANet adapter training blocked: {error}"
            finally:
                torch.cuda.empty_cache()
        for tag in DATASETS:
            if tag not in available:
                by_dataset_status(statuses, tag, seed, absent[tag])
                continue
            log = root / f"{tag}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            run_dataset(args, root, available[tag], paths, hashes, anchor, seed, original_seed, seed_settings, prepared, statuses, log)
            torch.cuda.empty_cache()
            render_report(seeds, statuses, args.log)
        render_report(seeds, statuses, args.log)
    if not args.plan:
        print(f"Reports: {REPORT.with_suffix('.md')}, {REPORT.with_suffix('.csv')}", flush=True)
        return int(any(entry["status"] != "completed" for entry in statuses.values()))
    return 0


class Tee:
    def __init__(self, terminal, log):
        self.terminal = terminal
        self.log = log

    def write(self, text):
        self.log.write(text)
        return self.terminal.write(text)

    def flush(self):
        self.log.flush()
        self.terminal.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Read-only inventory; do not train, infer, or report")
    parser.add_argument("--audit", action="append", default=[], metavar="DATASET=PATH")
    parser.add_argument("--sqrt-scorer", type=Path, help="Trusted original Python scorer exposing select_object_proposal")
    parser.add_argument("--mcg-root", type=Path, default=Path(os.environ.get("MCG_ROOT", Path.home() / "edgecam_tools/mcg/pre-trained")))
    parser.add_argument("--train-image-root", type=Path, default=Path(os.environ.get(
        "CASIA_V2_ROOT", Path.home() / "edgecam_data/datasets/CASIA2_corrected/casia")))
    parser.add_argument("--train-mask-root", type=Path)
    args = parser.parse_args()
    args.train_image_root = args.train_image_root.resolve()
    args.train_mask_root = (args.train_mask_root or Path(os.environ.get("CASIA_V2_MASK_ROOT", args.train_image_root / "Gt"))).resolve()
    args.mcg_root = args.mcg_root.resolve()
    args.scorer = None
    if args.sqrt_scorer:
        path = args.sqrt_scorer.resolve(strict=True)
        args.scorer = (path, sha256_file(path))
    args.audits = {}
    for item in args.audit:
        tag, separator, path = item.partition("=")
        if not separator or tag not in DATASETS or not path or tag in args.audits:
            parser.error(f"Expected one DATASET=PATH for each audit: {item}")
        args.audits[tag] = Path(path).resolve()
    if args.plan:
        return orchestrate(args)
    if not sys.platform.startswith("linux"):
        parser.error("The normal benchmark requires Ubuntu/Linux; use --plan locally")
    stable_output(ROOT)
    args.log = stable_output(ROOT / "logs" / (timestamp() + ".log"))
    with report_lock(ROOT / ".legacy_three_seeds.lock"):
        args.log.parent.mkdir(parents=True, exist_ok=True)
        with args.log.open("x", encoding="utf-8", buffering=1) as log:
            print(f"Log: {args.log}", flush=True)
            with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
                return orchestrate(args)


if __name__ == "__main__":
    raise SystemExit(main())
