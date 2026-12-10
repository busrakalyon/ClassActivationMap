"""DANet-EdgeCAM: a bounded pilot and audited, dataset-specific comparisons."""
from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader

from attention_inputs import BENCHMARKS, REPO, SOP_EQ, SOP_SETTINGS, benchmark_rows, cache_paths, paths_for
from attention_metrics import check_evaluation
from attention_selection import save_checked_json
from finer_cam_inputs import verify_cache
from hybrid_inputs import read_json, require_fields
from run_attention_benchmark import CONFIG as ATTENTION_CONFIG, stage_directory
from run_balanced_benchmark import BALANCED, OUTPUT as BALANCED_RESULTS, RESULTS, attest_balanced_run, checkpoint_series, output_for
from run_casia_benchmark import run_python, stage_output
from stream_edgecam_fusion import load_or_initialize_state, resize_native, state_path, write_csv_atomic
from train_edgecam_classifier import training_sampler

from edge_finer_research.cams.computation_profile import apply_scientific_cam_profile, verify_scientific_cam_runtime
from edge_finer_research.cams.edgecam import PaperEdgeCAM
from edge_finer_research.cams.streaming_fusion import save_state_atomic, update_streaming_max, write_npy_atomic
from edge_finer_research.config import load_toml
from edge_finer_research.data.benchmarks import under
from edge_finer_research.data.dataset import ManifestClassificationDataset, build_transforms
from edge_finer_research.data.manifest import read_manifest, sha256_file
from edge_finer_research.evaluation.metrics import pixel_metrics
from edge_finer_research.models.checkpoints import load_checkpoint, save_checkpoint_atomic
from edge_finer_research.models.danet_edgecam import DANetEdgeCAMModel, DualAttention
from edge_finer_research.models.training import build_model, seed_everything, validate
from edge_finer_research.proposals.mcg import MCGNpzProposalProvider
from edge_finer_research.proposals.sop import select_object_proposal
from edge_finer_research.reporting.provenance import atomic_json, atomic_text, fingerprint, report_lock

BASE_CONFIG = REPO / "configs/experiment1_edgecam.toml"
CONFIG = REPO / "configs/experiment_danet_edgecam.toml"
VAL_MANIFEST = REPO / "manifests/casia_v2.csv"
COVERAGE = "coverage_hifi_test"
COLUMBIA = "columbia_full"
CASIA_V1 = "casia_v1_benchmark"
CASIA_V2 = "casia_v2_val"
CASIA = (CASIA_V1, CASIA_V2)
DATASET_NAMES = {COVERAGE: "COVERAGE", COLUMBIA: "Columbia",
                 CASIA_V1: "CASIAv1 — test (örtüşme biliniyor)", CASIA_V2: "CASIAv2 — doğrulama (test değil)"}
OUTPUT_PREFIXES = {COVERAGE: "08_danet", COLUMBIA: "08_danet_columbia",
                   CASIA_V1: "08_danet_casia_v1_benchmark", CASIA_V2: "08_danet_casia_v2_val"}
METHODS = {"paper_edgecam": "EdgeCAM", "gda_cecam": "GDA-CECAM", "danet_edgecam": "DANet-EdgeCAM"}


def model_from_checkpoint(shared, options, path=None):
    base = build_model(shared, pretrained=False)
    if path is not None:
        base.load_state_dict(load_checkpoint(path)["model_state"], strict=True)
    return DANetEdgeCAMModel(base, chunk_size=options["pam_query_chunk_size"])


def extractor_for(model, shared):
    size = shared["experiment"]["image_size"]
    options = shared["edgecam"]
    return PaperEdgeCAM(model, model.resolve_target_layer(shared["model"]["target_layer"]),
                        epsilon=options["epsilon"], apply_relu=options["final_relu"],
                        normalize=options["normalize"], output_size=(size, size))


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def memory(device):
    if device.type != "cuda":
        return None
    return {"allocated_bytes": torch.cuda.max_memory_allocated(device),
            "reserved_bytes": torch.cuda.max_memory_reserved(device)}


def implementation():
    files = [Path(__file__).resolve(), REPO / "src/edge_finer_research/models/danet_edgecam.py",
             REPO / "src/edge_finer_research/cams/edgecam.py"]
    return fingerprint({path.relative_to(REPO).as_posix(): sha256_file(path) for path in files})


def pilot(shared, options, device, batch_size, base=None):
    seed_everything(options["seed"])
    model = model_from_checkpoint(shared, options, base).to(device)
    optimizer = torch.optim.AdamW(model.attention.parameters(), lr=options["learning_rate"])
    size = shared["experiment"]["image_size"]
    x = torch.randn(batch_size, 3, size, size, device=device)
    labels = torch.arange(batch_size, device=device) % 2
    if base is None:
        # Random EfficientNet with uncalibrated BN gives near-zero frozen features.
        # Calibrate only the synthetic fixture; never alter a real checkpoint.
        model.base.train()
        for module in model.base.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.momentum = 1.0
        with torch.no_grad():
            model.forward_logits(x)
        model.eval()
    grads, shapes = {}, {}
    def record(name):
        def hook(_module, _args, output):
            shapes[name] = list(output.shape)
        return hook
    hooks = [getattr(model.attention, key).register_forward_hook(record(key)) for key in ("pam", "cam")]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    try:
        model.train()
        for _ in range(2):  # Zero scales first learn; PAM Q/K/V receive gradients on step 2.
            optimizer.zero_grad(set_to_none=True)
            logits = model.forward_train(x, labels)
            loss = nn.functional.cross_entropy(logits, labels)
            loss.backward()
            for name, parameter in model.attention.named_parameters():
                if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                    raise RuntimeError(f"Missing/nonfinite pilot gradient: {name}")
                grads[name] = float(parameter.grad.norm().detach())
            if not torch.isfinite(loss) or not any(grads.values()):
                raise RuntimeError("Pilot loss/gradients are invalid")
            optimizer.step()
        if not all(grads[name] > 0 for name in ("pam.scale", "cam.scale", "pam.query.weight",
                                                "pam.key.weight", "pam.value.weight")):
            raise RuntimeError(f"Both branches and PAM projections must receive gradients: {grads}")
        if not {"pam", "cam"} <= shapes.keys():
            raise RuntimeError("Both attention branches must run")
        attention_shapes = dict(shapes)
        sync(device)
        train_peak = memory(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model.eval()
        with extractor_for(model, shared) as extractor:
            cam = extractor.extract(x[:1].detach().requires_grad_(True), 1).maps
        sync(device)
        if (tuple(cam.shape) != (1, size, size) or not torch.isfinite(cam).all()
                or float(cam.max()) <= 0 or float(cam.min()) < 0 or float(cam.max()) > 1):
            raise RuntimeError("Pilot EdgeCAM is empty, invalid, or unnormalized")
        return {"status": "passed", "synthetic_images": True, "batch_size": batch_size, "device": str(device),
                "fixture_bn_calibrated": base is None,
                "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "base_checkpoint_sha256": sha256_file(base) if base else None, "config_sha256": sha256_file(CONFIG),
                "implementation_sha256": implementation(),
                "attention_shapes": attention_shapes, "gradient_l2": grads, "loss": float(loss.detach()),
                "learned_scales": {name: float(getattr(model.attention, name).scale.detach()) for name in ("pam", "cam")},
                "cam_shape": list(cam.shape), "cam_nonzero_pixels": int(torch.count_nonzero(cam)),
                "peak_train_cuda": train_peak, "peak_cam_cuda": memory(device),
                "seconds": time.perf_counter() - start}
    finally:
        for hook in hooks:
            hook.remove()


def train_adapters(shared, options, args, base, base_hash, device, *, balanced=True, shared_config=BASE_CONFIG):
    manifest = args.train_manifest.resolve()
    rows = read_manifest(manifest)
    train, val = ([row for row in rows if row.split == split] for split in ("train", "val"))
    if not train or not val or len({row.sample_id for row in train + val}) != len(train + val):
        raise ValueError("Expected unique, nonempty CASIAv2 train and val splits")
    root = args.train_image_root.resolve(strict=True)
    if any(row.label not in (0, 1) or not under(root, row.image_relpath).is_file() for row in train + val):
        raise ValueError("Missing CASIAv2 image or invalid image-level label")
    if {row.label for row in val} != {0, 1}:
        raise ValueError("CASIAv2 val must contain both classes")
    contract = {"train_manifest": str(manifest), "train_manifest_sha256": sha256_file(manifest),
                "base_checkpoint_sha256": base_hash, "config_sha256": sha256_file(CONFIG),
                "shared_config_sha256": sha256_file(shared_config), "implementation_sha256": implementation(),
                "image_root": str(root), "train_samples": len(train), "val_samples": len(val),
                "settings": options, "pixel_masks_read_for_training": False, "torch": str(torch.__version__),
                "gpu": torch.cuda.get_device_name(device)}
    if not balanced:
        contract["training_sampler"] = "uniform_shuffle"
    output = args.output_root / "adapter_training"
    save_checked_json(output / "contract.json", contract)
    contract_hash = fingerprint(contract)
    seed_everything(options["seed"])
    model = model_from_checkpoint(shared, options, base).to(device)
    optimizer = torch.optim.AdamW(model.attention.parameters(), lr=options["learning_rate"],
                                  weight_decay=options["weight_decay"])
    validation = DataLoader(ManifestClassificationDataset(val, root, build_transforms(shared, train=False)),
                            batch_size=options["batch_size"], shuffle=False)
    dataset = ManifestClassificationDataset(train, root, build_transforms(shared, train=True))
    paths = []
    for epoch in range(1, options["epochs"] + 1):
        path = output / "checkpoints" / f"epoch_{epoch:03d}.pt"
        paths.append(path)
        if path.is_file():
            state = load_checkpoint(path, map_location=device)
            require_fields(state, {"epoch": epoch, "contract_sha256": contract_hash}, str(path))
            model.attention.load_state_dict(state["model_state"], strict=True)
            optimizer.load_state_dict(state["optimizer_state"])
            atomic_json(output / f"epoch_{epoch:03d}.json", state["metrics"])
            continue
        if any(entry != path and entry.name > path.name for entry in path.parent.glob("epoch_*.pt")):
            raise RuntimeError(f"Partial adapter checkpoints have a gap: {path}")
        start = time.perf_counter()
        seed = options["seed"] + epoch - 1
        seed_everything(seed)
        sampler, _ = training_sampler(train, balanced=balanced, seed=seed)
        loader = DataLoader(dataset, batch_size=options["batch_size"], sampler=sampler, shuffle=sampler is None)
        total = 0.0
        model.train()
        for images, labels, _ in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model.forward_train(images.to(device), labels.to(device))
            loss = nn.functional.cross_entropy(logits, labels.to(device))
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite training loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(labels)
        measured = validate(model, validation, device)
        sync(device)
        stats = {"epoch": epoch, "train_loss": total / len(train), "val": measured,
                 "seconds": time.perf_counter() - start}
        save_checkpoint_atomic({"epoch": epoch, "contract_sha256": contract_hash,
                                "model_state": model.attention.state_dict(), "optimizer_state": optimizer.state_dict(),
                                "metrics": stats}, path)
        atomic_json(output / f"epoch_{epoch:03d}.json", stats)
        print("Adapter epoch", epoch, stats, flush=True)
    return paths


def benchmark_inputs(args):
    args.results_root = args.baseline_root
    args.shared_results_root = RESULTS
    ledger = args.baseline_root / "00_metadata/baseline_bootstrap" / f"{args.dataset}.json"
    if args.dataset in (COLUMBIA, CASIA_V1):
        # Default to the exact audit used by the existing balanced EdgeCAM run.
        explicit = args.columbia_audit if args.dataset == COLUMBIA else args.casia_audit
        args.audit = (explicit or Path(read_json(ledger)["source_audit"]["path"])).resolve()
    else:
        args.audit = args.coverage_audit.resolve() if args.coverage_audit else None
    args.coverage_review_sha256 = None
    manifest, images, masks, split, scope, tag, audit = paths_for(args)
    rows, _, identities = benchmark_rows(args, manifest, images, masks, split, scope, audit)
    proposals, metadata = cache_paths(args, tag)
    cache = verify_cache(rows, images, proposals, metadata, args.mcg_root)
    ground_truth = {sid: record["gt_sha256"] for sid, record in identities.items() if record["gt_sha256"] is not None}
    if len(ground_truth) != BENCHMARKS[args.dataset][1]:
        missing = next(row.sample_id for row in rows if row.label == 1 and row.sample_id not in ground_truth)
        raise ValueError(f"{manifest}: incomplete fake GT cohort (first missing: {missing}; mask root: {masks})")
    gt_hash = fingerprint(ground_truth)
    checkpoints = checkpoint_series(args.checkpoint_dir)
    hashes = [sha256_file(path) for path in checkpoints]
    require_fields(read_json(args.baseline_root / "02_edgecam/casia_v2_val/run_metadata.json"),
                   {"status": "completed", "split": "val", "checkpoint_sha256": hashes,
                    "manifest_sha256": sha256_file(args.train_manifest)},
                   "Balanced CASIAv2 initialization/train-manifest reference")
    recorded = read_json(ledger)
    require_fields(recorded, {"mcg_cache": cache, "image_gt_sha256": fingerprint(identities),
                              "manifest_sha256": sha256_file(manifest), "checkpoint_sha256": hashes,
                              "pixel_scope": scope,
                              **({"source_audit": {"path": str(audit), "sha256": sha256_file(audit)}} if audit else {})},
                   str(ledger))
    parents = {}
    for method in ("paper_edgecam", "gda_cecam"):
        parent = output_for(args.baseline_root, method, args.dataset)
        attest_balanced_run(parent, args, method, rows, split, hashes, manifest)
        info = read_json(parent / "run_metadata.json")
        require_fields(info, {"batch_size": 1, "dtype": "float32", "normalize": True, "final_relu": True,
                              "fusion": "gated_streaming_pixelwise_max"}, str(parent))
        require_fields(info["computation_profile"]["actual_backend"], {
            "cuda_autocast_enabled": False, "cuda_matmul_allow_tf32": False, "cudnn_allow_tf32": False,
            "deterministic_algorithms": True,
        }, f"{parent} computation profile")
        if method == "gda_cecam":
            require_fields(info, {"proposal_cache_sha256": cache["sample_npz_and_metadata_sha256"],
                                  "image_gt_set_sha256": fingerprint(identities),
                                  "config_sha256": sha256_file(ATTENTION_CONFIG)}, str(parent))
        else:
            require_fields(info, {"config_sha256": sha256_file(BASE_CONFIG)}, str(parent))
        parents[method] = parent
        verify_evaluation(parent, manifest, rows, split, scope, gt_hash, metadata)
    return manifest, images, masks, split, scope, rows, identities, proposals, metadata, cache, gt_hash, checkpoints[-1], hashes[-1], parents


def coverage_adapters(root, options, base_hash):
    """Verify the archived training contract and the five files used by COVERAGE."""
    if options["epochs"] != 5:
        raise ValueError("Inference must reuse exactly the five existing COVERAGE adapter checkpoints")
    contract_file = root / "contract.json"
    training = read_json(contract_file)
    expected = {"base_checkpoint_sha256": base_hash, "config_sha256": sha256_file(CONFIG),
                "shared_config_sha256": sha256_file(BASE_CONFIG)}
    require_fields(training, {**expected, "settings": options, "pixel_masks_read_for_training": False}, str(contract_file))
    paths, digests = [], []
    adapter = DualAttention(320, options["pam_query_chunk_size"])
    for epoch in range(1, 6):
        path = root / "checkpoints" / f"epoch_{epoch:03d}.pt"
        digest = sha256_file(path)
        sidecar = path.with_suffix(".pt.sha256")
        if sidecar.read_text(encoding="ascii").strip() != f"{digest}  {path.name}":
            raise ValueError(f"Adapter checksum mismatch: {path} (record: {sidecar})")
        checkpoint = load_checkpoint(path)
        require_fields(checkpoint, {"epoch": epoch, "contract_sha256": fingerprint(training)}, str(path))
        adapter.load_state_dict(checkpoint["model_state"], strict=True)
        if not all(torch.isfinite(tensor).all() for tensor in adapter.state_dict().values()):
            raise ValueError(f"Nonfinite adapter weights: {path}")
        paths.append(path)
        digests.append(digest)
    source = root.parent / COVERAGE
    require_fields(read_json(source / "completed.json"), {"status": "completed", "total_epochs": 5}, str(source))
    require_fields(read_json(source / "run_metadata.json"), {
        **expected, "status": "completed", "cam_provider": "danet_edgecam", "adapter_checkpoint_sha256": digests,
    }, str(source))
    return paths, {"coverage_cam_directory": str(source), "training_contract_sha256": sha256_file(contract_file),
                   "checkpoint_sha256": digests, "trained_in_this_run": False}


def columbia_adapters(root, columbia_root, options, base_hash):
    paths, source = coverage_adapters(root, options, base_hash)
    cam = columbia_root / COLUMBIA
    require_fields(read_json(cam / "completed.json"),
                   {"status": "completed", "samples": 363, "total_epochs": 5}, str(cam / "completed.json"))
    metadata_file = cam / "run_metadata.json"
    metadata = read_json(metadata_file)
    require_fields(metadata, {"status": "completed", "split": "test", "cam_provider": "danet_edgecam",
                              "base_checkpoint_sha256": base_hash,
                              "config_sha256": sha256_file(CONFIG), "shared_config_sha256": sha256_file(BASE_CONFIG),
                              "adapter_checkpoint_sha256": source["checkpoint_sha256"]}, str(metadata_file))
    return paths, {**source, "columbia_run_metadata": str(metadata_file),
                   "columbia_run_metadata_sha256": sha256_file(metadata_file)}


def verify_evaluation(cam, manifest, rows, split, scope, gt_hash, metadata):
    directory, sop = stage_directory(cam, "evaluation"), stage_directory(cam, "")
    for path in (directory / "metrics.json", directory / "per_image.csv", directory / "evaluation_provenance.json",
                 sop / "selection_index.csv", cam / "image_predictions.csv"):
        if not path.is_file():
            raise FileNotFoundError(f"Required evaluation artifact is missing: {path}")
    require_fields(read_json(sop / "completed.json"), {
        **SOP_SETTINGS, "status": "completed", "samples": len(rows), "split": split,
        "scoring": SOP_EQ, "proposal_metadata_dir": str(metadata),
    }, str(sop))
    metrics, protocol, ground_truth, binding, pixels = check_evaluation(directory, cam, sop, manifest, rows, split)
    if (binding != "hash_bound" or ground_truth != gt_hash
            or protocol.get("pixel_scope") != scope or protocol.get("mask_foreground") != "nonzero"
            or protocol.get("pixel_aggregation") != "macro_per_image"):
        raise ValueError(f"Incomparable evaluation/GT: {directory}")
    return metrics, pixels


def stream_maps(shared, options, args, device, cam, rows, images, base, paths, contract):
    size = shared["experiment"]["image_size"]
    states = cam / ".streaming_state"
    save_checked_json(states / "run_contract.json", contract)
    done = cam / "completed.json"
    if done.is_file():
        return read_json(done)["new_cam_seconds"]
    dataset = ManifestClassificationDataset(rows, images, build_transforms(shared, train=False))
    model = model_from_checkpoint(shared, options, base).to(device)
    gate = shared["edgecam"]["classification_gate"]
    progress_path = states / "timing.json"
    time_log = read_json(progress_path) if progress_path.is_file() else {}
    for index, path in enumerate(paths):
        start = time.perf_counter()
        model.attention.load_state_dict(load_checkpoint(path)["model_state"], strict=True)
        model.eval()
        with extractor_for(model, shared) as extractor:
            for position, row in enumerate(rows):
                target = state_path(states, row.sample_id)
                state = load_or_initialize_state(target, row, image_size=size, checkpoint_index=index)
                if state.processed_checkpoint_count > index:
                    continue
                image = dataset[position][0].unsqueeze(0).to(device).requires_grad_(True)
                verify_scientific_cam_runtime(model, image)
                result = extractor.extract(image, 1)
                score = float(result.logits.softmax(dim=1)[0, 1])
                updated = update_streaming_max(state, result.maps[0].cpu().numpy(), valid=score >= gate,
                                               logits=result.logits[0].cpu().numpy(),
                                               predicted_class=int(result.predicted_classes[0]), fake_score=score)
                save_state_atomic(target, updated, sample_id=row.sample_id)
        sync(device)
        if str(index) not in time_log:
            time_log[str(index)] = time.perf_counter() - start
            atomic_json(progress_path, time_log)
    predictions = []
    for row in rows:
        state = load_or_initialize_state(state_path(states, row.sample_id), row, image_size=size,
                                         checkpoint_index=len(paths))
        if state.processed_checkpoint_count != len(paths):
            raise RuntimeError(f"Incomplete DANet CAM: {row.sample_id}")
        fused = resize_native(state.map, row)
        write_npy_atomic(cam / f"{row.sample_id}.npy", fused)
        write_npy_atomic(cam / f"{row.sample_id}__pre_sop.npy", fused >= options["pre_sop_pixel_threshold"])
        atomic_json(cam / f"{row.sample_id}.json", {"valid_epochs": state.valid_count, "total_epochs": len(paths)})
        predictions.append({"sample_id": row.sample_id, "label": row.label,
                            "predicted_label": state.predicted_class, "fake_score": state.fake_score})
    write_csv_atomic(cam / "image_predictions.csv", predictions)
    atomic_json(cam / "run_metadata.json", {"status": "completed", "cam_provider": "danet_edgecam", **contract})
    seconds = math.fsum(time_log.values())
    atomic_json(done, {"status": "completed", "samples": len(rows), "total_epochs": len(paths), "new_cam_seconds": seconds})
    return seconds


def timed_sop_replay(cam, rows, masks, proposals, per_image):
    """Uniform read-only timing scope, with old and new stored masks cross-checked."""
    provider = MCGNpzProposalProvider(proposals, expected_count=50)
    sop = stage_directory(cam, "")
    elapsed = 0.0
    for row in rows:
        sid = row.sample_id
        start = time.perf_counter()
        heatmap = np.load(cam / f"{sid}.npy", allow_pickle=False)
        if heatmap.dtype != np.float32 or heatmap.shape != (row.height, row.width) or not np.isfinite(heatmap).all():
            raise ValueError(f"Invalid fused CAM: {cam}/{sid}")
        proposal = select_object_proposal(heatmap, provider.get_for_shape(sid, height=row.height, width=row.width),
                                          expected_count=50, kernel_size=3, iterations=1)
        measured = None
        if sid in per_image:
            with Image.open(under(masks, row.mask_relpath)) as source:
                measured = pixel_metrics(np.asarray(source.convert("L")) > 0, proposal.mask)
        elapsed += time.perf_counter() - start
        if not np.array_equal(proposal.mask, np.load(sop / f"{sid}__post_sop.npy", allow_pickle=False)):
            raise ValueError(f"Stored SOP mask differs from replay: {cam}/{sid}")
        if measured and any(getattr(measured, field) != int(per_image[sid][field]) for field in ("tp", "tn", "fp", "fn")):
            raise ValueError(f"Stored pixel counts differ from replay: {cam}/{sid}")
    return elapsed


def compare(args, shared, options, inputs, device, reused_adapters=None):
    if args.dataset != COVERAGE and reused_adapters is None:
        raise ValueError(f"{args.dataset} is inference-only and requires verified adapters")
    manifest, images, masks, split, scope, rows, identities, proposals, metadata, cache, gt, base, base_hash, parents = inputs
    if reused_adapters is None:
        pilot_record = read_json(args.pilot_report)
        require_fields(pilot_record, {
            "status": "passed", "device": str(device), "gpu_name": torch.cuda.get_device_name(device),
            "base_checkpoint_sha256": base_hash, "config_sha256": sha256_file(CONFIG),
            "implementation_sha256": implementation(),
        }, "GPU pilot")
        if pilot_record["batch_size"] < options["batch_size"]:
            raise ValueError("GPU pilot must run at least the planned adapter batch size")
    with report_lock(args.output_root / ".danet.lock"):
        paths, source = reused_adapters if reused_adapters is not None else (
            train_adapters(shared, options, args, base, base_hash, device), None)
        profile = apply_scientific_cam_profile(device, batch_size=1)
        cam = args.output_root / args.dataset
        contract = {"manifest_sha256": sha256_file(manifest), "manifest_path": str(manifest), "split": split,
                    "image_gt_set_sha256": fingerprint(identities), "proposal_cache": cache,
                    "config_sha256": sha256_file(CONFIG), "shared_config_sha256": sha256_file(BASE_CONFIG),
                    "implementation_sha256": implementation(), "base_checkpoint_sha256": base_hash,
                    "adapter_checkpoint_sha256": [sha256_file(path) for path in paths],
                    "classification_gate": shared["edgecam"]["classification_gate"],
                    "target_layer": shared["model"]["target_layer"], "computation_profile": profile}
        if source:
            require_fields(source, {"checkpoint_sha256": contract["adapter_checkpoint_sha256"]}, "COVERAGE adapters")
            contract["adapter_source"] = source
        streaming_options = options
        if args.dataset in CASIA:
            edge_metadata_path = parents["paper_edgecam"] / "run_metadata.json"
            threshold = read_json(edge_metadata_path).get("final_threshold")
            if type(threshold) not in (int, float) or not 0 < threshold <= 1:
                raise ValueError(f"Missing or invalid pre-SOP pixel threshold: {edge_metadata_path}")
            streaming_options = {**options, "pre_sop_pixel_threshold": threshold}
            contract.update(dataset=args.dataset, mask_scope=scope, sop_settings={**SOP_SETTINGS, "scoring": SOP_EQ},
                            pre_sop_pixel_threshold=threshold)
        cam_seconds = stream_maps(shared, streaming_options, args, device, cam, rows, images, base, paths, contract)
        sop, evaluation = stage_directory(cam, ""), stage_directory(cam, "evaluation")
        common = ["--manifest", manifest, "--split", split]
        if not (sop / "completed.json").is_file():
            run_python("apply_sop.py", *common, "--fused-cam-dir", cam, "--proposal-dir", proposals,
                       "--proposal-metadata-dir", metadata, "--proposal-format", "mcg_hwk", "--output-dir", sop,
                       "--expected-count", SOP_SETTINGS["expected_count"], "--kernel-size", SOP_SETTINGS["kernel_size"],
                       "--iterations", SOP_SETTINGS["morphology_iterations"],
                       "--recover-interrupted", *(["--resume"] if sop.exists() else []))
        stage_output(evaluation, "evaluation_provenance.json", True, "evaluate.py", *common, "--mask-root", masks,
                     "--prediction-dir", sop, "--image-predictions", cam / "image_predictions.csv",
                     "--prediction-suffix", "__post_sop.npy", "--pixel-scope", scope,
                     "--strict-benchmark", "--report-provenance", log=args.output_root / "evaluate.log")
        statistics, per_image = {}, {}
        expected_pixels = {row.sample_id for row in rows if row.label == 1}
        real_count, fake_count = BENCHMARKS[args.dataset]
        if len(rows) != real_count + fake_count or len(expected_pixels) != fake_count:
            raise ValueError(f"Unexpected cohort size: {args.dataset}")
        for method, path in {**parents, "danet_edgecam": cam}.items():
            results, pixels = verify_evaluation(path, manifest, rows, split, scope, gt, metadata)
            if pixels.keys() != expected_pixels:
                raise ValueError(f"Incorrect pixel sample IDs: {method}/{args.dataset}")
            per_image[method] = pixels
            statistics[method] = {"pixel_f1": results["pixel_f1"], "iou": results["iou"],
                                  "pixel_samples": len(pixels), "metrics_path": str(stage_directory(path, "evaluation") / "metrics.json"),
                                  "sop_pixel_seconds": (timed_sop_replay(path, rows, masks, proposals, pixels)
                                                        if args.dataset == COVERAGE else None)}
        paired = [{"sample_id": sid, **{
            f"danet_minus_{method}": float(per_image["danet_edgecam"][sid]["pixel_f1"]) - float(per_image[method][sid]["pixel_f1"])
            for method in parents}} for sid in per_image["danet_edgecam"]]
        write_csv_atomic(args.output_root / "paired_pixel_f1.csv", paired)
        deltas = {key: {"mean": fmean(row[key] for row in paired),
                        "higher": sum(row[key] > 0 for row in paired), "tie": sum(row[key] == 0 for row in paired),
                        "lower": sum(row[key] < 0 for row in paired)} for key in paired[0] if key != "sample_id"}
        train_seconds = None if source else math.fsum(load_checkpoint(path)["metrics"]["seconds"] for path in paths)
        atomic_json(args.output_root / "comparison.json", {"dataset": args.dataset, "split": split,
                    "previously_inspected": True,
                    "image_samples": len(rows), "pixel_samples": len(expected_pixels),
                    "metrics": statistics, "paired_pixel_f1": deltas, "danet_train_seconds": train_seconds,
                    "danet_recorded_cam_seconds": cam_seconds, "protocol": contract,
                    "timing_scope": ("same read-only SOP plus pixel scoring replay, including reads; excludes CAM/MCG/training"
                                     if args.dataset == COVERAGE else None)})
        lines = [f"# {DATASET_NAMES[args.dataset]}" + (" — daha önce incelenmiş test kümesi" if split == "test" else ""), "",
                 f"{len(rows)} görüntü; piksel metrikleri aynı {len(expected_pixels)} manipüle görüntü üzerinde.", ""]
        if args.dataset == COVERAGE:
            lines += ["| Yöntem | P-F1 | IoU | SOP + piksel değerlendirme (s) |", "|---|---:|---:|---:|"]
        else:
            lines += ["| Yöntem | P-F1 | IoU |", "|---|---:|---:|"]
        for method, label in METHODS.items():
            result = statistics[method]
            line = f"| {label} | {result['pixel_f1']:.6f} | {result['iou']:.6f} |"
            if args.dataset == COVERAGE:
                line += f" {result['sop_pixel_seconds']:.2f} |"
            lines.append(line)
        lines.append("")
        if args.dataset == COVERAGE:
            lines.append("Süreler aynı salt-okunur SOP tekrarının süreleridir; disk cache'i etkileyebilir.")
        lines += [("DANet yeni eğitim yapmadı; Columbia'da kullanılan beş adaptör yeniden kullanıldı."
                   if args.dataset in CASIA else
                   "DANet yeni eğitim yapmadı; COVERAGE'ın beş adaptör checkpoint'i yeniden kullanıldı."
                   if source else f"DANet ek eğitim: {train_seconds:.1f} s."),
                  f"DANet kayıtlı CAM süresi: {cam_seconds:.1f} s (kesintili adım eksik olabilir).",
                  "DANet: donmuş epoch 100 + 5 adaptör checkpoint'i; referanslar 100 CNN checkpoint'i.",
                  f"Eşleştirilmiş P-F1 (DANet − EdgeCAM): {deltas['danet_minus_paper_edgecam']['mean']:+.6f}.",
                  f"Eşleştirilmiş P-F1 (DANet − GDA): {deltas['danet_minus_gda_cecam']['mean']:+.6f}.",
                  "Görüntü başına farklar: paired_pixel_f1.csv."]
        atomic_text(args.output_root / "comparison.md", "\n".join(lines) + "\n")
        print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "verify-only", "coverage", "columbia", "casia"))
    parser.add_argument("--dataset", choices=tuple(DATASET_NAMES), help="Dataset for verify-only or casia")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--pilot-batch", type=int, default=2)
    parser.add_argument("--pilot-base", type=Path)
    parser.add_argument("--pilot-report", type=Path)
    parser.add_argument("--baseline-root", type=Path, default=BALANCED_RESULTS)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path, default=BALANCED)
    parser.add_argument("--coverage-audit", type=Path)
    parser.add_argument("--columbia-audit", type=Path, help="Defaults to the balanced benchmark's recorded audit")
    parser.add_argument("--casia-audit", type=Path, help="CASIAv1 receipt; defaults to the balanced benchmark's audited source")
    parser.add_argument("--adapter-root", type=Path, default=RESULTS / "08_danet/adapter_training")
    parser.add_argument("--columbia-root", type=Path, default=RESULTS / "08_danet_columbia",
                        help="Completed Columbia DANet output whose weights CASIA must reuse")
    parser.add_argument("--mcg-root", type=Path, default=Path.home() / "edgecam_tools/mcg/pre-trained")
    parser.add_argument("--train-manifest", type=Path, default=VAL_MANIFEST)
    parser.add_argument("--train-image-root", type=Path, default=Path.home() / "edgecam_data/datasets/CASIA2_corrected/casia")
    args = parser.parse_args()
    if args.stage == "casia" and args.dataset not in CASIA:
        parser.error("casia requires --dataset casia_v1_benchmark or --dataset casia_v2_val")
    if args.dataset is not None and args.stage not in ("verify-only", "casia"):
        parser.error("--dataset is only supported for verify-only or casia")
    args.dataset = args.dataset or (COLUMBIA if args.stage == "columbia" else COVERAGE)
    output_prefix = OUTPUT_PREFIXES[args.dataset]
    args.output_root = args.output_root or RESULTS / output_prefix
    args.baseline_root = args.baseline_root.resolve()
    args.checkpoint_dir = args.checkpoint_dir.absolute()
    args.output_root = args.output_root.absolute()
    if (args.output_root.parent != RESULTS or not args.output_root.name.startswith(output_prefix)
            or args.output_root != args.output_root.resolve()):
        parser.error(f"Use a separate, nonlinked results/{output_prefix}* output directory")
    if any(args.output_root.name.startswith(prefix) and tag != args.dataset
           for tag, prefix in OUTPUT_PREFIXES.items() if tag != COVERAGE):
        parser.error("Output destination belongs to another dataset")
    for path in (args.output_root / "adapter_training", args.output_root / args.dataset,
                 *(stage_directory(args.output_root / args.dataset, s) for s in ("", "evaluation"))):
        if path != path.resolve():
            parser.error(f"Linked output directory: {path}")
    device = torch.device(args.device)
    shared, options = load_toml(BASE_CONFIG), load_toml(CONFIG)["adapter"]
    inputs, reused_adapters = None, None
    if args.stage != "pilot":
        try:
            inputs = benchmark_inputs(args)
            if args.dataset != COVERAGE:
                adapter_root = args.adapter_root.resolve()
                if adapter_root.is_relative_to(args.output_root):
                    raise ValueError(f"Adapter inputs must be outside dataset outputs: {adapter_root}")
                if args.dataset in CASIA:
                    columbia_root = args.columbia_root.resolve()
                    if columbia_root == args.output_root or columbia_root.is_relative_to(args.output_root):
                        raise ValueError(f"Columbia inputs must be outside CASIA outputs: {columbia_root}")
                    reused_adapters = columbia_adapters(adapter_root, columbia_root, options, inputs[-2])
                else:
                    reused_adapters = coverage_adapters(adapter_root, options, inputs[-2])
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            parser.exit(2, f"{DATASET_NAMES[args.dataset]} preflight blocked: {error}\n")
        if args.stage == "verify-only":
            print(f"Verified {DATASET_NAMES[args.dataset]} MCG/cache, EdgeCAM and GDA-CECAM; no proposals generated.")
            print(f"Base: {inputs[-3]}, SHA256: {inputs[-2]}")
            if reused_adapters:
                for path, digest in zip(reused_adapters[0], reused_adapters[1]["checkpoint_sha256"], strict=True):
                    print(f"Adapter: {path}, SHA256: {digest}")
            return
    if device.type == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA unavailable; only pilot supports --device cpu")
        if os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8") != ":4096:8":
            parser.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
        apply_scientific_cam_profile(device, batch_size=1)
    if args.stage == "pilot":
        if args.pilot_batch < 2:
            parser.error("Pilot requires at least two synthetic images")
        stats = pilot(shared, options, device, args.pilot_batch, args.pilot_base)
        print(stats, flush=True)
        if args.pilot_report:
            destination = args.pilot_report.absolute()
            if not destination.is_relative_to(args.output_root) or destination.exists() or destination != destination.resolve():
                parser.error("Use a new --pilot-report under --output-root")
            atomic_json(destination, stats)
        return
    if device.type != "cuda" or (args.dataset == COVERAGE and args.pilot_report is None):
        parser.error("Inference requires CUDA; new COVERAGE training also requires --pilot-report")
    try:
        compare(args, shared, options, inputs, device, reused_adapters=reused_adapters)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(2, f"{DATASET_NAMES[args.dataset]} comparison blocked: {error}\n")


if __name__ == "__main__":
    main()
