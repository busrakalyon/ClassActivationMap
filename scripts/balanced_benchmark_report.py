"""Read-only operating points and old/new comparisons for the balanced benchmark."""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from math import inf, nextafter
from pathlib import Path

from attention_inputs import BENCHMARKS
from attention_metrics import check_evaluation
from bootstrap_attention_baselines import METHODS
from finer_cam_inputs import read_predictions
from hybrid_inputs import read_json, require_fields
from run_attention_benchmark import PRIMARY, stage_directory

from edge_finer_research.data.manifest import read_manifest, sha256_file
from edge_finer_research.evaluation.metrics import combined_f1, image_metrics
from edge_finer_research.reporting.provenance import atomic_json, atomic_text, fingerprint

VAL = "casia_v2_val"
METHOD_DIRS = {**METHODS, **{method: f"07_attention/{method}" for method in PRIMARY}}
DISPLAY = dict(zip(METHOD_DIRS, ("EdgeCAM", "Finer-CAM", "Map Average", "Contrastive EdgeCAM", "SG-CECAM", "GDA-CECAM"),
                   strict=True))


def select_threshold(predictions):
    """Optimize paper I-F1 with exact ties; predict fake iff score >= threshold."""
    positive = sum(row["label"] for row in predictions)
    negative = len(predictions) - positive
    if not positive or not negative:
        raise ValueError("Operating point selection requires both classes in validation")
    counts = {label: Counter(row["fake_score"] for row in predictions if row["label"] == label) for label in (0, 1)}
    scores = sorted(counts[0].keys() | counts[1].keys(), reverse=True)
    best = (Fraction(0), negative, nextafter(scores[0], inf))
    tp, tn = 0, negative
    for score in scores:
        tp += counts[1][score]
        tn -= counts[0][score]
        denominator = tp * negative + tn * positive
        candidate = (Fraction(2 * tp * tn, denominator) if denominator else Fraction(0), tn, score)
        best = max(best, candidate)
    return best[2]


def decision_metrics(predictions, threshold=None, pixel_f1=None):
    labels = [row["label"] for row in predictions]
    scores = [row["fake_score"] for row in predictions]
    decisions = [row["predicted_label"] for row in predictions] if threshold is None else [
        int(score >= threshold) for score in scores
    ]
    result = image_metrics(labels, decisions, scores)
    both = set(labels) == {0, 1}
    return {
        "image_samples": len(predictions), "image_f1": result.paper_f1 if both else None,
        "image_auc": result.auc if both else None,
        "c_f1": combined_f1(result.paper_f1, pixel_f1) if both and pixel_f1 is not None else None,
        "sensitivity": result.sensitivity if 1 in labels else None,
        "specificity": result.specificity if 0 in labels else None,
        "tp": result.tp, "tn": result.tn, "fp": result.fp, "fn": result.fn,
    }


def linked_predictions(cam, rows, manifest, split, checkpoints=None):
    metadata = read_json(cam / "run_metadata.json")
    require_fields(metadata, {"status": "completed", "split": split, "samples": len(rows),
                              "manifest_sha256": sha256_file(manifest)}, str(cam))
    hashes = metadata.get("checkpoint_sha256")
    if (not isinstance(hashes, list) or len(hashes) != 100
            or any(not isinstance(value, str) or len(value) != 64 or
                   any(c not in "0123456789abcdef" for c in value) for value in hashes)):
        raise ValueError(f"Missing 100-checkpoint provenance: {cam}")
    if checkpoints is not None and hashes != checkpoints:
        raise ValueError(f"Different checkpoint set: {cam}")
    csv_path = cam / "image_predictions.csv"
    return read_predictions(csv_path, rows), metadata, sha256_file(csv_path)


def operating_point(cam, manifest, checkpoints=None):
    rows = [row for row in read_manifest(manifest) if row.split == "val"]
    predictions, metadata, csv_hash = linked_predictions(cam, rows, manifest, "val", checkpoints)
    threshold = select_threshold(predictions)
    return {
        "selection": "CASIAv2 val max harmonic_mean(sensitivity,specificity), tie higher specificity",
        "comparison": ">=", "threshold": threshold, "manifest_sha256": sha256_file(manifest),
        "checkpoint_set_sha256": fingerprint(metadata["checkpoint_sha256"]),
        "validation_prediction_sha256": csv_hash, "validation_default": decision_metrics(predictions),
        "validation_selected": decision_metrics(predictions, threshold),
    }


def localization_protocol(cam_metadata, sop_metadata, method):
    # Deliberately do not compare checkpoint hashes across models. Match the rest
    # of the protocol, including the shared MCG content digest where available.
    common = ("image_size", "positive_class", "dtype", "normalize", "final_relu",
              "classification_gate", "fusion")
    cam = {key: cam_metadata.get(key) for key in common}
    cam["config"] = cam_metadata.get("config_sha256")
    cam["method"] = cam_metadata.get("cam_provider")
    cam["method_parameters"] = cam_metadata.get("method_parameters")
    cam["base_config"] = cam_metadata.get("shared_config_sha256", cam["config"] if method == "paper_edgecam" else None)
    sop = {key: sop_metadata.get(key) for key in (
        "scoring", "expected_count", "proposal_format", "kernel_size", "morphology_iterations",
        "ground_truth_used_for_selection", "image_label_used_for_selection", "proposal_metadata_dir",
    )}
    return {"cam": cam, "sop": sop}


def saved_result(cam, method, rows, manifest, split, point, *, complete=True, checkpoints=None,
                 expected_gt=None):
    predictions, metadata, csv_hash = linked_predictions(cam, rows, manifest, split, checkpoints)
    data = {"checkpoint_set_sha256": fingerprint(metadata["checkpoint_sha256"]),
            "image_prediction_sha256": csv_hash, "image_default": decision_metrics(predictions),
            "image_validation_threshold": None, "pixel_f1": None, "iou": None, "pixel_samples": None}
    if point and data["checkpoint_set_sha256"] == point["checkpoint_set_sha256"]:
        data["image_validation_threshold"] = decision_metrics(predictions, point["threshold"])
    evaluation, sop = stage_directory(cam, "evaluation"), stage_directory(cam, "")
    data["metrics_path"] = str(evaluation / "metrics.json")
    try:
        measured, protocol, gt, binding, pixels = check_evaluation(evaluation, cam, sop, manifest, rows, split)
        if complete and (binding != "hash_bound" or gt != expected_gt):
            raise ValueError("Evaluation provenance does not match current audited ground truth")
        saved = read_json(evaluation / "metrics.json")
        for key in ("image_f1", "image_auc"):
            value, recomputed = saved[key], data["image_default"][key]
            if value != recomputed and (value is None or recomputed is None or abs(value - recomputed) > 1e-12):
                raise ValueError(f"Saved image decision mismatch: {cam}: {key}")
    except (OSError, ValueError, KeyError) as error:
        if complete:
            raise
        data["pixel_unavailable"] = str(error)
        return data
    data.update(pixel_f1=measured["pixel_f1"], iou=measured["iou"], pixel_samples=len(pixels),
                metric_protocol=protocol, ground_truth_sha256=gt, gt_binding=binding,
                manifest_sha256=sha256_file(manifest), pixel_id_set_sha256=fingerprint(sorted(pixels)),
                metrics_sha256=sha256_file(evaluation / "metrics.json"),
                localization_protocol=localization_protocol(metadata, read_json(sop / "completed.json"), method))
    data["image_default"] = decision_metrics(predictions, pixel_f1=data["pixel_f1"])
    if data["image_validation_threshold"] is not None:
        data["image_validation_threshold"] = decision_metrics(predictions, point["threshold"], data["pixel_f1"])
    return data


def pixel_delta(current, old):
    if not old:
        return {"status": "unavailable", "reason": "No matching old evaluation"}
    if any(run.get("gt_binding") != "hash_bound" or not run.get("ground_truth_sha256") for run in (current, old)):
        return {"status": "unavailable", "reason": "Missing hash-bound GT provenance"}
    keys = ("manifest_sha256", "ground_truth_sha256", "metric_protocol", "pixel_id_set_sha256",
            "localization_protocol")
    differences = [key for key in keys if current.get(key) != old.get(key)]
    if differences:
        return {"status": "unavailable", "reason": "Different " + ", ".join(differences)}
    protocol = current["localization_protocol"]
    if any(protocol["cam"].get(key) is None for key in ("config", "method", "base_config", "fusion")) or any(
        value is None for value in protocol["sop"].values()
    ):
        return {"status": "unavailable", "reason": "Incomplete method/SOP provenance"}
    if any(run.get(metric) is None for run in (current, old) for metric in ("pixel_f1", "iou")):
        return {"status": "unavailable", "reason": "No evaluable pixel samples"}
    return {"status": "verified", **{metric: current[metric] - old[metric] for metric in ("pixel_f1", "iou")}}


def image_deltas(current, old, pixels):
    if not old:
        return None
    result = {}
    for decision in ("image_default", "image_validation_threshold"):
        left, right = current.get(decision), old.get(decision)
        if not left or not right or left["image_samples"] != right["image_samples"]:
            continue
        result[decision] = {
            key: left[key] - right[key] if left[key] is not None and right[key] is not None
            and (key != "c_f1" or pixels["status"] == "verified") else None
            for key in ("image_auc", "image_f1", "c_f1")
        }
    return result


def publish(root: Path, state: dict, points: dict):
    central = root / "00_metadata"
    atomic_json(central / "balanced_benchmark.json", {"schema_version": 1, "operating_points": points, **state})
    def fmt(value):
        return "—" if value is None else f"{value:.4f}"
    def pair(first, second, key):
        return f"{fmt(first.get(key))} / {fmt(second.get(key))}"
    lines = ["# Dengeli örnekleme benchmark’ı", "",
             "Görüntü kararları: **kayıtlı varsayılan / modelin CASIAv2 val eşiği**. "
             "Eşik, skor sıralamasını (AUC), piksel metriklerini veya CAM epoch kapısını değiştirmez.", ""]
    for model, point in points.items():
        lines.append(f"- {model}: " + (repr(point["threshold"]) if "threshold" in point else point["reason"]))
    lines += [""]
    for tag in BENCHMARKS:
        data = state["datasets"].get(tag, {})
        if not data:
            continue
        lines += [f"## {tag} — {data['status']}", ""]
        if data.get("reason"):
            lines += [str(data["reason"]).splitlines()[0].replace("|", "/"), ""]
        lines += ["| Yöntem | Model | Görüntü / piksel n | AUC | I-F1 | P-F1 | IoU | C-F1 | Δ P-F1 / IoU |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for method, label in DISPLAY.items():
            entry = data.get("methods", {}).get(method, {})
            for key in ("old", "balanced"):
                report = entry.get(key)
                if not report:
                    continue
                first, second = report["image_default"], report["image_validation_threshold"] or {}
                delta = (entry.get("pixel_delta") or {}) if key == "balanced" else {}
                lines.append(f"| {label} | {key} | {first['image_samples']} / {report['pixel_samples'] if report['pixel_samples'] is not None else '—'} "
                             f"| {fmt(first['image_auc'])} | {pair(first, second, 'image_f1')} | {fmt(report['pixel_f1'])} "
                             f"| {fmt(report['iou'])} | {pair(first, second, 'c_f1')} | "
                             f"{fmt(delta.get('pixel_f1'))} / {fmt(delta.get('iou'))} |")
        lines.append("")
    atomic_text(central / "balanced_benchmark.md", "\n".join(lines))
