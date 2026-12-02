from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from edge_finer_research.config import load_toml
from edge_finer_research.data.manifest import read_manifest, sha256_file
from .provenance import fingerprint


SCHEMA_VERSION = 1
METRIC_NAMES = ("image_auc", "image_f1", "positive_class_f1_diagnostic", "pixel_f1", "iou", "c_f1")
REQUIRED_METRICS = ("image_auc", "image_f1", "pixel_f1", "iou", "c_f1")
METHODS = {
    "02_edgecam": ("1", "EdgeCAM", "paper_edgecam"),
    "03_finer_cam": ("2", "Finer-CAM", "paper_finer_cam_gradcam_single_reference"),
    "04_fusion/map_average": ("3A", "Map Average", "map_average"),
    "04_fusion/contrastive_edgecam": ("3B", "Contrastive EdgeCAM", "contrastive_edgecam"),
}
ATTENTION_METHODS = {
    "07_attention/sg_cecam": ("4", "SG-CECAM", "sg_cecam"),
    "07_attention/gda_cecam": ("5", "GDA-CECAM", "gda_cecam"),
    "07_attention/gda_sobel": ("5A", "GDA + Sobel ablation", "gda_sobel"),
    "07_attention/gda_channel_only": ("5B", "GDA channel ablation", "gda_channel_only"),
    "07_attention/gda_spatial_only": ("5C", "GDA spatial ablation", "gda_spatial_only"),
}
DATASETS = {
    "casia_v2_val": ("CASIAv2 validation", "val", "casia_v2.csv"),
    "coverage_hifi_test": ("COVERAGE test", "test", "coverage_hifi_test.csv"),
    "casia_v1_test": ("CASIAv1 test", "test", "casia_v1.csv"),
    "casia_v1_benchmark": ("CASIAv1 (overlap-known)", "test", None),
    "casia_v1plus_benchmark": ("CASIAv1plus (MVSS-Net)", "test", None),
    "columbia_full": ("Columbia color uncompressed", "test", None),
    "imd2020_real_life": ("IMD2020 real-life", "test", None),
    "nist16_nc2016": ("NIST16 / NC2016", "test", None),
}


@dataclass(frozen=True)
class Run:
    cam: Path
    method: str
    experiment_id: str
    provider: str | None
    dataset: str
    dataset_name: str
    split: str | None
    manifest_name: str | None
    logs: Path
    sop_expected: bool = True

    @property
    def sop(self) -> Path:
        return self.cam.with_name(self.cam.name + "_sop")

    @property
    def evaluation(self) -> Path:
        suffix = "_sop_evaluation" if self.sop_expected else "_evaluation"
        return self.cam.with_name(self.cam.name + suffix)


def git_information(repo: Path) -> dict:
    try:
        def run(*args: str) -> str:
            return subprocess.check_output(
                ["git", "-C", str(repo), *args], text=True, stderr=subprocess.DEVNULL, timeout=10
            ).strip()
        return {"commit": run("rev-parse", "HEAD"), "dirty_working_tree": bool(run("status", "--porcelain"))}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty_working_tree": None}


def discover_runs(results: Path) -> list[Run]:
    runs: dict[Path, Run] = {}
    for relative, (experiment_id, method, provider) in {**METHODS, **ATTENTION_METHODS}.items():
        directory = results / relative
        tags = set()
        if directory.is_dir():
            for path in directory.iterdir():
                if not path.is_dir() or path.name == "logs" or ".pending." in path.name:
                    continue
                if path.name.endswith(("_sop_evaluation", "_sop")):
                    tags.add(path.name.removesuffix("_evaluation").removesuffix("_sop"))
                elif any((path / name).exists() for name in ("run_metadata.json", "completed.json", ".streaming_state")):
                    tags.add(path.name)
            logs_root = directory / "logs"
            if logs_root.is_dir():
                tags.update(path.name for path in logs_root.iterdir() if path.is_dir())
        coverage_logs = results / "00_metadata" / "coverage_hifi_test_logs"
        if relative == "02_edgecam" and coverage_logs.is_dir():
            tags.add("coverage_hifi_test")
        for tag in sorted(tags):
            name, split, manifest = DATASETS.get(tag, (tag, None, None))
            cam = directory / tag
            logs = coverage_logs if relative == "02_edgecam" and tag == "coverage_hifi_test" else directory / "logs" / tag
            runs[cam] = Run(cam, method, experiment_id, provider, tag, name, split, manifest, logs)
    # Future pipelines opt in with one descriptor. Large proposal and state trees are irrelevant.
    for base, dirs, keys in os.walk(results):
        dirs[:] = sorted(name for name in dirs if not name.startswith(".") and ".pending." not in name
                        and name not in {"00_metadata", "01_shared_training", "06_shared_sop", "logs",
                                         "test_runtime", "checkpoints", "visualizations"}
                        and not name.endswith(("_sop", "_evaluation", "_visualizations")))
        if "reporting.json" not in keys:
            continue
        cam = Path(base)
        spec = json.loads((cam / "reporting.json").read_text(encoding="utf-8"))
        if spec.get("schema_version") != 1 or cam in runs:
            raise ValueError(f"Invalid or duplicate reporting descriptor: {cam / 'reporting.json'}")
        runs[cam] = Run(cam, spec["method"], spec["experiment_id"], spec.get("cam_provider"),
                        spec["dataset"], spec.get("dataset_name", spec["dataset"]), spec["split"],
                        spec.get("manifest_name"), cam.parent / "logs" / cam.name,
                        spec.get("sop_expected", True))
    return sorted(runs.values(), key=lambda run: (run.dataset, run.experiment_id, run.cam.as_posix()))


class Issues:
    def __init__(self):
        self.items: Counter[tuple[str, str, str]] = Counter()

    def add(self, code: str, message: str, *, error: bool = False) -> None:
        self.items[code, "error" if error else "warning", message] += 1

    def json(self) -> list[dict]:
        return [{"code": code, "severity": severity, "message": message, "count": count}
                for (code, severity, message), count in sorted(self.items.items())]

    def has_errors(self) -> bool:
        return any(severity == "error" for _, severity, _ in self.items)


def read_object(path: Path, issues: Issues) -> dict:
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("object expected")
        return payload
    except (ValueError, UnicodeError) as error:
        issues.add("invalid_json", f"Geçersiz JSON ({path.name}): {type(error).__name__}.", error=True)
        return {}


def count(value) -> int | None:
    return value if type(value) is int and value >= 0 else None


def valid_hash(value) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-fA-F]{64}", value))


def locate(repo: Path, recorded, fallback: Path | None) -> Path | None:
    candidates = [repo / recorded] if isinstance(recorded, str) and recorded else []
    if fallback is not None:
        candidates.append(fallback)
    return next((path for path in candidates if path.is_file()), None)


def csv_rows(path: Path, issues: Issues) -> dict[str, dict[str, str]] | None:
    if not path.is_file():
        issues.add("missing_csv", f"Eksik kayıt: {path.name}.")
        return None
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or "sample_id" not in reader.fieldnames:
                raise ValueError("sample_id required")
            rows = {}
            for row in reader:
                sample_id = row["sample_id"]
                if not sample_id or sample_id in rows or None in row or None in row.values():
                    raise ValueError("invalid or duplicate sample_id")
                rows[sample_id] = row
        return rows
    except (ValueError, UnicodeError, csv.Error):
        issues.add("invalid_csv", f"Geçersiz veya yinelenen CSV kaydı: {path.name}.", error=True)
        return None


def log_tail(path: Path) -> str:
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 32768))
        return stream.read().decode("utf-8", errors="replace")


def log_diagnostic(tail: str) -> str | None:
    if re.search(r"(missing|incomplete|required existing).{0,60}mcg|mcg.{0,60}(missing|incomplete)", tail, re.I):
        return "Eksik MCG cache."
    if re.search(r"checkpoint.{0,60}(mismatch|differs|missing|sequence)", tail, re.I):
        return "Checkpoint sözleşmesi uyuşmuyor."
    if re.search(r"nonfinite|NaN.?Inf", tail, re.I):
        return "NaN/Inf CAM hatası kaydedildi. Örnek sayısı bilinmiyor."
    return None


def latest_attempt(run: Run, issues: Issues) -> dict:
    attempts = sorted(run.logs.glob("run.*/reporting_attempt.json"), key=lambda path: (path.stat().st_mtime_ns, path.name))
    if attempts:
        latest = read_object(attempts[-1], issues)
        if latest and (latest.get("schema_version") != SCHEMA_VERSION or latest.get("status") not in {"completed", "failed"}):
            issues.add("attempt_invalid", "Çalıştırma kaydı geçersiz.", error=True)
        receipt = read_object(attempts[-1].with_name("mcg_verify.json"), issues)
        if receipt.get("status") == "verified":
            latest["mcg_verified_samples"] = count(receipt.get("samples"))
        log = attempts[-1].with_name("run.log")
        if latest.get("status") == "failed" and log.is_file():
            latest["diagnostic"] = log_diagnostic(log_tail(log))
        if latest.get("prior_completed"):
            for path in reversed(attempts[:-1]):
                previous = read_object(path, issues)
                if previous.get("status") == "completed" and not previous.get("prior_completed"):
                    latest["completed_origin"] = {
                        key: previous.get(key) for key in
                        ("git_commit", "dirty_working_tree", "started_at", "finished_at")
                    }
                    break
        return latest
    logs = sorted(run.logs.glob("run.*/run.log"), key=lambda path: (path.stat().st_mtime_ns, path.name))
    for log in reversed(logs):
        tail = log_tail(log)
        failure = re.findall(r"(?m)^Failed in ([\w_]+)\.", tail)
        if failure:
            return {"status": "failed", "failed_stage": failure[-1], "diagnostic": log_diagnostic(tail),
                    "log_path": str(log), "legacy": True}
        completion = list(re.finditer(r"(?m)^(?:COVERAGE baseline complete\. )?Metrics JSON: [^\n]+\n", tail))
        if completion:
            attempt = {"status": "completed", "log_path": str(log), "legacy": True}
            try:
                record, _ = json.JSONDecoder().raw_decode(tail[completion[-1].end():].lstrip())
                if isinstance(record, dict):
                    attempt["logged_metrics_fingerprint"] = fingerprint(record)
            except ValueError:
                pass
            matches = re.findall(r'"status"\s*:\s*"verified"\s*,\s*"samples"\s*:\s*(\d+)', tail)
            if matches and run.provider == "paper_edgecam":
                attempt["mcg_verified_samples"] = int(matches[-1])
            return attempt
    return {}


def summarize_parity(raw: dict, issues: Issues, expected: bool) -> dict:
    if not raw and expected:
        issues.add("parity_missing", "Sınıflandırma paritesi kaydı yok.")
    return {
        "passed": raw.get("passed") if type(raw.get("passed")) is bool else None,
        "compared_samples": count(raw.get("samples")),
        "max_absolute_probability_difference": number(raw.get("max_abs_fake_probability_difference")),
        **{f"{key}_count": len(raw[key]) if isinstance(raw.get(key), list) else count(raw.get(f"{key}_count"))
           for key in ("predicted_label_mismatches", "fake_probability_mismatches", "valid_epoch_count_mismatches")},
        "epoch_comparison_limitation": raw.get("epoch_comparison"),
    }


def number(value):
    if type(value) in (int, float) and math.isfinite(value):
        return value
    return None


def checkpoint_stats(metadata: dict, done: dict, progress: dict, issues: Issues) -> dict:
    expected = count(metadata.get("total_checkpoints"))
    epochs, hashes, paths = (metadata.get(key) for key in ("checkpoint_epochs", "checkpoint_sha256", "checkpoint_paths"))
    lengths = {len(value) for value in (epochs, hashes, paths) if isinstance(value, list)}
    if len(lengths) > 1 or (isinstance(epochs, list) and epochs != list(range(1, len(epochs) + 1))):
        issues.add("checkpoint_mismatch", "Checkpoint listeleri veya epoch sırası uyuşmuyor.", error=True)
    discovered = next(iter(lengths)) if len(lengths) == 1 else None
    if expected is not None and discovered is not None and expected != discovered:
        issues.add("checkpoint_mismatch", "Beklenen ve kaydedilen checkpoint sayısı farklı.", error=True)
    reused = metadata.get("cam_provider") in {"map_average", "sg_cecam", "gda_sobel"}
    processed = count(progress.get("completed_checkpoint_count"))
    if done.get("status") == "completed":
        total = count(done.get("total_epochs"))
        if expected is not None and total != expected:
            issues.add("checkpoint_mismatch", "Tamamlanma kaydı checkpoint sözleşmesiyle uyuşmuyor.", error=True)
        if total is not None:
            processed = total
    if processed is not None and expected is not None and processed > expected:
        issues.add("checkpoint_mismatch", "İşlenen checkpoint sayısı sözleşmeyi aşıyor.", error=True)
    reference_runs = metadata.get("reference_runs") or {}
    return {
        "expected_count": expected, "discovered_count": None if reused else discovered,
        "processed_count": 0 if reused else processed,
        "skipped_count": count(progress.get("skipped_checkpoint_count")),
        "failed_count": count(progress.get("failed_checkpoint_count")),
        "checkpoint_set_sha256": fingerprint(hashes) if isinstance(hashes, list) and hashes and all(map(valid_hash, hashes)) else None,
        "source_checkpoint_count": discovered if reused else None,
        "source_checkpoint_compatibility": (
            "recorded_match" if reused and {"edgecam", "finer_cam"} <= reference_runs.keys()
            and isinstance(hashes, list) and len(hashes) == expected and all(map(valid_hash, hashes)) else None
        ),
        "checkpoint_reload": False if reused else True if metadata else None,
    }


def epoch_stats(run: Run, ids: set[str], expected: int | None, issues: Issues) -> dict:
    values = []
    for sample_id in sorted(ids):
        if sample_id in {"", ".", ".."} or "/" in sample_id or "\\" in sample_id:
            continue
        record = read_object(run.cam / f"{sample_id}.json", issues)
        valid = count(record.get("valid_epochs"))
        if record and (valid is None or (expected is not None and (
            valid > expected or record.get("total_epochs") != expected
        )) or record.get("sample_id", sample_id) != sample_id):
            issues.add("invalid_epoch_stats", "Örnek epoch metadata'sı sözleşmeyle uyuşmuyor.", error=True)
        elif valid is not None:
            values.append(valid)
    if len(values) < len(ids):
        issues.add("epoch_metadata_missing", "Bazı örneklerin epoch istatistikleri eksik.")
    return {
        "observed_images": len(values), "expected_images": len(ids) if ids else None,
        "min": min(values) if values else None, "mean": sum(values) / len(values) if values else None,
        "max": max(values) if values else None, "zero_valid_epoch_images": values.count(0) if values else None,
    }


def coverage_note(run: Run, results: Path, manifest_hash: str | None, issues: Issues) -> dict | None:
    if run.dataset != "coverage_hifi_test":
        return None
    issues.add("previously_seen_test", "COVERAGE daha önce incelendi. Sonuçlar kör test olarak yorumlanmamalı.")
    build = read_object(results / "00_metadata/datasets/coverage_hifi_test_build.json", issues)
    if not manifest_hash or manifest_hash != build.get("manifest_sha256"):
        issues.add("coverage_build_unbound", "COVERAGE düzeltme kaydı bu manifestle doğrulanamadı.")
        return None
    return {
        "published_mask_replacements": count(build.get("mask_override_count")),
        "auxiliary_size_exceptions": count(build.get("documented_auxiliary_size_exceptions")),
        "exception_files": build.get("exception_files"), "ground_truth_role": build.get("selected_role"),
    }


def manifest_rows(run: Run, repo: Path, metadata: dict, split: str | None, issues: Issues):
    fallback = repo / "manifests" / run.manifest_name if run.manifest_name else None
    path = locate(repo, metadata.get("manifest_path"), fallback)
    expected_hash = metadata.get("manifest_sha256")
    if not path or not valid_hash(expected_hash) or split not in {"train", "val", "test"}:
        issues.add("manifest_unavailable", "Koşuya bağlı manifest veya split doğrulanamadı.")
        return path, []
    if sha256_file(path) != expected_hash:
        issues.add("manifest_mismatch", "Manifest dosyası koşunun SHA256 kaydıyla uyuşmuyor.", error=True)
        return path, []
    try:
        rows = [row for row in read_manifest(path) if row.split == split]
        ids = [row.sample_id for row in rows]
        expected_ids = metadata.get("sample_ids_sha256")
        actual_ids = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
        if (not rows or len(ids) != len(set(ids)) or any(
            row.label not in (0, 1) or row.sample_id in {"", ".", ".."}
            or "/" in row.sample_id or "\\" in row.sample_id for row in rows
        ) or (expected_ids is not None and expected_ids != actual_ids)):
            raise ValueError("manifest sample IDs differ")
        if metadata.get("samples") != len(rows):
            raise ValueError("manifest sample count differs")
        return path, rows
    except (ValueError, KeyError, TypeError, csv.Error):
        issues.add("manifest_mismatch", "Manifest örnekleri koşu kimliği/sayısıyla uyuşmuyor.", error=True)
        return path, []


def check_selection(run: Run, entries: dict | None, rows: dict, issues: Issues) -> None:
    if entries is not None and rows and set(entries) != set(rows):
        issues.add("sop_sample_mismatch", "SOP seçim kimlikleri manifestle uyuşmuyor.", error=True)
    if run.sop_expected and entries and any(
        item.get("ground_truth_used_for_selection") not in (None, "", "False", "false")
        for item in entries.values()
    ):
        issues.add("sop_protocol_mismatch", "SOP seçim kaydında ground-truth kullanımı var.", error=True)


def evaluate_saved(run: Run, files: dict, rows: dict, split: str | None,
                   provenance: dict, issues: Issues) -> tuple[dict, dict, str | None, str]:
    raw = read_object(files["metrics"], issues)
    empty_metrics = dict.fromkeys(METRIC_NAMES)
    if not raw:
        issues.add("metrics_missing", "metrics.json eksik veya okunamadı.")
        return empty_metrics, {}, None, "not_available"
    if number(raw.get("positive_class_f1_diagnostic")) is None:
        issues.add("diagnostic_missing", "Pozitif sınıf F1 tanısal değeri yok veya geçersiz.")
    protocol = raw.get("metric_protocol")
    values = {key: number(raw.get(key)) for key in METRIC_NAMES}
    required = set(REQUIRED_METRICS)
    if provenance and isinstance(protocol, dict):
        if protocol.get("image_f1") == "not_computed" and {row.label for row in rows.values()} == {1}:
            required -= {"image_auc", "image_f1", "c_f1"}
            if any(raw.get(key) is not None for key in ("image_auc", "image_f1", "c_f1", "specificity_diagnostic")):
                issues.add("invalid_single_class_metrics", "Tek sınıfta tanımsız görüntü metrikleri raporlanmış.", error=True)
        if raw.get("samples") == 0 and raw.get("pixel_metrics_note"):
            required -= {"pixel_f1", "iou", "c_f1"}
    if (not isinstance(protocol, dict) or protocol.get("pixel_scope") not in {"all", "fake", "valid_fake"}
            or not isinstance(protocol.get("pixel_aggregation"), str)
            or any(values[key] is None or not 0 <= values[key] <= 1 for key in required)
            or (values["positive_class_f1_diagnostic"] is not None and
                not 0 <= values["positive_class_f1_diagnostic"] <= 1)):
        issues.add("metric_protocol_invalid", "Metrik alanları veya değerlendirme protokolü geçersiz.", error=True)
        return empty_metrics, {}, None, "invalid"
    image_predictions = csv_rows(files["image_predictions"], issues)
    per_image = csv_rows(files["per_image"], issues)
    if not rows or image_predictions is None or per_image is None:
        return empty_metrics, protocol, None, "unbound"
    pixel_rows = {sid: row for sid, row in rows.items()
                  if protocol["pixel_scope"] == "all" or (
                      row.label == 1 and (protocol["pixel_scope"] == "fake" or row.mask_relpath)
                  )}
    if set(image_predictions) != set(rows) or set(per_image) != set(pixel_rows) or len(pixel_rows) != raw.get("samples"):
        issues.add("evaluation_sample_mismatch", "Tahmin veya metrik örnekleri manifest/scope ile uyuşmuyor.", error=True)
        return empty_metrics, protocol, None, "invalid"
    try:
        for sid, item in image_predictions.items():
            if int(item["label"]) != rows[sid].label or int(item["predicted_label"]) not in (0, 1):
                raise ValueError
            if not 0 <= float(item["fake_score"]) <= 1:
                raise ValueError
        for sid, item in per_image.items():
            row = pixel_rows[sid]
            pixels = [int(item[key]) for key in ("tp", "tn", "fp", "fn")]
            if min(pixels) < 0 or sum(pixels) != row.height * row.width:
                raise ValueError
    except (ValueError, KeyError, TypeError):
        issues.add("evaluation_row_mismatch", "Etiket, skor veya piksel boyutu değerlendirme kaydıyla uyuşmuyor.", error=True)
        return empty_metrics, protocol, None, "invalid"

    manifest_gt = {sid: row.mask_sha256.lower() if row.mask_relpath else None for sid, row in pixel_rows.items()}
    gt_hash = fingerprint(manifest_gt) if all(not pixel_rows[sid].mask_relpath or valid_hash(value)
                                             for sid, value in manifest_gt.items()) else None
    if provenance:
        expected_keys = {"manifest", "image_predictions", "cam_metadata", "metrics", "per_image"}
        if run.sop_expected:
            expected_keys |= {"sop_completion", "sop_selection_index"}
        hashes = provenance.get("artifact_sha256")
        recorded_gt = provenance.get("ground_truth_sha256")
        if (provenance.get("schema_version") != 1 or provenance.get("split") != split
                or (run.sop_expected and provenance.get("prediction_suffix") != "__post_sop.npy")
                or provenance.get("pixel_scope") != protocol["pixel_scope"]
                or provenance.get("ground_truth_hashed_samples") != len(pixel_rows)
                or not valid_hash(recorded_gt) or (gt_hash is not None and recorded_gt != gt_hash)
                or not isinstance(hashes, dict) or not expected_keys <= hashes.keys()
                or any(not files[key] or not files[key].is_file() or sha256_file(files[key]) != hashes[key]
                       for key in expected_keys)):
            issues.add("evaluation_hash_mismatch", "Değerlendirme provenance hash'leri, GT veya split uyuşmuyor.", error=True)
            return empty_metrics, protocol, None, "invalid"
        return values, protocol, recorded_gt, "hash_bound"
    issues.add("legacy_structural", "Eski değerlendirme yapısal olarak eşleşti. Dosya hash bağlantısı kaydedilmemiş.")
    if gt_hash is None:
        issues.add("ground_truth_identity_unknown", "GT sürüm kimliği eksik. Sıralama ve fark hesabı yapılmadı.")
    return values, protocol, gt_hash, "legacy_structural"


def collect_run(run: Run, repo: Path, results: Path) -> dict:
    issues = Issues()
    files = {
        "cam_metadata": run.cam / "run_metadata.json",
        "cam_completion": run.cam / "completed.json",
        "progress": run.cam / ".streaming_state/progress.json",
        "parity": run.cam / "classification_parity.json",
        "image_predictions": run.cam / "image_predictions.csv",
        "sop_completion": run.sop / "completed.json",
        "sop_selection_index": run.sop / "selection_index.csv",
        "metrics": run.evaluation / "metrics.json",
        "per_image": run.evaluation / "per_image.csv",
        "evaluation_provenance": run.evaluation / "evaluation_provenance.json",
    }
    metadata = read_object(files["cam_metadata"], issues)
    contract = read_object(run.cam / ".streaming_state/run_contract.json", issues)
    if not metadata:
        issues.add("cam_metadata_missing", "CAM koşu metadata'sı eksik.")
    elif contract and any(metadata.get(key) != contract.get(key) for key in (
        "manifest_sha256", "split", "cam_provider", "checkpoint_sha256", "config_sha256",
    )):
        issues.add("run_contract_mismatch", "CAM metadata'sı streaming sözleşmesiyle uyuşmuyor.", error=True)
    evidence = metadata or contract
    done = read_object(files["cam_completion"], issues)
    sop = read_object(files["sop_completion"], issues) if run.sop_expected else {}
    split = evidence.get("split") or run.split
    if ((run.split and split != run.split) or (run.provider and evidence and evidence.get("cam_provider") != run.provider)
            or (evidence.get("dataset") is not None and evidence["dataset"] != run.dataset)):
        issues.add("run_identity_mismatch", "Koşu yöntem, veri seti veya split ile uyuşmuyor.", error=True)
    path, selected = manifest_rows(run, repo, evidence, split, issues)
    rows = {row.sample_id: row for row in selected}
    files["manifest"] = path
    manifest_hash = evidence.get("manifest_sha256") if valid_hash(evidence.get("manifest_sha256")) else None
    totals = {label: sum(row.label == label for row in selected) if selected else None for label in (0, 1)}
    images = len(rows) if rows else count(evidence.get("samples"))
    if done and (done.get("status") != "completed" or (images is not None and done.get("samples") != images)):
        issues.add("cam_completion_mismatch", "CAM tamamlanma kaydı örnek sayısı veya durumla uyuşmuyor.", error=True)
    if sop and (sop.get("status") != "completed" or sop.get("split") != split
                or (images is not None and sop.get("samples") != images)):
        issues.add("sop_completion_mismatch", "SOP tamamlanma kaydı örnek sayısı veya split ile uyuşmuyor.", error=True)
    if sop.get("ground_truth_used_for_selection") is True:
        issues.add("sop_protocol_mismatch", "SOP seçim kaydında ground-truth kullanımı var.", error=True)
    entries = csv_rows(files["sop_selection_index"], issues) if sop else None
    check_selection(run, entries, rows, issues)
    if run.sop_expected and not sop:
        issues.add("sop_missing", "SOP tamamlanma kaydı eksik.")

    provenance = read_object(files["evaluation_provenance"], issues)
    metrics, metric_protocol, gt_hash, binding = evaluate_saved(run, files, rows, split, provenance, issues)
    benchmark = evidence.get("benchmark") or {}
    inventory = {}
    pixel_parity = None
    if run.dataset in {"casia_v1_benchmark", "casia_v1plus_benchmark"} and metadata:
        inventory_path = locate(repo, benchmark.get("audit_path"), None)
        candidate = read_object(inventory_path, issues) if inventory_path else {}
        if (not inventory_path or sha256_file(inventory_path) != benchmark.get("audit_sha256")
                or candidate.get("dataset") != run.dataset or candidate.get("manifest_sha256") != manifest_hash
                or candidate.get("status") != "verified"):
            issues.add("benchmark_audit_mismatch", "CASIA veri denetimi koşuyla eşleşmiyor.", error=True)
        else:
            files["dataset_audit"] = inventory_path
            inventory = {key: candidate.get(key) for key in (
                "benchmark_label", "index", "casia_v2_manifest_sha256", "overlap_vs_casia_v2",
                "overlap_vs_casia_v1", "counts", "error_count", "mask_status", "ground_truth_source",
                "published_corel_replacements", "corel_source", "corel_provenance", "corel_overlap",
            )}
            inventory["pixel_exclusion_count"] = len(candidate.get("pixel_exclusions", []))
            inventory["outside_published_index_count"] = len(candidate.get("outside_published_index", []))
            if inventory["pixel_exclusion_count"]:
                issues.add("invalid_gt_excluded", "CASIA’da bazı sahte örnekler yalnız görüntü metriklerine dahil edildi.")
            if run.dataset == "casia_v1_benchmark":
                issues.add("casia_v1_known_overlap", "CASIAv1 literatür karşılaştırmasıdır. CASIAv2 ile bilinen örtüşme ayrı kaydedildi.")
            elif run.dataset == "casia_v1plus_benchmark" and run.experiment_id in {"1", "2", "3A", "3B"}:
                parity_path = run.evaluation / "casia_pixel_parity.json"
                pixel_parity = read_object(parity_path, issues)
                if pixel_parity:
                    files["casia_pixel_parity"] = parity_path
                    if (pixel_parity.get("passed") is not True or not files["metrics"].is_file()
                            or pixel_parity.get("casia_v1plus_metrics_sha256") != sha256_file(files["metrics"])):
                        issues.add("casia_pixel_parity_failed", "CASIAv1/CASIAv1plus P-F1 ve IoU eşitliği doğrulanamadı.", error=True)
                elif binding in {"hash_bound", "legacy_structural"}:
                    issues.add("casia_pixel_parity_missing", "CASIAv1plus piksel eşitliği kaydı eksik.")
    parity_file = read_object(files["parity"], issues)
    parity_recorded = evidence.get("classification_parity") or {}
    if parity_file and parity_recorded and parity_file != parity_recorded:
        issues.add("parity_metadata_mismatch", "Parite dosyası koşu metadata'sıyla uyuşmuyor.", error=True)
    parity_raw = parity_file or parity_recorded
    parity = summarize_parity(parity_raw, issues, expected=run.experiment_id in {"2", "3A", "3B"})
    if parity["passed"] is False or (images is not None and parity["compared_samples"] is not None
                                    and parity["compared_samples"] != images):
        issues.add("parity_failed", "Sınıflandırma paritesi başarısız veya örnek sayısı farklı.", error=True)
    progress = read_object(files["progress"], issues)
    checkpoints = checkpoint_stats(evidence, done, progress, issues)
    epochs = epoch_stats(run, set(rows), checkpoints["expected_count"], issues)
    corrections = coverage_note(run, results, manifest_hash, issues)
    attempt = latest_attempt(run, issues)
    if binding == "legacy_structural" and attempt.get("logged_metrics_fingerprint") and (
        fingerprint(read_object(files["metrics"], issues)) != attempt["logged_metrics_fingerprint"]
    ):
        issues.add("legacy_log_metric_mismatch", "Eski metrics.json, koşu bitiş logundaki değerlerle uyuşmuyor.", error=True)
    if attempt.get("status") == "failed":
        reason = attempt.get("diagnostic") or f"Aşama: {attempt.get('failed_stage') or 'bilinmiyor'}."
        issues.add("pipeline_failure", f"Başarısız çalıştırma kaydı. {reason}")
    origin = (attempt.get("completed_origin") or {}) if attempt.get("prior_completed") else attempt
    if attempt.get("run_id") and attempt["run_id"] != run.cam.relative_to(results).as_posix():
        issues.add("attempt_identity_mismatch", "Çalıştırma kaydı başka bir koşuya ait.", error=True)

    complete_evidence = (
        metadata.get("status") == "completed" and done.get("status") == "completed"
        and binding in {"hash_bound", "legacy_structural"}
        and (not run.sop_expected or (sop.get("status") == "completed" and entries is not None))
        and (run.dataset != "casia_v1plus_benchmark" or run.experiment_id not in {"1", "2", "3A", "3B"} or bool(pixel_parity))
    )
    legacy_visuals = run.cam.with_name(run.cam.name + "_sop_visualizations") / "visualization_manifest.json"
    failure = evidence.get("status") == "failed" or (attempt.get("status") == "failed" and
        not attempt.get("prior_completed") and not (attempt.get("legacy") and legacy_visuals.is_file()))
    status = "failed" if issues.has_errors() or failure else "completed" if complete_evidence else "partial"
    attention = {}
    if run.experiment_id in {item[0] for item in ATTENTION_METHODS.values()}:
        attempts = sorted((results / "00_metadata/attention_attempts" / run.dataset
                           / str(run.provider)).glob("attempt.*.json"), key=lambda path: path.stat().st_mtime_ns)
        if attempts:
            recorded_attempt = read_object(attempts[-1], issues)
            if recorded_attempt:
                attempt = {**attempt, **recorded_attempt, "resume_used": recorded_attempt.get("resume")}
                if status == "partial" and recorded_attempt.get("status") == "failed":
                    status = "failed"
        path_attention = run.cam / "benchmark_completed.json"
        if path_attention.is_file():
            attention = read_object(path_attention, issues)
            files["benchmark_completion"] = path_attention
            attested = attention.get("file_sha256", {})
            required_artifacts = tuple(files[key] for key in ("cam_metadata", "parity", "sop_completion",
                                       "sop_selection_index", "metrics", "per_image", "evaluation_provenance"))
            if (attention.get("status") != "completed" or attention.get("samples") != images
                    or not isinstance(attested, dict)
                    or any(path.relative_to(results).as_posix() not in attested for path in required_artifacts)
                    or any(not (results / name).resolve().is_relative_to(results)
                           or not (results / name).is_file() or sha256_file(results / name) != expected
                           for name, expected in attested.items())):
                issues.add("attention_completion_mismatch", "Deney 4/5 tamamlanma hash kaydı uyuşmuyor.", error=True)
                status = "failed"
        elif status == "completed":
            status = "partial"
    if status != "completed":
        metrics = dict.fromkeys(METRIC_NAMES)
    pixel_scope = metric_protocol.get("pixel_scope")
    pixel_count = (sum(row.label == 1 and bool(row.mask_relpath) for row in selected) if pixel_scope == "valid_fake"
                   else totals[1] if pixel_scope == "fake" else images) if status == "completed" else None

    cfg = locate(repo, evidence.get("shared_config_path") or evidence.get("config_path"),
                 repo / "configs/experiment1_edgecam.toml" if run.provider else None)
    cfg_hash = evidence.get("shared_config_sha256") or evidence.get("config_sha256")
    cfg_value = load_toml(cfg) if cfg and valid_hash(cfg_hash) and sha256_file(cfg) == cfg_hash else {}
    model = evidence.get("model") or cfg_value.get("model", {})
    params = evidence.get("method_parameters") or evidence.get("finer_cam") or {}
    layer = params.get("target_layer") or model.get("target_layer")
    runtime = evidence.get("computation_profile") or {}
    backend = runtime.get("actual_backend") or evidence
    mcg = evidence.get("mcg_cache") or {}
    cache_metadata = sop.get("proposal_metadata_dir") or mcg.get("metadata_dir")
    cache_dir = mcg.get("proposal_dir")
    if not cache_dir and isinstance(cache_metadata, str):
        path_meta = Path(cache_metadata)
        if path_meta.parent.name == "metadata":
            cache_dir = str(path_meta.parent.parent / path_meta.name)
    if mcg.get("metadata_dir") and sop.get("proposal_metadata_dir") and mcg["metadata_dir"] != sop["proposal_metadata_dir"]:
        issues.add("mcg_mismatch", "SOP ve CAM metadata'sındaki MCG cache yolları farklı.", error=True)
        status, pixel_count, metrics = "failed", None, dict.fromkeys(METRIC_NAMES)
    if run.sop_expected and not cache_dir:
        issues.add("mcg_missing", "MCG cache konumu doğrulanamadı.")
    cache_mode = mcg.get("mode")
    cache_provider = None
    if isinstance(cache_metadata, str) and rows:
        sample_id = min(rows)
        sample_metadata = read_object(repo / cache_metadata / f"{sample_id}.json", Issues())
        if sample_metadata.get("sample_id") == sample_id:
            cache_mode = cache_mode or sample_metadata.get("mcg_mode")
            cache_provider = sample_metadata.get("generator")
    cache_verified = bool(mcg.get("read_only") and valid_hash(mcg.get("sample_npz_and_metadata_sha256")))
    cache_verification = ("recorded_verified" if cache_verified else "verified_log"
                          if images and attempt.get("mcg_verified_samples") == images else "not_available")
    if run.sop_expected and cache_verification == "not_available":
        issues.add("mcg_verification_unrecorded", "MCG içerik doğrulaması koşu metadata'sında bulunamadı.")
    if status == "completed" and (not layer or not cfg_value and not model):
        issues.add("model_metadata_missing", "Model veya hedef katman provenance bilgisi eksik.")
    opts = evidence.get("epoch_selection_policy")
    if opts is None and evidence.get("fusion") == "gated_streaming_pixelwise_max" and run.provider == "paper_edgecam":
        opts = "softmax(label-free logits)[fake] >= classification_gate"
    revisions = sorted({row.source_revision for row in selected if row.source_revision})
    report = {
        "schema_version": SCHEMA_VERSION,
        "identity": {
            "run_id": run.cam.relative_to(results).as_posix(), "experiment_id": run.experiment_id,
            "method": run.method, "dataset": run.dataset, "dataset_name": run.dataset_name,
            "split": split, "status": status,
            "git_commit": evidence.get("code_commit") or origin.get("git_commit"),
            "dirty_working_tree": origin.get("dirty_working_tree"),
            "config_identifier": evidence.get("config_sha256"), "config_path": evidence.get("config_path"),
            "started_at": evidence.get("started_at") or origin.get("started_at"),
            "finished_at": evidence.get("finished_at") or origin.get("finished_at"),
            "duration_seconds": attempt.get("seconds"),
        },
        "dataset": {
            "images": images, "authentic": totals[0], "fake": totals[1],
            "pixel_evaluation_samples": pixel_count,
            "manifest_sha256": manifest_hash, "source_revisions": revisions[:8],
            "source_revision_count": len(revisions),
            "ground_truth": {"status": binding, "sha256": gt_hash, "corrections": corrections},
            "split": split,
            "benchmark_inventory": inventory or None,
        },
        "model": {
            "backbone": model.get("architecture"), "classifier": "ArcFace" if "arcface_scale" in model else None,
            "target_cam_layer": layer,
            "class_indices": (dict(zip(cfg_value["experiment"]["class_names"], range(len(cfg_value["experiment"]["class_names"]))))
                              if cfg_value.get("experiment", {}).get("class_names") else None),
            "retrained_for_run": False if run.provider in {method[2] for method in {**METHODS, **ATTENTION_METHODS}.values()} else evidence.get("model_retrained"),
            "checkpoints": checkpoints,
        },
        "cam": {
            "method": evidence.get("cam_provider") or run.provider, "gamma": params.get("gamma"),
            "map_fusion_weights": {k: params[k] for k in ("edgecam_weight", "finer_cam_weight") if k in params} or None,
            "dtype": evidence.get("dtype"), "amp": runtime.get("amp", backend.get("cuda_autocast_enabled")),
            "tf32_matmul": backend.get("cuda_matmul_allow_tf32"), "tf32_cudnn": backend.get("cudnn_allow_tf32"),
            "target_layer": layer, "epoch_selection_policy": opts, "image_level_fake_threshold": evidence.get("classification_gate"),
            "total_checkpoints": checkpoints["expected_count"], "valid_epochs_per_image": epochs,
            "nonfinite_cam_count": count(evidence.get("nonfinite_cam_count")),
            "resume_used": attempt.get("resume_used"), "cam_completed": done.get("status") == "completed" if done else None,
            "benchmark_cache": benchmark or None,
        },
        "sop": {
            "applied": sop.get("status") == "completed" if run.sop_expected else False,
            "proposal_provider": cache_provider or sop.get("proposal_format"), "mcg_mode": cache_mode,
            "top_k": sop.get("expected_count", mcg.get("top_k")), "mcg_cache_path": cache_dir,
            "mcg_verification": cache_verification,
            "mcg_cache_sha256": mcg.get("sample_npz_and_metadata_sha256"),
            "scoring": sop.get("scoring"), "kernel_size": sop.get("kernel_size"),
            "iterations": sop.get("morphology_iterations"),
            "ground_truth_used_for_selection": sop.get("ground_truth_used_for_selection"),
            "successful_samples": len(entries) if entries is not None else None,
            "failed_samples": 0 if entries is not None and rows and set(entries) == set(rows) else count(sop.get("failed")),
            "pre_sop_pixel_threshold": evidence.get("final_threshold"),
            "same_mcg_cache_as_edgecam": None,
        },
        "classification_parity": parity, "metrics": metrics,
        "attention_diagnostics": {key: attention.get(key) for key in ("selection_diagnostics", "paired_diagnostics")} if attention else None,
        "metric_diagnostics": {
            key: number(read_object(files["metrics"], Issues()).get(key)) if status == "completed" else None
            for key in ("sensitivity_diagnostic", "specificity_diagnostic")
        },
        "casia_pixel_parity": pixel_parity or None,
        "metric_protocol": {
            **metric_protocol, "image_level_samples": images if status == "completed" else None,
            "pixel_level_samples": pixel_count,
        },
        "comparison_key": None, "delta_vs_edgecam": None, "last_attempt": attempt or None,
        "sources": {key: str(value) for key, value in files.items() if value is not None and value.is_file()},
        "run_directory": str(run.cam), "warnings": issues.json(),
    }
    sop_protocol_known = not run.sop_expected or (
        sop.get("ground_truth_used_for_selection") is False and all(sop.get(key) is not None for key in
            ("scoring", "expected_count", "kernel_size", "morphology_iterations"))
    )
    if (status == "completed" and gt_hash is not None and checkpoints["checkpoint_set_sha256"]
            and sop_protocol_known and metric_protocol.get("mask_foreground")
            and metric_protocol.get("image_f1")):
        report["comparison_key"] = fingerprint({
            "dataset": run.dataset, "split": split, "manifest_sha256": manifest_hash,
            "ground_truth": gt_hash, "metric_protocol": metric_protocol,
            "checkpoint_set_sha256": checkpoints["checkpoint_set_sha256"], "mcg_cache_path": cache_dir,
            "sop": {key: sop.get(key) for key in ("scoring", "expected_count", "kernel_size", "morphology_iterations",
                                                  "ground_truth_used_for_selection")},
        })
    return report


def compare_runs(runs: list[dict]) -> None:
    for run in runs:
        identity = run["identity"]
        references = [other for other in runs if other["identity"]["method"] == "EdgeCAM"
                      and other["identity"]["status"] == "completed"
                      and (other["identity"]["dataset"], other["identity"]["split"]) ==
                          (identity["dataset"], identity["split"])]
        if len(references) != 1 or run is references[0]:
            continue
        reference = references[0]
        sources = run["sop"], reference["sop"]
        left, right = (item["mcg_cache_path"] for item in sources)
        left_hash, right_hash = (item["mcg_cache_sha256"] for item in sources)
        if left_hash and right_hash:
            run["sop"]["same_mcg_cache_as_edgecam"] = left_hash == right_hash
        elif left and right:
            run["sop"]["same_mcg_cache_as_edgecam"] = "same_recorded_path_content_unverified" if left == right else False
        if run["sop"]["same_mcg_cache_as_edgecam"] is False:
            run["comparison_key"] = None
        if run["comparison_key"] and run["comparison_key"] == reference["comparison_key"]:
            baseline = reference["metrics"]["pixel_f1"]
            if baseline is None or run["metrics"]["pixel_f1"] is None:
                continue
            delta = run["metrics"]["pixel_f1"] - baseline
            run["delta_vs_edgecam"] = {
                "reference_run_id": reference["identity"]["run_id"],
                "pixel_f1_absolute": delta, "pixel_f1_relative_percent": 100 * delta / baseline if baseline else None,
            }
        elif identity["status"] == "completed":
            left_checkpoint = run["model"]["checkpoints"]["checkpoint_set_sha256"]
            right_checkpoint = reference["model"]["checkpoints"]["checkpoint_set_sha256"]
            reason = ("EdgeCAM ile checkpoint SHA256 seti farklı." if left_checkpoint and right_checkpoint
                      and left_checkpoint != right_checkpoint else
                      "EdgeCAM ile GT, checkpoint, MCG veya metrik/SOP protokolü eşleşmesi doğrulanamadı.")
            run["warnings"].append({
                "code": "comparison_unverified", "severity": "warning", "count": 1,
                "message": reason,
            })


def build_summary(repo: Path, results: Path, specs: list[Run] | None = None) -> dict:
    runs = [collect_run(run, repo, results) for run in (discover_runs(results) if specs is None else specs)]
    compare_runs(runs)
    counts = Counter(item["identity"]["status"] for item in runs)
    issues = Counter()
    for run in runs:
        for item in run["warnings"]:
            issues[item["code"], item["severity"], item["message"]] += item["count"]
    return {
        "schema_version": SCHEMA_VERSION, "project": "ClassActivationMap",
        "report_repository": git_information(repo),
        "generation_status": "no_runs" if not runs else "with_issues" if issues else "ok",
        "status_counts": {key: counts[key] for key in ("completed", "partial", "failed")},
        "runs": runs,
        "warnings": [{"code": code, "severity": severity, "message": message, "count": value}
                     for (code, severity, message), value in sorted(issues.items())],
    }
