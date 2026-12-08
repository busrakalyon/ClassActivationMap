"""Read saved evaluations into one report; never run any benchmark stage."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path

from edge_finer_research.data.manifest import sha256_file
from edge_finer_research.reporting.experiment_summary import DATASETS, discover_runs
from edge_finer_research.reporting.provenance import atomic_text, report_lock

DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "results"
METHODS = ("EdgeCAM", "Finer-CAM", "Map Average", "Contrastive EdgeCAM", "SG-CECAM", "GDA-CECAM")
METRICS = ("pixel_f1", "iou", "image_f1", "image_auc", "c_f1")
MISSING = "Test edilmedi"
SQRT = re.compile(r"sqrt|square[_ -]?root|karekök|karekok", re.IGNORECASE)


def read(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def number(value):
    return value if type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1 else None


def evaluation(path, *, sop=None, cam=None):
    """Read published metrics; check saved artefact hashes when a receipt exists."""
    if not path.is_file():
        return None
    receipt_path = path.with_name("evaluation_provenance.json")
    files = {"metrics": path, "per_image": path.with_name("per_image.csv")}
    for key, directory, name in (("sop_completion", sop, "completed.json"), ("cam_metadata", cam, "run_metadata.json"),
                                 ("sop_selection_index", sop, "selection_index.csv"),
                                 ("image_predictions", cam, "image_predictions.csv")):
        if directory is not None:
            files[key] = directory / name
    if sop is not None and read(sop / "completed.json").get("status") != "completed":
        return None
    if cam is not None and read(cam / "completed.json").get("status") != "completed":
        return None
    raw = read(path)
    if receipt_path.is_file():
        hashes = read(receipt_path)["artifact_sha256"]
        if not ({"metrics", "per_image"} <= hashes.keys()):
            raise ValueError(f"Missing metric hashes: {receipt_path}")
        for key, output in files.items():
            if key in hashes and sha256_file(output) != hashes[key]:
                raise ValueError(f"Saved evaluation hash mismatch: {output}")
    values = {metric: number(raw.get(metric)) for metric in METRICS}
    if not any(value is not None for value in values.values()):
        return None
    scope = raw.get("metric_protocol") or {}
    labels = {"fake": "yalnız sahte", "valid_fake": "geçerli GT’li sahte", "all": "tüm görüntüler"}
    note = [labels.get(scope.get("pixel_scope"), "piksel kapsamı kayıtlı değil")]
    if not receipt_path.is_file():
        note.append("eski kayıt; hash makbuzu yok")
    return {"metrics": values, "image_samples": raw.get("image_samples"), "pixel_samples": raw.get("samples"),
            "path": path, "note": "; ".join(note)}


def walk_metrics(root):
    omit = {"00_metadata", "01_shared_training", "01_balanced_training", "06_shared_sop", "logs", "test_runtime",
            "checkpoints", "visualizations"}
    for parent, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in omit and not d.startswith(".") and ".pending." not in d
                         and not d.endswith("_visualizations") and (not d.endswith("_sop") or SQRT.search(d)))
        if "metrics.json" in names:
            yield Path(parent) / "metrics.json"


def sqrt_paths(root, explicit):
    known = sorted(DATASETS, key=len, reverse=True)
    found = dict.fromkeys(explicit)
    for metrics in walk_metrics(root):
        relative = metrics.relative_to(root)
        if not any(SQRT.search(part) for part in relative.parts):
            continue
        tag = next((item for item in known if item in relative.as_posix()), None)
        if tag and metrics not in {path for _, path in found}:
            found[tag, metrics] = None
    return list(found)


def collect(root, extra_sqrt=()):
    cells, notices = {}, []

    def take(key, path, **sources):
        try:
            result = evaluation(path, **sources)
            if result:
                cells.setdefault(key, []).append(result)
        except (OSError, KeyError, TypeError, ValueError) as error:
            if path.is_file():
                notices.append(f"{path.relative_to(root)}: {error}")

    for label, folder in (("Eski", root), ("Dengeli", root / "02_balanced_benchmark")):
        for run in discover_runs(folder):
            if run.dataset in DATASETS and run.sop_expected:
                take((run.dataset, label, run.method), run.evaluation / "metrics.json", sop=run.sop, cam=run.cam)
    for folder in sorted(root.glob("08_danet*")):
        if not folder.is_dir():
            continue
        for tag in DATASETS:
            cam = folder / tag
            take((tag, "Dengeli + DANet adaptörü", "DANet-EdgeCAM"),
                 folder / f"{tag}_sop_evaluation/metrics.json", sop=folder / f"{tag}_sop", cam=cam)
    for tag, path in sqrt_paths(root, extra_sqrt):
        take((tag, "Karekök SOP", "Kayıtlı koşu"), path)
    return cells, notices


def render(root, cells, notices):
    def cell(value):
        return MISSING if value is None else str(value)

    lines = [
        "# Birleştirilmiş benchmark sonuçları", "",
        "Bu rapor yalnız diskte kayıtlı değerlendirmeleri okur; eksik ölçümleri hesaplamaz.",
        "Eski: CASIAv2, EfficientNet-B0 + ArcFace, ağırlıksız karıştırma. Dengeli: aynı sınıflandırıcı ve sabit ayrım, "
        "yalnız eğitimde ters sınıf sıklığıyla örnekleme. Görüntü metrikleri ilgili metrics.json dosyasındaki karardır; "
        "sonradan seçilen validation eşiğiyle karıştırılmamıştır.",
        "DANet: donmuş dengeli epoch 100 + CASIAv2 görüntü etiketleriyle eğitilen beş adaptör checkpoint’i; "
        "testte yeniden eğitim yok. Standart post-SOP: doğrulanmış MCG accurate/top-50, 3×3/1 iterasyon, "
        "EdgeCAM denklem 7–8. GDA kanal/uzam ağırlıklandırmasını CAM’de; SG Sobel’i SOP skorunda kullanır. "
        "Karekök SOP bulunan kayıtlar ayrı gösterilir; standart SOP ile birleştirilmez.",
        "Piksel maskeleri eğitim veya standart SOP aday seçimi için kullanılmaz. CASIAv2 satırları doğrulamadır. "
        "CASIAv1 benchmark’ında bilinen veri örtüşmesi vardır.", "",
    ]
    order = [*((label, method) for label in ("Eski", "Dengeli") for method in METHODS),
             ("Karekök SOP", "Kayıtlı koşu"), ("Dengeli + DANet adaptörü", "DANet-EdgeCAM")]
    for tag, (name, split, _) in DATASETS.items():
        lines += [f"## {name} ({'doğrulama' if split == 'val' else 'test'})", "",
                  "| Koşu | Yöntem | Görüntü n | Piksel n | P-F1 | IoU | I-F1 | AUC | C-F1 | Kaynak / kapsam |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
        present = {(label, method) for dataset, label, method in cells if dataset == tag}
        for label, method in order + sorted(present - set(order)):
            records = cells.get((tag, label, method), [])
            if not records:
                lines.append(f"| {label} | {method} | " + " | ".join([MISSING] * 8) + " |")
                continue
            for item in records:
                scores = [MISSING if item["metrics"][key] is None else f"{item['metrics'][key]:.6f}" for key in METRICS]
                source = item["path"].relative_to(root).as_posix().replace("|", r"\|")
                lines.append("| " + " | ".join((label, method, cell(item["image_samples"]), cell(item["pixel_samples"]),
                                                *scores, f"{source}; {item['note']}")) + " |")
        lines.append("")
    if notices:
        lines += ["## Okunamayan veya doğrulanamayan kayıtlar", "", *[f"- {note}" for note in notices], ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--sqrt-metrics", action="append", default=[], metavar="DATASET=METRICS_JSON",
                        help="Optional explicit path for an unusually named sqrt SOP evaluation under results/")
    args = parser.parse_args()
    root = args.results_root.resolve()
    extra = []
    for value in args.sqrt_metrics:
        tag, sep, name = value.partition("=")
        path = Path(name).resolve()
        if not sep or tag not in DATASETS or not name or not path.is_relative_to(root) or not path.is_file():
            parser.error(f"Expected known DATASET=existing metrics JSON under {root}: {value}")
        extra.append((tag, path))
    output = root / "00_metadata/all_results.md"
    if output.parent.resolve() != output.parent or output.is_symlink():
        parser.error(f"Linked report destination: {output}")
    with report_lock(output.with_suffix(".lock")):
        atomic_text(output, render(root, *collect(root, extra)))
    print(output)


if __name__ == "__main__":
    main()
