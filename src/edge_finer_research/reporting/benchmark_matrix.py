"""Seven benchmark editions by six measured methods, plus published reference rows."""
from __future__ import annotations

import json
from pathlib import Path

from .render import decimal, table

METHOD_ORDER = ("EdgeCAM", "Finer-CAM", "Map Average", "Contrastive EdgeCAM", "SG-CECAM", "GDA-CECAM")
METHOD_KEYS = ("edgecam", "finer_cam", "map_average", "contrastive_edgecam", "sg_cecam", "gda_cecam")
EDITIONS = {
    "casia_v2_val": ("CASIAv2 validation", "val", "Existing fixed validation split and accepted GT"),
    "casia_v1_benchmark": ("CASIAv1, overlap-known", "test", "Published 800/920 and reviewed Pham 0369 GT"),
    "casia_v1plus_benchmark": ("CASIAv1plus, MVSS-Net", "test", "Pinned Corel index, 800/920, audited overlap and shared fake GT"),
    "coverage_hifi_test": ("COVERAGE, HiFi-IFDL", "test", "Reviewed 100/100 forged masks and 27 corrections"),
    "columbia_full": ("Columbia color uncompressed", "test", "Official 183/180 TIFF/BMP and independently verified region GT"),
    "imd2020_real_life": ("IMD2020 real-life", "test", "Audited 414/2010 with originals/fake crosswalk and reviewed GT"),
    "nist16_nc2016": ("NIST16 / NC2016 Kickoff", "test", "Authorized NC2016 and published 564-fake subset"),
}
PAPER_URL = "https://doi.org/10.1016/j.eswa.2024.123501"
# Zhou et al., Table 3 and 4, Ours, p. 7. Table 5 ablation IoU is excluded.
# Columns here are AUC, I-F1, P-F1, C-F1. These are literature, never measured results.
LITERATURE = {
    "casia_v1_benchmark": (0.836, 0.806, 0.338, 0.476),
    "coverage_hifi_test": (0.729, 0.343, 0.262, 0.297),
    "columbia_full": (0.897, 0.733, 0.470, 0.573),
    "imd2020_real_life": (0.642, 0.613, 0.242, 0.347),
    "nist16_nc2016": (None, None, 0.254, None),
}
KEYS = ("image_auc", "image_f1", "pixel_f1", "c_f1")


def build_matrix(results: Path, runs: list[dict], commit: str | None) -> dict:
    progress_path = results / "00_metadata/full_benchmark_progress.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8")).get("datasets", {}) if progress_path.is_file() else {}
    indexed = {}
    for run in runs:
        key = run["identity"]["dataset"], run["identity"]["method"]
        indexed.setdefault(key, []).append(run)
    datasets = []
    for tag, (name, split, edition) in EDITIONS.items():
        details = progress.get(tag, {})
        statuses = details.get("methods", {})
        cells = []
        for method, key in zip(METHOD_ORDER, METHOD_KEYS, strict=True):
            matching = indexed.get((tag, method), [])
            if len(matching) != 1:
                evidence = statuses.get(key, details)
                state = evidence.get("status")
                status = "blocked" if state == "blocked" else "failed" if state == "failed" else "pending"
                if matching:
                    reason, status = "Multiple registered runs for the same dataset edition/method", "blocked"
                else:
                    reason = evidence.get("reason") or edition
                cells.append({"method": method, "status": status, "reason": reason, "image_samples": None,
                              "pixel_samples": None, "metrics": dict.fromkeys((*KEYS, "iou"))})
                continue
            run = matching[0]
            run_status = run["identity"]["status"]
            detail = run.get("last_attempt") or {}
            inventory = run["dataset"].get("benchmark_inventory") or {}
            excluded = inventory.get("pixel_exclusion_count")
            cells.append({
                "method": method, "status": run_status, "reason": detail.get("reason"),
                "image_samples": run["metric_protocol"].get("image_level_samples"),
                "pixel_samples": run["metric_protocol"].get("pixel_level_samples"),
                "pixel_exclusions": excluded, "pixel_scope": run["metric_protocol"].get("pixel_scope"),
                "exclusion_reason": (
                    f"{excluded} audited invalid/missing masks" if excluded else None
                ),
                "metrics": run["metrics"], "diagnostics": run.get("metric_diagnostics"),
                "identity": run["identity"], "dataset_provenance": run["dataset"], "model": run["model"],
                "cam": run["cam"], "sop": run["sop"], "sources": run["sources"],
                "attention_diagnostics": run.get("attention_diagnostics"),
            })
        published = None
        if tag in LITERATURE:
            published = {
                "metric_scope": "Zhou et al. paper protocol; MCG-reconstructed SOP, releases and overlap in this repo can differ",
                "paper": PAPER_URL, "tables": "Table 1 (p. 5); Tables 3 and 4 (p. 7)",
                "metrics": {**dict(zip(KEYS, LITERATURE[tag], strict=True)), "iou": None},
            }
        states = {cell["status"] for cell in cells}
        overall = ("completed" if states == {"completed"} else "partial" if "completed" in states or "partial" in states
                   else "blocked" if "blocked" in states else "failed" if "failed" in states else "pending")
        datasets.append({"dataset": tag, "name": name, "split": split, "edition": edition, "status": overall, "methods": cells,
                         "literature": published, "progress": details})
    return {"schema_version": 1, "report_commit": commit, "datasets": datasets,
            "excluded_from_primary_matrix": [run["identity"]["run_id"] for run in runs
                                             if run["identity"]["experiment_id"] in {"5A", "5B", "5C"}]}


def render_matrix(matrix: dict) -> str:
    lines = [
        "# Tam benchmark — altı yöntem", "",
        f"Rapor commit’i `{matrix['report_commit']}`.", "",
        "Post-SOP P-F1 ve IoU, geçerli GT’li sahte örnekler üzerinde görüntü başına makro ortalamadır.",
        "I-F1 = harmonic(sensitivity, specificity). C-F1 = harmonic(I-F1, P-F1).",
        "CASIAv1 ile CASIAv1plus ortak sahte/GT ve SOP girdileriyle bağımsız piksel tekrarları oluşturmaz.",
        "NIST16 564 sahte içeren alt kümedir. Image AUC, I-F1, specificity ve C-F1 bu kapsamda tanımsızdır.",
        "Literatür satırlarında veri dağıtımı, GT kapsamı ve SOP kaynakları farklı olabilir.",
    ]
    for data in matrix["datasets"]:
        lines += ["", f"## {data['name']} ({data['split']})", "", data["edition"], ""]
        keys = ("pixel_f1", "iou", "image_f1", "image_auc", "c_f1")
        rows = [(cell["method"], cell["status"], cell["image_samples"], cell["pixel_samples"],
                 *(decimal(cell["metrics"].get(key)) for key in keys),
                 cell.get("exclusion_reason") or cell.get("reason")) for cell in data["methods"]]
        if paper := data["literature"]:
            rows.append(("Zhou vd. EdgeCAM", "literature", None, None,
                         *(decimal(paper["metrics"].get(key)) for key in keys), "Tablo 3–4"))
        lines += table(("Yöntem", "Durum", "Image n", "Pixel n", "P-F1", "IoU", "I-F1", "AUC", "C-F1", "Not"), rows)
        if paper := data["literature"]:
            lines += ["", f"[Zhou vd. EdgeCAM]({paper['paper']}) · {paper['tables']}."]
        comparisons = []
        for cell in data["methods"]:
            if cell["status"] != "completed":
                continue
            paired = (cell.get("attention_diagnostics") or {}).get("paired_diagnostics") or {}
            comparisons.extend((cell["method"], parent, item.get("samples"), decimal(item.get("pixel_f1_delta"), 6),
                                decimal(item.get("iou_delta"), 6)) for parent, item in paired.get("comparisons", {}).items()
                               if item.get("status") == "verified")
        if comparisons:
            lines += ["", "Eşleştirilmiş farklar mutlak [0,1] metrik ölçeğindedir.", "",
                      *table(("Yöntem", "Referans", "Eşleşen n", "ΔP-F1", "ΔIoU"), comparisons)]
    return "\n".join(lines + ["", "[Makine-okunur rapor](full_benchmark.json)", ""])
