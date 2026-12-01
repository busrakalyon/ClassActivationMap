from __future__ import annotations

from collections import defaultdict


def cell(value) -> str:
    if value is None:
        return "—"
    if type(value) is bool:
        return "evet" if value else "hayır"
    return str(value).replace("|", r"\|").replace("\n", " ")


def decimal(value, places: int = 4) -> str:
    return f"{value:.{places}f}" if value is not None else "—"


def table(headers, rows) -> list[str]:
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(map(cell, row)) + " |" for row in rows),
    ]


def metric_table(runs: list[dict]) -> list[str]:
    keys = ("image_auc", "image_f1", "positive_class_f1_diagnostic", "pixel_f1", "iou", "c_f1")
    completed = [run for run in runs if run["identity"]["status"] == "completed"]
    group_keys = {run["comparison_key"] for run in completed}
    maxima = {}
    if len(completed) > 1 and len(group_keys) == 1 and None not in group_keys:
        for key in keys:
            values = [run["metrics"][key] for run in completed if run["metrics"][key] is not None]
            if len(values) > 1:
                maxima[key] = max(values)
    rows = []
    for run in runs:
        metrics = run["metrics"]
        row = [run["identity"]["method"]]
        for key in keys:
            value = metrics[key]
            text = decimal(value)
            row.append(f"**{text}**" if value is not None and value == maxima.get(key) else text)
        row += [run["metric_protocol"].get("image_level_samples"),
                run["metric_protocol"].get("pixel_level_samples"), run["identity"]["status"]]
        rows.append(row)
    return table(("Yöntem", "AUC", "I-F1", "Pozitif F1", "P-F1", "IoU", "C-F1",
                  "Görüntü n", "Piksel n", "Durum"), rows)


def render_summary(summary: dict) -> str:
    runs, counts = summary["runs"], summary["status_counts"]
    git = summary["report_repository"]
    lines = [
        "# ClassActivationMap — deney özeti", "",
        f"Rapor deposu commit’i `{cell(git['commit'])}` · Kirli çalışma ağacı {cell(git['dirty_working_tree'])}.",
        f"Rapor durumu `{summary['generation_status']}` · {counts['completed']} tamamlandı, "
        f"{counts['partial']} kısmi, {counts['failed']} başarısız.",
    ]
    if not runs:
        return "\n".join(lines + ["", "Keşfedilebilen deney çıktısı yok.", "", "[Ayrıntılı JSON](experiment_summary.json)", ""])

    groups = defaultdict(list)
    for run in runs:
        identity = run["identity"]
        groups[identity["dataset"], identity["split"]].append(run)
    datasets = []
    for group in groups.values():
        title = group[0]["identity"]
        values = {(run["dataset"]["images"], run["dataset"]["authentic"], run["dataset"]["fake"])
                  for run in group if run["dataset"]["fake"] is not None}
        sizes = next(iter(values)) if len(values) == 1 else (None, None, None)
        correction = next((run["dataset"]["ground_truth"]["corrections"] for run in group
                           if run["dataset"]["ground_truth"]["corrections"]), None)
        note = (f"{cell(correction['published_mask_replacements'])} maske düzeltmesi, "
                f"{cell(correction['auxiliary_size_exceptions'])} yardımcı maske istisnası") if correction else None
        benchmark = next((run["dataset"]["benchmark_inventory"] for run in group
                          if run["dataset"].get("benchmark_inventory")), None)
        if benchmark:
            overlap = benchmark.get("overlap_vs_casia_v2") or {}
            exact = [sum(overlap.get(split, {}).get("exact_right_images_by_label", {}).values())
                     for split in ("train", "val")]
            note = f"{benchmark['benchmark_label']}. CASIAv2 kesin train/val {exact[0]}/{exact[1]}."
            if benchmark["pixel_exclusion_count"]:
                note += f" Piksel GT dışı {benchmark['pixel_exclusion_count']}."
        datasets.append((title["dataset_name"], title["split"], *sizes, note))
    lines += ["", "## Veri setleri", "", *table(("Veri seti", "Split", "Toplam", "Gerçek", "Sahte", "Not"), datasets)]
    models = sorted({f"{model['backbone']} + {model['classifier']} (`{model['target_cam_layer']}`)"
                     for run in runs if (model := run["model"])["backbone"]})
    lines += ["", "## Model ve koşular", "",
              "Kayıtlı model/katman: " + (", ".join(models) if models else "—"), "",
              *table(("Deney", "Yöntem", "Veri seti", "Durum", "Provenance"),
                     [(r["identity"]["experiment_id"], r["identity"]["method"], r["identity"]["dataset_name"],
                       r["identity"]["status"], r["dataset"]["ground_truth"]["status"]) for r in runs])]
    for group in groups.values():
        identity = group[0]["identity"]
        lines += ["", f"## {identity['dataset_name']} ({cell(identity['split'])})", "", *metric_table(group)]
    lines += ["", "## EdgeCAM’e göre P-F1 farkı", "",
              *table(("Yöntem", "Veri seti", "Mutlak", "Göreli (%)"), [
                  (r["identity"]["method"], r["identity"]["dataset_name"],
                   decimal(r["delta_vs_edgecam"]["pixel_f1_absolute"], 6),
                   decimal(r["delta_vs_edgecam"]["pixel_f1_relative_percent"], 2))
                  for r in runs if r["delta_vs_edgecam"]
              ])]
    lines += ["", "## Checkpoint ve epoch denetimi", ""]
    epoch_rows, sop_rows = [], []
    for run in runs:
        identity, stats = run["identity"], run["cam"]["valid_epochs_per_image"]
        model, sop, parity = run["model"]["checkpoints"], run["sop"], run["classification_parity"]
        name = (identity["method"], identity["dataset_name"])
        epochs = " / ".join((cell(stats["min"]), decimal(stats["mean"], 2), cell(stats["max"])))
        if stats["observed_images"] != stats["expected_images"]:
            epochs += f" ({stats['observed_images']}/{cell(stats['expected_images'])})"
        epoch_rows.append((*name, model["expected_count"], model["discovered_count"], model["processed_count"],
                           epochs, stats["zero_valid_epoch_images"]))
        same_cache = sop["same_mcg_cache_as_edgecam"]
        if same_cache == "same_recorded_path_content_unverified":
            same_cache = "aynı kayıtlı yol"
        verification = {"recorded_verified": "metadata", "verified_log": "doğrulama kaydı"}.get(sop["mcg_verification"], "—")
        sop_rows.append((*name, parity["passed"], sop["successful_samples"], verification, same_cache,
                         sop["pre_sop_pixel_threshold"]))
    lines += table(("Yöntem", "Veri seti", "Beklenen", "Bulunan", "İşlenen", "Geçerli epoch min/ort/maks", "Sıfır"), epoch_rows)
    lines += ["", "Map Average iki kaynak CAM’i okur ve checkpoint işlemez.", "",
              "## Parite, SOP ve MCG", "",
              *table(("Yöntem", "Veri seti", "Parite", "SOP n", "MCG doğrulaması",
                      "EdgeCAM cache eşliği", "SOP öncesi eşik"), sop_rows), "",
              "SOP seçiminde sürekli CAM skorlanır. Görüntü ve piksel örnek sayıları ayrı raporlanır.",
              "", "## Uyarılar", ""]
    warnings = sorted(summary["warnings"], key=lambda w: (w["severity"] != "error", w["code"]))
    lines += [f"- {item['message']} ({item['count']} kayıt)" for item in warnings[:12]]
    if len(warnings) > 12:
        lines.append(f"- Ayrıca {len(warnings) - 12} uyarı türü JSON’da.")
    if not warnings:
        lines.append("Kayıtlı uyarı yok.")
    lines += ["", "[Ayrıntılı JSON](experiment_summary.json) · Koşuların kaynak dosya yolları JSON’da.", ""]
    return "\n".join(lines)


def render_run(run: dict) -> str:
    identity, dataset = run["identity"], run["dataset"]
    sop, cam, checkpoints = run["sop"], run["cam"], run["model"]["checkpoints"]
    epochs = cam["valid_epochs_per_image"]
    lines = [f"# {identity['method']} — {identity['dataset_name']}", "",
             f"Deney {identity['experiment_id']} · `{identity['run_id']}` · **{identity['status']}**",
             f"Split {cell(identity['split'])} · Commit `{cell(identity['git_commit'])}` · {cell(dataset['images'])} görüntü.",
             "", *metric_table([run]), "",
             f"- Checkpoint beklenen/bulunan/işlenen: {cell(checkpoints['expected_count'])} / "
             f"{cell(checkpoints['discovered_count'])} / {cell(checkpoints['processed_count'])}.",
             f"- Geçerli epoch min/ort/maks: {cell(epochs['min'])} / {decimal(epochs['mean'], 2)} / "
             f"{cell(epochs['max'])}. Sıfır geçerli: {cell(epochs['zero_valid_epoch_images'])}.",
             f"- Sınıflandırma paritesi {cell(run['classification_parity']['passed'])}. "
             f"SOP {cell(sop['applied'])}. SOP öncesi eşik {cell(sop['pre_sop_pixel_threshold'])}.",
             f"- Değerlendirme kaydı `{dataset['ground_truth']['status']}`.", "",
             "## Uyarılar", ""]
    lines.extend(f"- {item['message']} ({item['count']} kayıt)" for item in run["warnings"])
    if not run["warnings"]:
        lines.append("Kayıtlı uyarı yok.")
    return "\n".join(lines + ["", "[Ayrıntılı JSON](experiment_summary.json)", ""])
