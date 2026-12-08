import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_all_results import collect, render
from edge_finer_research.data.manifest import sha256_file
from edge_finer_research.reporting.provenance import atomic_json


class AllResultsTests(unittest.TestCase):
    def test_reads_all_families_separately_and_keeps_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tag = "casia_v2_val"
            for parent in (root / "02_edgecam", root / "02_balanced_benchmark/02_edgecam",
                           root / "08_danet_casia_v2_val"):
                atomic_json(parent / tag / "completed.json", {"status": "completed"})
                atomic_json(parent / f"{tag}_sop/completed.json", {"status": "completed"})
                atomic_json(parent / f"{tag}_sop_evaluation/metrics.json", {"pixel_f1": 0, "iou": 0.1, "samples": 219})
            sqrt = root / "09_sqrt_sop" / tag / "metrics.json"
            atomic_json(sqrt, {"pixel_f1": 0.3, "iou": 0.2, "samples": 219})
            cells, notices = collect(root)
            self.assertFalse(notices)
            self.assertEqual({label for dataset, label, _ in cells if dataset == tag},
                             {"Eski", "Dengeli", "Dengeli + DANet adaptörü", "Karekök SOP"})
            output = render(root, cells, notices)
            self.assertIn("0.000000", output)
            self.assertIn("0.300000", output)
            self.assertIn("Test edilmedi", output)
            self.assertIn("CASIAv2 validation (doğrulama)", output)

    def test_modified_evaluation_is_not_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "08_danet_columbia"
            tag = "columbia_full"
            atomic_json(folder / tag / "completed.json", {"status": "completed"})
            atomic_json(folder / f"{tag}_sop/completed.json", {"status": "completed"})
            metrics = folder / f"{tag}_sop_evaluation/metrics.json"
            atomic_json(metrics, {"pixel_f1": 0.3})
            csv = metrics.with_name("per_image.csv")
            csv.write_text("sample_id,pixel_f1\na,0.3\n", encoding="utf-8")
            atomic_json(metrics.with_name("evaluation_provenance.json"), {
                "artifact_sha256": {"metrics": sha256_file(metrics), "per_image": sha256_file(csv)},
            })
            self.assertTrue(collect(root)[0])
            atomic_json(metrics, {"pixel_f1": 0.9})
            cells, notices = collect(root)
            self.assertFalse(cells)
            self.assertIn("hash mismatch", notices[0])
