import csv
import io
import json
import runpy
import sys
import shutil
import unittest
import uuid
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from edge_finer_research.data.manifest import read_manifest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def run_script(name, *args):
    script = SCRIPTS / f"{name}.py"
    with redirect_stdout(io.StringIO()), patch.object(sys, "argv", [str(script), *map(str, args)]):
        runpy.run_path(str(script), run_name="__main__")


class CoverageTests(unittest.TestCase):
    def setUp(self):
        runtime = SCRIPTS.parent / "results" / "test_runtime"
        self.root = runtime / uuid.uuid4().hex
        self.root.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, self.root)
        self.data = self.root / "Coverage"
        (self.data / "image").mkdir(parents=True)
        (self.data / "mask").mkdir()
        self.masks = self.root / "derived"
        self.manifest = self.root / "manifest.csv"
        self.build = self.root / "build.json"

    def fixture(self, count=1):
        fake_list = []
        for number in range(1, count + 1):
            authentic = np.full((12, 16, 3), number, np.uint8)
            fake = authentic.copy()
            fake[3:6, 8:11] = 200
            Image.fromarray(authentic).save(self.data / "image" / f"{number}.tiff")
            Image.fromarray(fake).save(self.data / "image" / f"{number}t.TIF")
            target = np.zeros((12, 16), np.uint8)
            target[3:6, 8:11] = 128
            target[2, 8] = 127
            Image.fromarray(target).save(self.data / "mask" / f"{number}forged.tif")
            auxiliary = np.zeros_like(target)
            auxiliary[7:10, 1:4] = 255
            Image.fromarray(auxiliary).save(self.data / "mask" / f"{number}copy.tif")
            Image.fromarray(auxiliary | target).save(self.data / "mask" / f"{number}paste.tiff")
            fake_list.append(rf"C:\old\image\{number}t.tif")
        (self.data / "fake.txt").write_text("\n".join(reversed(fake_list)), encoding="utf-8")
        (self.data / "image" / "Thumbs.db").touch()

    def prepare(self, pairs=1):
        run_script(
            "prepare_coverage_hifi", "--dataset-root", self.data, "--output-mask-root", self.masks,
            "--output-manifest", self.manifest, "--metadata-output", self.build,
            "--expected-count", pairs * 2,
        )

    def audit(self, pairs=1, filename="audit.json"):
        report = self.root / filename
        run_script(
            "audit_manifest", "--manifest", self.manifest, "--image-root", self.data,
            "--mask-root", self.masks, "--verify-hashes", "--require-label-masks",
            "--expected-rows", pairs * 2, "--expected-split", "test", "--expected-label-counts",
            pairs, pairs, "--output", report,
        )
        return json.loads(report.read_text(encoding="utf-8"))

    def test_matching_mask_role_conversion_and_label_audit(self):
        self.fixture(100)
        source = self.data / "mask" / "1forged.tif"
        source_bytes = source.read_bytes()
        self.prepare(100)
        self.prepare(100)
        rows = read_manifest(self.manifest)
        self.assertEqual(rows[0].group_id, rows[1].group_id)
        self.assertEqual([row.label for row in rows[:2]], [0, 1])
        self.assertEqual(rows[1].image_relpath, "image/1t.TIF")
        with Image.open(self.masks / rows[0].mask_relpath) as mask:
            self.assertFalse(np.any(np.asarray(mask)))
        with Image.open(self.masks / rows[1].mask_relpath) as mask:
            expected = np.zeros((12, 16), np.uint8)
            expected[3:6, 8:11] = 255
            np.testing.assert_array_equal(np.asarray(mask), expected)
        self.assertEqual(source.read_bytes(), source_bytes)
        build = json.loads(self.build.read_text(encoding="utf-8"))
        self.assertEqual(build["selected_role"], "forged")
        self.assertEqual(build["official_release_byte_equivalence"], "not_verified")
        self.assertEqual(set(build["pairs"][0]["mask_roles"]), {"forged", "copy", "paste"})
        self.assertEqual(len(list(Path(build["preview_dir"]).glob("*.png"))), 12)
        audit = self.audit(100)
        self.assertEqual(audit["error_count"], 0)
        self.assertEqual(audit["rows"], 200)
        self.assertEqual(audit["empty_authentic_mask_count"], 100)
        self.assertEqual(audit["mixed_tampered_mask_count"], 100)
        self.assertEqual(audit["label_counts"], {"0": 100, "1": 100})

    def test_duplicate_list_entry_and_missing_image(self):
        self.fixture()
        fake_list = self.data / "fake.txt"
        fake_list.write_text("1t.TIF\n1T.tif\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate fake.txt"):
            self.prepare()
        fake_list.write_text("2t.tif\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Missing image"):
            self.prepare()

    def test_missing_forged_gt_never_falls_back_to_an_auxiliary(self):
        self.fixture()
        (self.data / "mask" / "1forged.tif").rename(self.data / "mask" / "1other.tif")
        with self.assertRaisesRegex(ValueError, "Expected forged GT"):
            self.prepare()
        self.assertFalse(self.manifest.exists())

    def test_wrong_dimensions_empty_and_inverted_gt(self):
        self.fixture()
        gt_path = self.data / "mask" / "1forged.tif"
        for mask, error in [
            (np.zeros((2, 2), np.uint8), "Mask/image size mismatch"),
            (np.zeros((12, 16), np.uint8), "Expected foreground and background"),
        ]:
            with self.subTest(error=error):
                Image.fromarray(mask).save(gt_path)
                with self.assertRaisesRegex(ValueError, error):
                    self.prepare()
        inverted = np.full((12, 16), 255, np.uint8)
        inverted[3:6, 8:11] = 0
        Image.fromarray(inverted).save(gt_path)
        with self.assertRaisesRegex(ValueError, "polarity ambiguous or inverted"):
            self.prepare()
        self.assertFalse(self.manifest.exists())

    def test_audit_rejects_modified_authentic_mask(self):
        self.fixture()
        self.prepare()
        authentic = read_manifest(self.manifest)[0]
        Image.new("L", (16, 12), 255).save(self.masks / authentic.mask_relpath)
        with self.assertRaisesRegex(RuntimeError, "Manifest audit found"):
            self.audit()
        report = json.loads((self.root / "audit.json").read_text(encoding="utf-8"))
        self.assertIn("authentic mask must be empty", [issue["message"] for issue in report["issues"]])

    def test_evaluation_uses_both_image_classes_and_fake_pixels(self):
        self.fixture()
        self.prepare()
        predictions = self.root / "predictions"
        predictions.mkdir()
        image_predictions = self.root / "image_predictions.csv"
        with image_predictions.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["sample_id", "label", "predicted_label", "fake_score"])
            for row in read_manifest(self.manifest):
                writer.writerow([row.sample_id, row.label, row.label, 0.8 if row.label else 0.2])
                with Image.open(self.masks / row.mask_relpath) as mask:
                    prediction = np.asarray(mask) > 0 if row.label else np.ones((12, 16), bool)
                np.save(predictions / f"{row.sample_id}__post_sop.npy", prediction)
        output = self.root / "eval"
        run_script(
            "evaluate", "--manifest", self.manifest, "--mask-root", self.masks,
            "--prediction-dir", predictions, "--image-predictions", image_predictions,
            "--output-dir", output, "--split", "test", "--prediction-suffix", "__post_sop.npy",
            "--pixel-scope", "fake",
        )
        report = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(report["samples"], 1)
        for metric in ("image_auc", "image_f1", "pixel_f1", "iou", "c_f1"):
            self.assertEqual(report[metric], 1.0)
