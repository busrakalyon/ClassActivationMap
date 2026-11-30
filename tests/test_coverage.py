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

from edge_finer_research.data.manifest import read_manifest, sha256_file


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
REVISED_IDS = (41, 48, 55, 56, 57, 58, 59, 61, 95)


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

    def fixture(self, count=1, *, numbers=None):
        fake_list = []
        if numbers is None:
            numbers = range(1, count + 1)
        for number in numbers:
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

    def prepare(self, pairs=1, overrides=None):
        override_args = ["--mask-override-root", overrides] if overrides is not None else []
        run_script(
            "prepare_coverage_hifi", "--dataset-root", self.data, "--output-mask-root", self.masks,
            "--output-manifest", self.manifest, "--metadata-output", self.build,
            "--expected-count", pairs * 2, *override_args,
        )

    def correction_fixture(self, *, full=False):
        if full:
            self.fixture(100)
        else:
            self.fixture(numbers=REVISED_IDS)
        overrides = self.root / "fixes"
        payload = overrides / "COVERAGE revised masks"
        payload.mkdir(parents=True)
        for pair in REVISED_IDS:
            for role in ("copy", "forged", "paste"):
                stem = f"{pair}{role}"
                raw = next((self.data / "mask").glob(stem + ".tif*"))
                shutil.copyfile(raw, payload / f"{stem}.tif")
                Image.new("L", (19, 12), 0).save(raw)
        return overrides, payload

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

    def test_documented_size_mismatch_requires_explicit_override(self):
        self.correction_fixture()
        with self.assertRaisesRegex(ValueError, r"Mask/image size mismatch: .*41copy\.tif"):
            self.prepare(len(REVISED_IDS))
        self.assertFalse(self.manifest.exists())

    def test_incomplete_published_override_set_is_rejected(self):
        overrides, payload = self.correction_fixture()
        (payload / "41copy.tif").unlink()
        with self.assertRaisesRegex(ValueError, r"Missing published override TIFFs.*41copy\.tif"):
            self.prepare(len(REVISED_IDS), overrides)
        self.assertFalse(self.manifest.exists())

    def test_unexpected_override_role_or_pair_is_rejected(self):
        overrides, payload = self.correction_fixture()
        for filename in ("42forged.tif", "41source.tif"):
            with self.subTest(filename=filename):
                extra = payload / filename
                shutil.copyfile(payload / "41copy.tif", extra)
                with self.assertRaisesRegex(ValueError, f"Unexpected override TIFF: .*{filename}"):
                    self.prepare(len(REVISED_IDS), overrides)
                extra.unlink()
        self.assertFalse(self.manifest.exists())

    def test_override_with_wrong_size_or_non_tiff_content_is_rejected(self):
        overrides, payload = self.correction_fixture()
        wrong = payload / "41copy.tif"
        Image.new("L", (19, 12)).save(wrong)
        with self.assertRaisesRegex(ValueError, r"Override mask/image size mismatch: .*41copy\.tif"):
            self.prepare(len(REVISED_IDS), overrides)
        Image.new("L", (16, 12)).save(wrong, format="PNG")
        with self.assertRaisesRegex(ValueError, r"Expected single-frame TIFF: .*41copy\.tif"):
            self.prepare(len(REVISED_IDS), overrides)
        self.assertFalse(self.manifest.exists())

    def test_corrected_dataset_audits_all_images_and_masks_with_provenance(self):
        overrides, payload = self.correction_fixture(full=True)
        original = self.data / "mask" / "41copy.tif"
        original_hash = sha256_file(original)
        self.prepare(100, overrides)
        self.prepare(100, overrides)
        report = json.loads(self.build.read_text(encoding="utf-8"))
        self.assertEqual(report["selected_role"], "forged")
        self.assertEqual(report["images_resolution_checked"], 200)
        self.assertEqual(report["raw_masks_resolution_checked"], 300)
        self.assertEqual(report["effective_masks_resolution_checked"], 300)
        self.assertEqual(len(report["raw_mask_resolution_mismatches"]), 27)
        self.assertEqual(report["mask_override_count"], 27)
        fixed = report["mask_override"]
        self.assertEqual(fixed["pair_ids"], list(map(str, REVISED_IDS)))
        self.assertEqual(fixed["sha256_by_filename"]["41copy.tif"], sha256_file(payload / "41copy.tif"))
        self.assertEqual({path.name for path in Path(fixed["corrected_preview_dir"]).glob("*.png")},
                         {f"pair_{pair}.png" for pair in REVISED_IDS})
        pair = report["pairs"][40]
        self.assertEqual(pair["pair_id"], "41")
        self.assertEqual(pair["images"][1]["sha256"], sha256_file(self.data / "image/41t.TIF"))
        copy = pair["mask_roles"]["copy"]
        self.assertEqual(copy["raw"]["sha256"], original_hash)
        self.assertEqual(copy["raw"]["shape_hw"], [12, 19])
        self.assertFalse(copy["raw"]["matches_image_resolution"])
        self.assertEqual(copy["override"]["shape_hw"], [12, 16])
        self.assertTrue(copy["override"]["matches_image_resolution"])
        self.assertEqual(copy["used_source"], "published_override")
        self.assertIsNone(report["pairs"][0]["mask_roles"]["forged"]["override"])
        self.assertEqual(sha256_file(original), original_hash)
        row = next(row for row in read_manifest(self.manifest) if row.sample_id.endswith("__41t"))
        with Image.open(self.masks / row.mask_relpath) as derived, Image.open(payload / "41forged.tif") as fixed_gt:
            np.testing.assert_array_equal(np.asarray(derived) > 0, np.asarray(fixed_gt) >= 128)
        audit = self.audit(100)
        self.assertEqual(audit["error_count"], 0)
        self.assertEqual(audit["empty_authentic_mask_count"], 100)
        self.assertEqual(audit["mixed_tampered_mask_count"], 100)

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
