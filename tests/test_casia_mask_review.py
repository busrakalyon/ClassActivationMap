from __future__ import annotations

import json
import shutil
import sys
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import numpy as np
from PIL import Image

from edge_finer_research.data import casia_mask_review as review
from edge_finer_research.data.benchmarks import build_casia, build_plus, inspect_mask, parse_mvss_index
from edge_finer_research.data.manifest import ManifestRow, sha256_file, write_manifest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import review_casia_0369_mask as review_cli


class CasiaMaskReviewTests(unittest.TestCase):
    def setUp(self):
        self.root = REPO / "results/test_runtime" / uuid4().hex
        self.images, self.masks, self.preview, self.view = (
            self.root / name for name in ("images", "masks", "preview", "view")
        )
        self.images.mkdir(parents=True)
        (self.masks / "Sp").mkdir(parents=True)
        self.addCleanup(shutil.rmtree, self.root)
        self.source = self.masks / review.MASK_PATH
        self.points = [(117, 9, 64), (365, 15, 76), (179, 17, 52)]
        width, height = review.SIZE
        values = np.zeros((height, width), np.uint8)
        values.ravel()[-33034:] = 255
        for x, y, value in self.points:
            values[y, x] = value
        self.raw = values
        Image.fromarray(values).convert("RGB").save(self.source)
        self.source_hash = sha256_file(self.source)
        patcher = patch.object(review, "SOURCE_SHA256", self.source_hash)
        patcher.start()
        self.addCleanup(patcher.stop)
        Image.new("RGB", review.SIZE, "brown").save(self.images / review.IMAGE_NAME)
        self.other_image = "Sp_D_NNN_R_cha0001_sec0002_0370.jpg"
        self.other_mask = f"Sp/{Path(self.other_image).stem}_gt.png"
        Image.new("RGB", review.SIZE, "blue").save(self.images / self.other_image)
        Image.fromarray(np.where(values >= 128, 255, 0).astype(np.uint8)).save(self.masks / self.other_mask)
        self.rows = [
            ManifestRow(f"sample{idx}", "casia_v1", "test", f"group{idx}", name, mask, 1,
                        image_sha256=sha256_file(self.images / name), mask_sha256=sha256_file(self.masks / mask),
                        width=width, height=height)
            for idx, (name, mask) in enumerate(((review.IMAGE_NAME, review.MASK_PATH.as_posix()),
                                               (self.other_image, self.other_mask)))
        ]
        self.items = parse_mvss_index("\n".join(
            f"./CASIAv1/TP/Sp/{row.image_relpath} ./CASIAv1/mask/{row.mask_relpath} 1" for row in self.rows
        ))
        self.manifest = self.root / "original.csv"
        write_manifest(self.rows, self.manifest)

    def make_preview(self):
        review_cli.preview(Namespace(manifest=self.manifest, image_root=self.images, mask_root=self.masks, output_dir=self.preview))

    def approve_preview(self, confirm=True):
        review_cli.approve(Namespace(preview_dir=self.preview, output_mask_root=self.view, confirm_alignment_and_polarity=confirm))

    def audit(self, *, view=None, allow=False):
        return build_casia(self.items, self.rows, self.images, self.masks, allow_pixel_exclusions=allow,
                           reviewed_mask_view=view)

    def test_original_diagnostics_and_threshold_preserve_binary_membership(self):
        info, _, binary = review.diagnose_mask(self.source)
        self.assertEqual(info["original_mask_sha256"], self.source_hash)
        self.assertEqual(info["foreground_pixels"], 33034)
        self.assertEqual(info["background_pixels"], 65270)
        self.assertEqual(info["intermediate_pixels"], [
            {"x": x, "y": y, "grayscale": value, "rgb": [value] * 3, "output": 0}
            for x, y, value in self.points
        ])
        np.testing.assert_array_equal(np.asarray(binary) == 255, self.raw == 255)
        self.assertEqual(np.count_nonzero((self.raw > 0) != (np.asarray(binary) > 0)), 3)
        for level in (127, 128):
            with self.assertRaisesRegex(ValueError, "empty or full"):
                review.threshold_mask(Image.new("L", (2, 2), level))

    def test_published_mask_hash_and_filename_are_enforced(self):
        original_hash = review.SOURCE_SHA256
        with patch.object(review, "SOURCE_SHA256", "0" * len(original_hash)):
            with self.assertRaisesRegex(ValueError, "published Pham mask SHA256"):
                review.diagnose_mask(self.source)
        with self.assertRaisesRegex(ValueError, "applies only"):
            review.diagnose_mask(self.masks / self.other_mask)

    def test_preview_binds_visual_approval_without_modifying_source(self):
        self.make_preview()
        with Image.open(self.preview / review.PREVIEW_FILE) as panel:
            self.assertEqual(panel.width, 2 * review.SIZE[0])
        self.assertEqual(json.loads((self.preview / review.DIAGNOSTICS_FILE).read_text())["visual_review"], "pending")
        with self.assertRaisesRegex(ValueError, "explicitly confirm"):
            self.approve_preview(confirm=False)
        self.assertFalse(self.view.exists())
        self.approve_preview()
        self.assertEqual(sha256_file(self.source), self.source_hash)
        self.assertEqual((self.masks / self.other_mask).read_bytes(), (self.view / self.other_mask).read_bytes())
        self.assertEqual(review.load_mask_review(self.view, self.masks)["foreground_pixels"], 33034)
        with self.assertRaises(FileExistsError):
            self.approve_preview()

    def test_approved_audit_uses_derived_hash_and_plus_shares_it(self):
        with self.assertRaisesRegex(ValueError, "binary foreground"):
            inspect_mask(self.source, review.SIZE)
        _, details = self.audit(allow=True)
        self.assertEqual(len(details["errors"]), 1)
        self.make_preview()
        self.approve_preview()
        rows, details = self.audit(view=self.view)
        self.assertFalse(details["errors"])
        self.assertFalse(details["pixel_exclusions"])
        self.assertEqual(details["mask_preprocessing"][0]["original_mask_sha256"], self.source_hash)
        self.assertEqual(rows[0].mask_sha256, sha256_file(self.view / review.MASK_PATH))
        plus, errors = build_plus(self.items, rows, self.images, self.root / "corel", self.root)
        self.assertFalse(errors)
        self.assertEqual((plus[0].mask_relpath, plus[0].mask_sha256), (rows[0].mask_relpath, rows[0].mask_sha256))

    def test_exact_reference_image_reuses_confirmed_visual_review(self):
        digest = sha256_file(self.images / review.IMAGE_NAME)
        with (patch.object(review_cli, "REFERENCE_IMAGE_SHA256", digest),
              patch.object(review, "REFERENCE_IMAGE_SHA256", digest)):
            self.make_preview()
            self.approve_preview(confirm=False)
            receipt = review.load_mask_review(self.view, self.masks)
        self.assertEqual(receipt["visual_review_basis"], "verified_archive_image")

    def test_other_masks_keep_the_strict_audit_and_approved_png_cannot_drift(self):
        self.make_preview()
        self.approve_preview()
        changed = self.raw.copy()
        changed[9, 117] = 255
        Image.fromarray(changed).save(self.view / self.other_mask)
        _, details = self.audit(view=self.view)
        self.assertIn("binary foreground", details["errors"][0]["reason"])
        Image.new("L", review.SIZE, 255).save(self.view / review.MASK_PATH)
        with self.assertRaisesRegex(ValueError, "derived PNG hash"):
            self.audit(view=self.view)

    def test_changed_image_cannot_use_an_earlier_preview(self):
        self.make_preview()
        Image.new("RGB", review.SIZE, "blue").save(self.images / review.IMAGE_NAME)
        with self.assertRaisesRegex(ValueError, "image changed"):
            self.approve_preview()
        self.assertFalse(self.view.exists())


if __name__ == "__main__":
    unittest.main()
