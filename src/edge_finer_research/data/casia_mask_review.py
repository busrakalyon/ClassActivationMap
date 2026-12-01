"""Review and binarize the single published CASIAv1 mask with three intermediate values."""
from __future__ import annotations

import hashlib
import json
import shutil
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from .manifest import sha256_file

IMAGE_NAME = "Sp_D_NNN_R_cha0084_sec0061_0369.jpg"
MASK_PATH = Path("Sp/Sp_D_NNN_R_cha0084_sec0061_0369_gt.png")
SOURCE_SHA256 = "49bcac09654d376bdda30cc20a5909353114da65248f7eaa3ce5d36beed07ba9"
SOURCE_URL = (
    "https://github.com/namtpham/casia1groundtruth/blob/c22a1922d820fa6da4fbe030f0dbee8394d5edd2/"
    "CASIA%201.0%20groundtruth.zip"
)
REFERENCE_IMAGE_SHA256 = "1c0f05a188047f2ec5e4fe950240497de3dfac36ee22344b48122b9174c02daf"
REFERENCE_IMAGE_URL = "https://drive.google.com/file/d/14f3jU2VsxTYopgSE1Vvv4hMlFvpAKHUY/view"
SIZE = (384, 256)
THRESHOLD = 128
EXPECTED_HISTOGRAM = {0: 65267, 52: 1, 64: 1, 76: 1, 255: 33034}
PREVIEW_FILE = "overlay_preview.png"
DIAGNOSTICS_FILE = "mask_diagnostics.json"
REVIEW_FILE = "casia_0369_mask_review.json"


def threshold_mask(gray: Image.Image) -> Image.Image:
    binary = gray.point([255 if value >= THRESHOLD else 0 for value in range(256)])
    if binary.getextrema() != (0, 255):
        raise ValueError("0369 threshold would produce an empty or full mask")
    return binary


def diagnose_mask(path: Path) -> tuple[dict, Image.Image, Image.Image]:
    if path.name != MASK_PATH.name:
        raise ValueError(f"0369 review applies only to {MASK_PATH.name}")
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError(f"0369 source PNG differs from the published Pham mask SHA256: {digest}")
    with Image.open(BytesIO(payload)) as original:
        if (original.format, original.mode, original.size) != ("PNG", "RGB", SIZE):
            raise ValueError(f"0369 source mask must be a native RGB PNG with size {SIZE}")
        gray = original.convert("L")
        histogram = {value: count for value, count in enumerate(gray.histogram()) if count}
        if histogram != EXPECTED_HISTOGRAM:
            raise ValueError(f"0369 source mask histogram differs: {histogram}")
        binary = threshold_mask(gray)
        values = np.asarray(gray)
        positions = np.argwhere((values != 0) & (values != 255))
        intermediate_pixels = [
            {"x": int(x), "y": int(y), "rgb": list(original.getpixel((int(x), int(y)))),
             "grayscale": int(values[y, x]), "output": int(binary.getpixel((int(x), int(y))))}
            for y, x in positions
        ]
    output_counts = binary.histogram()
    return ({
        "original_mask_sha256": digest, "original_mask_source": SOURCE_URL,
        "original_mask_path": str(path.resolve()), "mask_relpath": MASK_PATH.as_posix(),
        "size_wh": list(SIZE), "input_mode": "RGB",
        "grayscale_histogram": {str(value): count for value, count in histogram.items()},
        "coordinate_system": "zero-based (x, y), origin at top-left",
        "intermediate_pixels": intermediate_pixels,
        "transform": {"grayscale": "Pillow convert('L')", "threshold": THRESHOLD,
                      "foreground_rule": "grayscale >= 128", "output_mode": "L", "output_values": [0, 255]},
        "foreground_pixels": output_counts[255], "background_pixels": output_counts[0],
    }, gray, binary)


def create_overlay(image: Image.Image, gray: Image.Image, binary: Image.Image, pixels: list[dict]) -> Image.Image:
    width, height = image.size
    header = 22
    preview = Image.new("RGB", (2 * width, 2 * (height + header)), "#202020")
    overlay = Image.composite(Image.blend(image, Image.new("RGB", image.size, "#ff4040"), 0.42), image, binary)
    inner_boundary = ImageChops.subtract(binary, binary.filter(ImageFilter.MinFilter(3)))
    outline = Image.composite(Image.new("RGB", image.size, "#44ff66"), image, inner_boundary)
    panels = (
        ("Manipulated image", image), ("Published mask (grayscale)", gray),
        ("Foreground >=128 (red)", overlay), ("Foreground boundary (green)", outline),
    )
    draw = ImageDraw.Draw(preview)
    for index, (label, panel) in enumerate(panels):
        x = (index % 2) * width
        y = (index // 2) * (height + header)
        draw.text((x + 6, y + 4), label, fill="white")
        preview.paste(panel, (x, y + header))
    for pixel in pixels:
        x, y = width + pixel["x"], header + pixel["y"]
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), outline="yellow", width=1)
    return preview


def load_mask_review(view: Path, original_root: Path) -> dict:
    receipt = json.loads((view / REVIEW_FILE).read_text(encoding="utf-8"))
    if (receipt.get("schema_version"), receipt.get("visual_review"), receipt.get("reviewed_mask_root"),
            receipt.get("original_mask_root")) != (
        1, "alignment_and_foreground_polarity_confirmed", str(view.resolve()), str(original_root.resolve())
    ):
        raise ValueError("0369 reviewed mask view does not match its source or visual approval")
    basis = receipt.get("visual_review_basis")
    if basis not in {"verified_archive_image", "confirmed_local_overlay"} or (
        basis == "verified_archive_image" and receipt.get("image_sha256") != REFERENCE_IMAGE_SHA256
    ):
        raise ValueError("0369 visual review evidence does not match the archived image")
    preview_path = Path(receipt["preview_path"])
    if (preview_path.name != PREVIEW_FILE or sha256_file(preview_path) != receipt.get("preview_sha256")
            or sha256_file(preview_path.with_name(DIAGNOSTICS_FILE)) != receipt.get("diagnostics_sha256")):
        raise ValueError("0369 approved preview or diagnostics checksum differs")
    source = (original_root / MASK_PATH).resolve()
    destination = (view / MASK_PATH).resolve()
    if not source.is_relative_to(original_root.resolve()) or not destination.is_relative_to(view.resolve()):
        raise ValueError("0369 mask path escapes its root")
    diagnostics, _, binary = diagnose_mask(source)
    if any(receipt.get(key) != value for key, value in diagnostics.items()):
        raise ValueError("0369 mask review source diagnostics differ")
    if sha256_file(destination) != receipt.get("derived_mask_sha256"):
        raise ValueError("0369 derived PNG hash differs from its review")
    with Image.open(destination) as derived:
        if (derived.format, derived.mode, derived.size) != ("PNG", "L", SIZE) or derived.tobytes() != binary.tobytes():
            raise ValueError("0369 derived pixels differ from the approved threshold")
    return receipt


def copy_mask_view(original_root: Path, view: Path, source_files: list[Path], binary: Image.Image) -> Path:
    if view.resolve().is_relative_to(original_root.resolve()):
        raise ValueError("New mask view must be outside the original mask root")
    files = []
    for path in source_files:
        relative = path.relative_to(original_root)
        resolved = path.resolve()
        if not resolved.is_relative_to(original_root.resolve()):
            raise ValueError(f"Mask path escapes its original root: {path}")
        files.append((relative, resolved))
    if sum(relative == MASK_PATH for relative, _ in files) != 1:
        raise ValueError("Published 0369 mask must be present once in the source view")
    view.mkdir(parents=True, exist_ok=False)
    for relative, source in files:
        destination = view / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if relative == MASK_PATH:
            with destination.open("xb") as output:
                binary.save(output, format="PNG")
        else:
            shutil.copyfile(source, destination)
    return view / MASK_PATH
