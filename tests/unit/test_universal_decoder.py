"""Unit tests for three-tier magic-byte universal decoder & aspect-safe preprocessor."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageOps

from classifyanything.core.exceptions import ImageTooLargeError, InvalidImageError
from classifyanything.infrastructure.image.fast_decoder import (
    UniversalImageDecoder,
    sniff_image_format,
)
from classifyanything.infrastructure.image.preprocessor import ImagePreprocessor


def _make_image_bytes(
    size: tuple[int, int],
    fmt: str,
    mode: str = "RGB",
    color=(40, 120, 220),
) -> bytes:
    buf = io.BytesIO()
    img = Image.new(mode, size, color)
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_decode_jpeg_dct_scaling_4k() -> None:
    raw = _make_image_bytes((3840, 2160), "JPEG")
    assert sniff_image_format(raw) == "JPEG"
    dec = UniversalImageDecoder(target_size=256)
    rgb, meta = dec.decode(raw)
    assert meta.format == "JPEG"
    assert meta.width == 3840 and meta.height == 2160
    # DCT scaling reduces decoded dimensions drastically below 4K!
    assert meta.decoded_width < 3840 and meta.decoded_height < 2160
    assert rgb.dtype == np.uint8 and rgb.shape[2] == 3


@pytest.mark.parametrize("orientation", [2, 3, 4, 5, 6, 7, 8])
def test_opencv_jpeg_applies_exif_orientation_once(orientation: int) -> None:
    image = Image.new("RGB", (124, 86), color=(220, 70, 20))
    image.paste((20, 100, 210), (0, 0, 32, 32))
    exif = Image.Exif()
    exif[274] = orientation
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=95, exif=exif)
    raw = buffer.getvalue()

    with Image.open(io.BytesIO(raw)) as reference:
        expected = np.asarray(ImageOps.exif_transpose(reference).convert("RGB"))
    rgb, meta = UniversalImageDecoder(enable_turbojpeg=False).decode(raw)

    np.testing.assert_allclose(rgb, expected, atol=3)
    assert (meta.width, meta.height) == image.size
    assert (meta.decoded_height, meta.decoded_width) == expected.shape[:2]
    assert meta.decoder_tier == "tier1b_cv2_dct"


def test_decode_png_rgba_white_compositing() -> None:
    # Fully transparent pixel (0, 0, 0, 0) should composite to white (255, 255, 255)
    raw = _make_image_bytes((128, 128), "PNG", mode="RGBA", color=(0, 0, 0, 0))
    dec = UniversalImageDecoder(target_size=256)
    rgb, meta = dec.decode(raw)
    assert meta.format == "PNG"
    assert rgb.shape == (128, 128, 3)
    assert int(rgb[64, 64, 0]) == 255


def test_decode_webp_bmp_tiff_animated_gif() -> None:
    dec = UniversalImageDecoder(target_size=256)
    for fmt in ("WEBP", "BMP", "TIFF"):
        raw = _make_image_bytes((300, 200), fmt)
        rgb, meta = dec.decode(raw)
        assert rgb.shape == (200, 300, 3)
        assert meta.format == fmt

    # Animated GIF (2 frames) -> should cleanly decode frame 0 to RGB
    f1 = Image.new("RGB", (100, 80), (255, 0, 0))
    f2 = Image.new("RGB", (100, 80), (0, 255, 0))
    gif_buf = io.BytesIO()
    f1.save(gif_buf, format="GIF", save_all=True, append_images=[f2], duration=100, loop=0)
    rgb_gif, meta_gif = dec.decode(gif_buf.getvalue())
    assert meta_gif.format == "GIF"
    assert rgb_gif.shape == (80, 100, 3)
    assert int(rgb_gif[10, 10, 0]) > 200


def test_decode_guards_corrupt_and_oversized() -> None:
    dec = UniversalImageDecoder(target_size=256, max_image_bytes=1024)
    with pytest.raises(InvalidImageError):
        dec.decode(b"not an image at all")
    with pytest.raises(ImageTooLargeError):
        dec.decode(b"\xff\xd8\xff" + b"0" * 2048)


def test_preprocessor_extreme_aspect_and_tiny_image() -> None:
    pre = ImagePreprocessor(target_size=256, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    # Ultra-wide panorama 1600x100 -> letterbox padded with gray (128 -> ~0.004 after norm)
    pano = np.full((100, 1600, 3), 255, dtype=np.uint8)
    tensor = pre.preprocess(pano)
    assert tensor.shape == (1, 3, 256, 256)
    assert tensor.dtype == np.float32
    # Top row should be neutral gray padding (~0.0), center should be white (~1.0)
    assert abs(float(tensor[0, 0, 0, 128])) < 0.05
    assert float(tensor[0, 0, 128, 128]) > 0.95

    # Tiny 24x24 icon
    tiny = np.zeros((24, 24, 3), dtype=np.uint8)
    t_tiny = pre.preprocess(tiny)
    assert t_tiny.shape == (1, 3, 256, 256)
    assert np.isclose(float(t_tiny[0, 0, 12, 12]), -1.0, atol=1e-3)

    # Non-uniform per-channel std (CLIP) fallback path
    clip_pre = ImagePreprocessor(
        target_size=224,
        mean=(0.48145466, 0.4578275, 0.40821073),
        std=(0.26862954, 0.26130258, 0.27577711),
    )
    t_clip = clip_pre.preprocess(np.full((224, 224, 3), 255, dtype=np.uint8))
    assert t_clip.shape == (1, 3, 224, 224)
    assert t_clip.flags["C_CONTIGUOUS"]


def test_decode_webp_opaque_rgb_fastpath_and_rgba_alpha() -> None:
    dec = UniversalImageDecoder(target_size=256)
    # Large opaque WebP should trigger RGB direct fast-path and short-side 256 downscale
    opaque_raw = _make_image_bytes((658, 986), "WEBP", mode="RGB", color=(30, 140, 220))
    rgb, meta = dec.decode(opaque_raw)
    assert meta.format == "WEBP"
    assert meta.width == 658 and meta.height == 986
    assert meta.decoder_tier == "tier2_cv2_webp_rgb"
    assert min(meta.decoded_width, meta.decoded_height) == 256
    assert rgb.shape[2] == 3

    # Transparent WebP must preserve white alpha compositing
    rgba_raw = _make_image_bytes((128, 128), "WEBP", mode="RGBA", color=(0, 0, 0, 0))
    rgb_a, meta_a = dec.decode(rgba_raw)
    assert meta_a.format == "WEBP"
    assert int(rgb_a[64, 64, 0]) == 255


def test_decode_real_dataset_exotic_extensions_if_present() -> None:
    ds_dir = Path("data/dataset")
    if not ds_dir.is_dir():
        pytest.skip("Local dataset not present")

    dec = UniversalImageDecoder(target_size=256)
    # Explicitly verify .pic, .avif, .webp, and extensionless files from real dataset!
    picked: list[Path] = []
    for target_ext in (".pic", ".avif", ".webp", ""):
        match = next((p for p in ds_dir.rglob("*") if p.is_file() and p.suffix.lower() == target_ext), None)
        if match is not None:
            picked.append(match)
    assert len(picked) >= 3
    for fp in picked:
        rgb, meta = dec.decode(fp.read_bytes())
        assert rgb.ndim == 3 and rgb.shape[2] == 3
        assert meta.width > 0 and meta.height > 0
