"""Three-tier magic-byte universal image decoder.

Never relies on file extensions (handles .pic, extensionless, .jfif, .webp, .avif, .heic, etc.):
- Tier 1A: PyTurboJPEG DCT hardware-scaled decode (if libturbojpeg available)
- Tier 1B: Pure-bytes JPEG SOF dimension sniff + OpenCV bundled libjpeg-turbo IMREAD_REDUCED_*
- Tier 2 : OpenCV cv2.imdecode for PNG / static WebP / BMP / TIFF (with white-bg RGBA compositing)
- Tier 3 : Pillow + pillow-heif universal catch-all (AVIF, HEIC/HEIF, animated GIF/WebP, ICO, CMYK, 16-bit)
"""

from __future__ import annotations

import io
import struct
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from classifyanything.core.exceptions import ImageTooLargeError, InvalidImageError
from classifyanything.core.logging import get_logger
from classifyanything.domain.entities import ImageMeta

logger = get_logger(__name__)
_CV2_IMREAD_COLOR_RGB = getattr(cv2, "IMREAD_COLOR_RGB", None)

# Register pillow-heif once for AVIF / HEIC / HEIF support
try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
    _HEIF_AVAILABLE = True
except Exception:
    _HEIF_AVAILABLE = False

# Optional PyTurboJPEG (Linux Docker with libturbojpeg0 or Windows with turbojpeg.dll)
try:
    from turbojpeg import TJFLAG_FASTDCT, TJFLAG_FASTUPSAMPLE, TJPF_RGB, TurboJPEG

    _TURBOJPEG_CLASS: Any = TurboJPEG
except Exception:
    _TURBOJPEG_CLASS = None
    TJFLAG_FASTDCT = 0
    TJFLAG_FASTUPSAMPLE = 0
    TJPF_RGB = 0


def sniff_image_format(data: bytes) -> str:
    """Detect real image container format strictly from magic bytes."""
    n = len(data)
    if n < 12:
        return "UNKNOWN"
    if data[:3] == b"\xff\xd8\xff":
        return "JPEG"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WEBP"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "GIF"
    if data[:2] == b"BM":
        return "BMP"
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return "TIFF"
    if data[:4] == b"\x00\x00\x01\x00":
        return "ICO"
    if data[4:8] == b"ftyp":
        brand = data[8:12]
        if brand in (b"avif", b"avis"):
            return "AVIF"
        if brand in (b"heic", b"heix", b"hevc", b"hevx", b"mif1", b"msf1"):
            return "HEIF"
        return "ISOBMFF"
    return "UNKNOWN"


def _parse_jpeg_header(data: bytes) -> tuple[int, int, int]:
    """Parse JPEG (width, height, exif_orientation) from raw bytes in <0.05ms.

    Returns (0, 0, 1) if markers are non-standard (caller falls back safely).
    """
    n = len(data)
    if n < 4 or data[0] != 0xFF or data[1] != 0xD8:
        return 0, 0, 1

    width = 0
    height = 0
    orientation = 1
    pos = 2

    while pos + 4 <= n:
        if data[pos] != 0xFF:
            pos += 1
            continue
        while pos < n and data[pos] == 0xFF:
            pos += 1
        if pos >= n:
            break
        marker = data[pos]
        pos += 1

        # Standalone markers without length
        if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
            continue
        # Start of Scan -> stop scanning metadata
        if marker == 0xDA:
            break
        if pos + 2 > n:
            break
        seg_len = (data[pos] << 8) | data[pos + 1]
        if seg_len < 2 or pos + seg_len > n:
            break

        # APP1 EXIF orientation check
        if marker == 0xE1 and orientation == 1 and seg_len > 14:
            orientation = _parse_exif_orientation(data[pos + 2 : pos + seg_len])

        # SOF markers carrying image dimensions
        if marker in (
            0xC0,
            0xC1,
            0xC2,
            0xC3,
            0xC5,
            0xC6,
            0xC7,
            0xC9,
            0xCA,
            0xCB,
            0xCD,
            0xCE,
            0xCF,
        ):
            if pos + 7 <= n:
                height = (data[pos + 3] << 8) | data[pos + 4]
                width = (data[pos + 5] << 8) | data[pos + 6]
                break

        pos += seg_len

    return width, height, orientation


def _parse_exif_orientation(app1: bytes) -> int:
    """Fast minimal EXIF tag 0x0112 (Orientation) extractor."""
    if not app1.startswith(b"Exif\x00\x00") or len(app1) < 16:
        return 1
    tiff = app1[6:]
    if tiff[:2] == b"II":
        endian = "<"
    elif tiff[:2] == b"MM":
        endian = ">"
    else:
        return 1
    try:
        ifd0_offset = struct.unpack_from(f"{endian}I", tiff, 4)[0]
        if ifd0_offset + 2 > len(tiff):
            return 1
        num_entries = struct.unpack_from(f"{endian}H", tiff, ifd0_offset)[0]
        entry_pos = ifd0_offset + 2
        for _ in range(min(num_entries, 64)):
            if entry_pos + 12 > len(tiff):
                break
            tag = struct.unpack_from(f"{endian}H", tiff, entry_pos)[0]
            if tag == 0x0112:
                val = struct.unpack_from(f"{endian}H", tiff, entry_pos + 8)[0]
                return val if 1 <= val <= 8 else 1
            entry_pos += 12
    except Exception:
        return 1
    return 1


def _apply_exif_orientation(rgb: np.ndarray, orientation: int) -> np.ndarray:
    """Apply standard EXIF orientation transforms via fast NumPy/OpenCV ops."""
    if orientation == 1:
        return rgb
    if orientation == 2:
        return cv2.flip(rgb, 1)
    if orientation == 3:
        return cv2.rotate(rgb, cv2.ROTATE_180)
    if orientation == 4:
        return cv2.flip(rgb, 0)
    if orientation == 5:
        return cv2.flip(cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE), 1)
    if orientation == 6:
        return cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE)
    if orientation == 7:
        return cv2.flip(cv2.rotate(rgb, cv2.ROTATE_90_COUNTERCLOCKWISE), 1)
    if orientation == 8:
        return cv2.rotate(rgb, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return rgb


def _parse_webp_header(data: bytes) -> tuple[int, int, bool, bool]:
    """Parse WebP (width, height, has_alpha, is_animated) from RIFF header in <0.02ms."""
    n = len(data)
    if n < 30 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        return 0, 0, True, False

    chunk_fourcc = data[12:16]
    # VP8X (Extended WebP): flags at byte 20, canvas width-1 at [24:27], height-1 at [27:30]
    if chunk_fourcc == b"VP8X" and n >= 30:
        flags = data[20]
        has_alpha = bool(flags & 0x10)
        is_animated = bool(flags & 0x02)
        w = 1 + (data[24] | (data[25] << 8) | (data[26] << 16))
        h = 1 + (data[27] | (data[28] << 8) | (data[29] << 16))
        return w, h, has_alpha, is_animated

    # Simple Lossy VP8: sync code 0x9d 0x01 0x2a at [23:26], 14-bit w/h at [26:30]
    if chunk_fourcc == b"VP8 " and n >= 30 and data[23:26] == b"\x9d\x01\x2a":
        w = struct.unpack_from("<H", data, 26)[0] & 0x3FFF
        h = struct.unpack_from("<H", data, 28)[0] & 0x3FFF
        return w, h, False, False

    # Simple Lossless VP8L: signature 0x2f at byte 20, 14-bit (w-1), 14-bit (h-1), alpha bit
    if chunk_fourcc == b"VP8L" and n >= 25 and data[20] == 0x2F:
        bits = struct.unpack_from("<I", data, 21)[0]
        w = (bits & 0x3FFF) + 1
        h = ((bits >> 14) & 0x3FFF) + 1
        has_alpha = bool((bits >> 28) & 1)
        return w, h, has_alpha, False

    return 0, 0, True, b"ANIM" in data[:128]


def _normalize_cv2_to_rgb_uint8(
    img: np.ndarray,
    *,
    target_size: int = 256,
    max_dim: int = 512,
) -> np.ndarray:
    """Convert OpenCV decoded matrix (BGR/BGRA/Gray/16-bit) to RGB uint8 with fast white alpha bg.

    Downscales oversized >max_dim images in C++ SIMD *before* color/alpha conversion while preserving
    exact aspect ratio: for normal aspect ratios scales short side to target_size (cutting downstream
    cvtColor + resize pixel work by 40-75% with zero loss for target_size x target_size inference).
    """
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        ratio = max(w / max(h, 1), h / max(w, 1))
        if ratio <= 3.0 and min(h, w) > target_size:
            scale = target_size / min(h, w)
        else:
            scale = max_dim / max(h, w)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    if img.dtype == np.uint16:
        img = (img >> 8).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    channels = img.shape[2]
    if channels == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if channels == 4:
        # Fast path: most screenshots/PNGs are 100% opaque (alpha == 255 everywhere)
        alpha_u8 = img[:, :, 3]
        if int(alpha_u8.min()) == 255:
            return cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
        # Contiguous BGR->RGB first, then alpha blend on the already-compact tile
        rgb_fg = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB).astype(np.float32)
        alpha = alpha_u8[:, :, np.newaxis].astype(np.float32) * (1.0 / 255.0)
        composited = rgb_fg * alpha + 255.0 * (1.0 - alpha)
        return np.clip(composited, 0.0, 255.0).astype(np.uint8)
    return img[:, :, :3]


class UniversalImageDecoder:
    """Production-hardened three-tier magic-byte image decoder."""

    def __init__(
        self,
        *,
        target_size: int = 256,
        max_image_bytes: int = 20 * 1024 * 1024,
        max_image_pixels: int = 50_000_000,
        enable_turbojpeg: bool = True,
    ) -> None:
        self.target_size = target_size
        self.max_image_bytes = max_image_bytes
        self.max_image_pixels = max_image_pixels
        Image.MAX_IMAGE_PIXELS = max_image_pixels

        self._turbojpeg: Any = None
        self._turbo_scales: list[tuple[int, int]] = []
        if enable_turbojpeg and _TURBOJPEG_CLASS is not None:
            try:
                self._turbojpeg = _TURBOJPEG_CLASS()
                # Sort ascending by effective scale ratio num/denom
                self._turbo_scales = sorted(
                    self._turbojpeg.scaling_factors,
                    key=lambda sf: sf[0] / sf[1],
                )
                logger.info("turbojpeg_enabled", scaling_factors=len(self._turbo_scales))
            except Exception:
                self._turbojpeg = None

    def _pick_turbo_scale(self, width: int, height: int) -> tuple[int, int]:
        min_dim = min(width, height)
        if min_dim <= 0:
            return (1, 1)
        min_desired = self.target_size * 1.25
        for num, denom in self._turbo_scales:
            if (min_dim * num) / denom >= min_desired:
                return (num, denom)
        return (1, 1)

    def _pick_cv2_jpeg_flag(self, width: int, height: int) -> int:
        min_dim = min(width, height)
        if min_dim <= 0:
            return cv2.IMREAD_COLOR
        min_desired = self.target_size * 1.25
        if min_dim / 8.0 >= min_desired:
            return cv2.IMREAD_REDUCED_COLOR_8
        if min_dim / 4.0 >= min_desired:
            return cv2.IMREAD_REDUCED_COLOR_4
        if min_dim / 2.0 >= min_desired:
            return cv2.IMREAD_REDUCED_COLOR_2
        return cv2.IMREAD_COLOR

    def decode(self, raw_bytes: bytes) -> tuple[np.ndarray, ImageMeta]:
        """Decode arbitrary valid image bytes into RGB uint8 ndarray + metadata."""
        byte_len = len(raw_bytes)
        if byte_len == 0:
            raise InvalidImageError("Empty image payload")
        if byte_len > self.max_image_bytes:
            raise ImageTooLargeError(
                f"Image size {byte_len} exceeds limit {self.max_image_bytes} bytes"
            )

        fmt = sniff_image_format(raw_bytes)

        # Tier 1: JPEG fast-path with DCT downsampling
        if fmt == "JPEG":
            orig_w, orig_h, orientation = _parse_jpeg_header(raw_bytes)
            if orig_w > 0 and orig_h > 0 and orig_w * orig_h > self.max_image_pixels:
                raise ImageTooLargeError(
                    f"Image dimensions {orig_w}x{orig_h} exceed pixel limit {self.max_image_pixels}"
                )

            # Tier 1A: PyTurboJPEG if libturbojpeg shared lib is present
            if self._turbojpeg is not None:
                try:
                    sf = self._pick_turbo_scale(orig_w, orig_h)
                    rgb = self._turbojpeg.decode(
                        raw_bytes,
                        pixel_format=TJPF_RGB,
                        scaling_factor=sf,
                        flags=TJFLAG_FASTDCT | TJFLAG_FASTUPSAMPLE,
                    )
                    if rgb is not None and rgb.size > 0:
                        rgb = _apply_exif_orientation(rgb, orientation)
                        dec_h, dec_w = rgb.shape[:2]
                        return rgb, ImageMeta(
                            format="JPEG",
                            width=orig_w or dec_w,
                            height=orig_h or dec_h,
                            decoded_width=dec_w,
                            decoded_height=dec_h,
                            bytes_size=byte_len,
                            decoder_tier="tier1a_turbojpeg",
                        )
                except Exception:
                    pass

            # Tier 1B: OpenCV bundled libjpeg-turbo DCT reduced decode (zero external DLL!)
            try:
                flag = self._pick_cv2_jpeg_flag(orig_w, orig_h)
                if _CV2_IMREAD_COLOR_RGB is not None:
                    # Keep the DCT reduction bits and select RGB for the JPEG decoder.
                    flag = (flag & ~cv2.IMREAD_COLOR) | _CV2_IMREAD_COLOR_RGB
                arr = np.frombuffer(raw_bytes, dtype=np.uint8)
                decoded = cv2.imdecode(arr, flag)
                if decoded is not None and decoded.size > 0:
                    # OpenCV applies EXIF orientation while decoding.
                    rgb = (
                        decoded
                        if _CV2_IMREAD_COLOR_RGB is not None
                        else cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
                    )
                    dec_h, dec_w = rgb.shape[:2]
                    return rgb, ImageMeta(
                        format="JPEG",
                        width=orig_w or dec_w,
                        height=orig_h or dec_h,
                        decoded_width=dec_w,
                        decoded_height=dec_h,
                        bytes_size=byte_len,
                        decoder_tier="tier1b_cv2_dct",
                    )
            except Exception:
                pass

        # Tier 2: OpenCV native C++ path for PNG / static WebP / BMP / TIFF
        if fmt == "WEBP":
            orig_w, orig_h, has_alpha, is_animated = _parse_webp_header(raw_bytes)
            if orig_w > 0 and orig_h > 0 and orig_w * orig_h > self.max_image_pixels:
                raise ImageTooLargeError(
                    f"Image dimensions {orig_w}x{orig_h} exceed pixel limit {self.max_image_pixels}"
                )
            if not is_animated:
                try:
                    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
                    # Skip alpha channel allocation when WebP header guarantees opaque RGB
                    cv_flag = cv2.IMREAD_UNCHANGED if has_alpha else cv2.IMREAD_COLOR
                    img = cv2.imdecode(arr, cv_flag)
                    if img is not None and img.size > 0:
                        h, w = img.shape[:2]
                        if w * h > self.max_image_pixels:
                            raise ImageTooLargeError(
                                f"Image dimensions {w}x{h} exceed pixel limit {self.max_image_pixels}"
                            )
                        rgb = _normalize_cv2_to_rgb_uint8(
                            img,
                            target_size=self.target_size,
                            max_dim=max(512, self.target_size * 2),
                        )
                        dec_h, dec_w = rgb.shape[:2]
                        return rgb, ImageMeta(
                            format="WEBP",
                            width=orig_w or w,
                            height=orig_h or h,
                            decoded_width=dec_w,
                            decoded_height=dec_h,
                            bytes_size=byte_len,
                            decoder_tier="tier2_cv2_webp_rgb" if not has_alpha else "tier2_cv2",
                        )
                except ImageTooLargeError:
                    raise
                except Exception:
                    pass

        if fmt in ("PNG", "BMP", "TIFF"):
            try:
                arr = np.frombuffer(raw_bytes, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
                if img is not None and img.size > 0:
                    h, w = img.shape[:2]
                    if w * h > self.max_image_pixels:
                        raise ImageTooLargeError(
                            f"Image dimensions {w}x{h} exceed pixel limit {self.max_image_pixels}"
                        )
                    rgb = _normalize_cv2_to_rgb_uint8(
                        img,
                        target_size=self.target_size,
                        max_dim=max(512, self.target_size * 2),
                    )
                    dec_h, dec_w = rgb.shape[:2]
                    return rgb, ImageMeta(
                        format=fmt,
                        width=w,
                        height=h,
                        decoded_width=dec_w,
                        decoded_height=dec_h,
                        bytes_size=byte_len,
                        decoder_tier="tier2_cv2",
                    )
            except ImageTooLargeError:
                raise
            except Exception:
                pass

        # Tier 3: Universal Pillow + pillow-heif fallback (AVIF, HEIC, GIF, animated WebP, ICO, CMYK, etc.)
        try:
            with Image.open(io.BytesIO(raw_bytes)) as pil_img:
                # Take first frame if animated (GIF / WebP / TIFF)
                if getattr(pil_img, "is_animated", False):
                    pil_img.seek(0)
                w, h = pil_img.size
                if w * h > self.max_image_pixels:
                    raise ImageTooLargeError(
                        f"Image dimensions {w}x{h} exceed pixel limit {self.max_image_pixels}"
                    )
                detected_fmt = (pil_img.format or fmt or "UNKNOWN").upper()
                pil_img = ImageOps.exif_transpose(pil_img)

                if pil_img.mode in ("RGBA", "LA") or (
                    pil_img.mode == "P" and "transparency" in pil_img.info
                ):
                    rgba = pil_img.convert("RGBA")
                    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                    rgb_img = Image.alpha_composite(bg, rgba).convert("RGB")
                else:
                    rgb_img = pil_img.convert("RGB")

                rgb = np.asarray(rgb_img, dtype=np.uint8)
                dec_h, dec_w = rgb.shape[:2]
                return rgb, ImageMeta(
                    format=detected_fmt,
                    width=w,
                    height=h,
                    decoded_width=dec_w,
                    decoded_height=dec_h,
                    bytes_size=byte_len,
                    decoder_tier="tier3_pillow_heif" if _HEIF_AVAILABLE else "tier3_pillow",
                )
        except ImageTooLargeError:
            raise
        except Image.DecompressionBombError as exc:
            raise ImageTooLargeError(f"Decompression bomb rejected: {exc}") from exc
        except Exception as exc:
            raise InvalidImageError(
                f"Unable to decode image (sniffed={fmt}, size={byte_len}B): {exc}"
            ) from exc
