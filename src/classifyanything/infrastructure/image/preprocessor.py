"""Vectorized image preprocessing (aspect-safe resize + fused SIMD normalization)."""

from __future__ import annotations

import cv2
import numpy as np


class ImagePreprocessor:
    """Fast RGB uint8 -> contiguous NCHW float32 tensor converter."""

    def __init__(
        self,
        *,
        target_size: int = 256,
        mean: list[float] | tuple[float, ...] = (0.5, 0.5, 0.5),
        std: list[float] | tuple[float, ...] = (0.5, 0.5, 0.5),
        extreme_aspect_ratio: float = 3.0,
    ) -> None:
        self.target_size = target_size
        self.extreme_aspect_ratio = extreme_aspect_ratio
        mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
        std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
        # Precompute fused scale & shift: (x / 255.0 - mean) / std = x * scale + shift
        self._scale = (1.0 / (255.0 * std_arr)).astype(np.float32)
        self._shift = (-mean_arr / std_arr).astype(np.float32)
        # Fast C++ SIMD cv2.dnn.blobFromImage path when per-channel std is uniform (e.g. SigLIP 2)
        std_vals = [float(x) for x in std]
        mean_vals = [float(x) for x in mean]
        self._use_cv2_blob = (
            len(std_vals) == 3
            and abs(std_vals[0] - std_vals[1]) < 1e-6
            and abs(std_vals[1] - std_vals[2]) < 1e-6
        )
        self._blob_scale = 1.0 / (255.0 * std_vals[0]) if self._use_cv2_blob else 0.0
        self._blob_mean = (
            mean_vals[0] * 255.0,
            mean_vals[1] * 255.0,
            mean_vals[2] * 255.0,
        )

    def _resize_aspect_safe(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        size = self.target_size
        if h == size and w == size:
            return rgb

        ratio = max(w / max(h, 1), h / max(w, 1))
        if ratio > self.extreme_aspect_ratio:
            # Letterbox pad extreme panoramas / long chat screenshots to preserve shapes
            scale = size / max(w, h)
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            interp = cv2.INTER_CUBIC if min(w, h) < 64 else cv2.INTER_LINEAR
            resized = cv2.resize(rgb, (new_w, new_h), interpolation=interp)
            canvas = np.full((size, size, 3), 128, dtype=np.uint8)
            y0 = (size - new_h) // 2
            x0 = (size - new_w) // 2
            canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
            return canvas

        interp = cv2.INTER_CUBIC if min(w, h) < 64 else cv2.INTER_LINEAR
        return cv2.resize(rgb, (size, size), interpolation=interp)

    def preprocess(self, rgb: np.ndarray) -> np.ndarray:
        """Convert RGB uint8 (H, W, 3) -> contiguous float32 (1, 3, S, S)."""
        resized = self._resize_aspect_safe(rgb)
        if self._use_cv2_blob:
            # Single C++ SIMD pass fusing uint8->float32, mean/std norm, and HWC->NCHW
            return cv2.dnn.blobFromImage(
                resized,
                scalefactor=self._blob_scale,
                mean=self._blob_mean,
                swapRB=False,
                crop=False,
            )
        # Fallback vectorized multiply-add when per-channel std differs (e.g. CLIP)
        normed = resized.astype(np.float32)
        normed *= self._scale
        normed += self._shift
        chw = np.transpose(normed, (2, 0, 1))
        return np.ascontiguousarray(chw[np.newaxis, ...], dtype=np.float32)

    def preprocess_batch(self, images: list[np.ndarray]) -> np.ndarray:
        """Convert list of RGB uint8 arrays -> contiguous float32 (B, 3, S, S)."""
        if self._use_cv2_blob and images:
            resized_list = [self._resize_aspect_safe(rgb) for rgb in images]
            return cv2.dnn.blobFromImages(
                resized_list,
                scalefactor=self._blob_scale,
                mean=self._blob_mean,
                swapRB=False,
                crop=False,
            )
        batch = np.empty(
            (len(images), 3, self.target_size, self.target_size), dtype=np.float32
        )
        for idx, rgb in enumerate(images):
            resized = self._resize_aspect_safe(rgb)
            normed = resized.astype(np.float32)
            normed *= self._scale
            normed += self._shift
            batch[idx] = np.transpose(normed, (2, 0, 1))
        return batch
