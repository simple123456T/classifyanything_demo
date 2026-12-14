"""Optional CPU backend for the pinned OFA Chinese-CLIP ViT-B/16 checkpoint."""

import hashlib
import time
from pathlib import Path

import numpy as np

from classifyanything.domain.math_ops import l2_normalize


class ChineseClipEngine:
    model_id = "OFA-Sys/chinese-clip-vit-base-patch16"
    backend_name = "torch-chinese-clip-cpu"
    embedding_dim = 512
    scoring_mode = "sigmoid"
    is_ready = False
    target_size = 224

    def __init__(self, folder: Path, threads: int):
        import torch
        from transformers import BertTokenizer, ChineseCLIPImageProcessorPil, ChineseCLIPModel

        with (folder / "pytorch_model.bin").open("rb") as f:
            if (
                hashlib.file_digest(f, "sha256").hexdigest()
                != "7b7b583c210c867410bc6bdb8a55fe14eec62999e0a9ea31ff222dc501f9cfbe"
            ):
                raise ValueError("Unexpected Chinese-CLIP checkpoint")
        if threads:
            torch.set_num_threads(threads)
        self.model = ChineseCLIPModel.from_pretrained(
            folder, local_files_only=True, weights_only=True
        ).eval()
        self.tokenizer = BertTokenizer(vocab=str(folder / "vocab.txt"))
        self.processor = ChineseCLIPImageProcessorPil.from_pretrained(folder, local_files_only=True)
        self.logit_scale = float(self.model.logit_scale.detach())
        self.logit_bias = 0.0

    def preprocess(self, rgb):
        return self.processor(
            images=rgb, return_tensors="np", input_data_format="channels_last"
        ).pixel_values

    def encode_images(self, batch_tensor):
        import torch

        with torch.inference_mode():
            features = self.model.get_image_features(
                pixel_values=torch.from_numpy(batch_tensor)
            ).pooler_output
            return l2_normalize(features.numpy())

    def encode_texts(self, texts):
        import torch

        outputs = []
        with torch.inference_mode():
            for start in range(0, len(texts), 32):
                tokens = self.tokenizer(
                    texts[start : start + 32],
                    padding=True,
                    truncation=True,
                    max_length=128,
                    return_tensors="pt",
                )
                outputs.append(self.model.get_text_features(**tokens).pooler_output.numpy())
        return l2_normalize(np.vstack(outputs))

    def warmup(self, batch_sizes, image_size):
        start = time.perf_counter()
        for n in batch_sizes:
            self.encode_images(np.zeros((n, 3, image_size, image_size), dtype=np.float32))
        self.is_ready = True
        return (time.perf_counter() - start) * 1000

    def close(self):
        self.is_ready = False
