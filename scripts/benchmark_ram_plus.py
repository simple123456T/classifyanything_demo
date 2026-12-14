"""CPU RAM++ open-set runner. Uses the pinned upstream Swin and an inference-only tagging head."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch
from freeze_lab import LAB, gallery, images
from PIL import Image
from torch.nn import functional as F


def verify(path: Path, expected: str):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected artifact {path}")


def backbone(state):
    # Pinned upstream 7cb804a8609e9f4b1a50b7f31436d2df40bb9481. DropPath is disabled in eval.
    src = LAB / "upstream/ram/models/swin_transformer.py"
    verify(src, "6ad728f9eb9276b292cbdabe6f3f77bfea3c8603b8b672ec02331c9d467c386c")
    source = src.read_text("utf8").replace(
        "from timm.models.layers import DropPath, to_2tuple, trunc_normal_",
        "from torch.nn.modules.utils import _pair as to_2tuple\nfrom torch.nn.init import trunc_normal_",
    )
    temp = LAB / "swin_eval.py"
    temp.write_text(source, encoding="utf8")
    spec = importlib.util.spec_from_file_location("swin_eval", temp)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    net = mod.SwinTransformer(
        img_size=384,
        embed_dim=192,
        depths=[2, 2, 18, 2],
        num_heads=[6, 12, 24, 48],
        window_size=12,
        drop_path_rate=0.0,
    )
    weights = {
        k.removeprefix("visual_encoder."): v
        for k, v in state.items()
        if k.startswith("visual_encoder.")
    }
    net.load_state_dict(weights, strict=True, assign=True)
    return net.eval()


def linear(x, state, key):
    return F.linear(x, state[key + ".weight"], state[key + ".bias"])


def head(image, queries, state):
    # RAM++ pools the descriptions per image and cross-attends each class to the 145 image tokens.
    affinities = F.normalize(image[:, 0], dim=-1) @ queries.flatten(0, 1).T / 0.07
    weights = affinities.reshape(len(image), *queries.shape[:2]).softmax(-1)
    x = F.relu(linear(torch.einsum("bnd,ndh->bnh", weights, queries), state, "wordvec_proj"))

    def split(t):
        return t.view(len(t), -1, 4, 192).transpose(1, 2)

    def residual(x, y, k):
        y = linear(y, state, k + ".dense")
        return F.layer_norm(
            x + y, (768,), state[k + ".LayerNorm.weight"], state[k + ".LayerNorm.bias"], 1e-12
        )

    for layer in range(2):
        prefix = f"tagging_head.encoder.layer.{layer}."
        att = prefix + "crossattention."
        q = split(linear(x, state, att + "self.query"))
        k = split(linear(image, state, att + "self.key"))
        v = split(linear(image, state, att + "self.value"))
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape_as(x)
        x = residual(x, y, att + "output")
        x = residual(x, F.gelu(linear(x, state, prefix + "intermediate.dense")), prefix + "output")
    return torch.sigmoid(linear(x, state, "fc")).squeeze(-1)


def encode_text(paths):
    from transformers import CLIPModel, CLIPTokenizer

    folder = LAB / "clip"
    verify(
        folder / "pytorch_model.bin",
        "ec89c7b09c749a60aae3c9cd910516f24b58214a7df060b48962d14c469cfbf0",
    )
    model = CLIPModel.from_pretrained(folder, local_files_only=True, weights_only=True).eval()
    tok = CLIPTokenizer.from_pretrained(folder, local_files_only=True)
    en = json.loads((LAB / "english.json").read_text("utf8"))
    results = []
    for prompts in [
        [p.rsplit(" / ", 1)[-1] for p in paths],
        [t.format(en[p]) for p in paths for t in ["{}", "a photo of {}", "an image showing {}"]],
    ]:
        inputs = tok(prompts, padding=True, max_length=77, truncation=True, return_tensors="pt")
        vec = model.get_text_features(**inputs).pooler_output
        results.append(F.normalize(vec, dim=-1).reshape(len(paths), -1, 512))
    return results


@torch.inference_mode()
def main():
    torch.set_num_threads(6)
    ref, rows, test = gallery()
    paths = ref["categories"]
    rows = [r for r, t in zip(rows, test, strict=True) if t]
    queries = encode_text(paths)
    file = LAB / "ram/ram_plus_swin_large_14m.pth"
    verify(file, "497c178836ba66698ca226c7895317e6e800034be986452dbd2593298d50e87d")
    state = torch.load(file, map_location="cpu", mmap=True, weights_only=True)["model"]
    net = backbone(state)
    outputs = []
    times = []
    for i, rgb in enumerate(images(ref, rows, 384)):
        img = (
            np.asarray(
                Image.fromarray(rgb).resize((384, 384), Image.Resampling.BILINEAR), dtype=np.float32
            )
            / 255
        )
        tensor = (
            torch.from_numpy(
                (img - np.array([0.485, 0.456, 0.406], "f")) / np.array([0.229, 0.224, 0.225], "f")
            )
            .permute(2, 0, 1)[None]
            .contiguous()
        )
        start = time.perf_counter()
        feature = linear(net(tensor), state, "image_proj")
        outputs.append(torch.cat([head(feature, q, state) for q in queries]).numpy())
        times.append((time.perf_counter() - start) * 1000)
        if i % 20 == 0:
            print(i, times[-1], flush=True)
    scores = np.array(outputs)
    np.savez(
        LAB / "ram_scores.npz",
        name=scores[:, 0],
        auto=scores[:, 1],
        ms=times,
        paths=paths,
        hashes=[r["sha256"] for r in rows],
    )
    print("vision plus two heads P50/P95", np.percentile(times, [50, 95]))


if __name__ == "__main__":
    main()
