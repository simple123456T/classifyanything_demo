"""Offline export tool: splits HuggingFace SigLIP 2 / CLIP into independent Vision & Text ONNX graphs.

Also exports FP16 Vision ONNX for consumer GPU (<= RTX 4060 Ti), verifies bit-exact Rust tokenizer
parity, verifies PyTorch vs ONNX cosine similarity >= 0.999, and writes SHA-256 manifest.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

# Ensure isolated cache paths inside project directory by default
PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".cache" / "huggingface"))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoProcessor, AutoTokenizer

from classifyanything.infrastructure.inference.model_registry import get_model_profile
from classifyanything.infrastructure.inference.onnx_optimizer import (
    STATIC_BS1_FP16_FILENAME,
    build_static_bs1_fp16_onnx,
)
from classifyanything.infrastructure.inference.tokenizer_adapter import FastTokenizerAdapter


def _extract_tensor(out: object) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state[:, 0]
    raise TypeError(f"Unsupported feature output type: {type(out)}")


class VisionEncoderWrapper(nn.Module):
    def __init__(self, base_model: nn.Module) -> None:
        super().__init__()
        self.base_model = base_model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        feats = _extract_tensor(self.base_model.get_image_features(pixel_values=pixel_values))
        return F.normalize(feats.float(), p=2, dim=-1)


class TextEncoderWrapper(nn.Module):
    def __init__(self, base_model: nn.Module, use_attention_mask: bool = False) -> None:
        super().__init__()
        self.base_model = base_model
        self.use_attention_mask = use_attention_mask

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.use_attention_mask and attention_mask is not None:
            feats = _extract_tensor(
                self.base_model.get_text_features(
                    input_ids=input_ids, attention_mask=attention_mask
                )
            )
        else:
            feats = _extract_tensor(self.base_model.get_text_features(input_ids=input_ids))
        return F.normalize(feats.float(), p=2, dim=-1)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _convert_vision_to_fp16(fp32_path: Path, fp16_path: Path) -> None:
    """Convert vision ONNX weights/ops to FP16 keeping I/O float32 and sensitive norms float32."""
    from onnxruntime.transformers.float16 import convert_float_to_float16

    model_proto = onnx.load(str(fp32_path))
    fp16_model = convert_float_to_float16(
        model_proto,
        keep_io_types=True,
        op_block_list=[
            "LayerNormalization",
            "SimplifiedLayerNormalization",
            "Softmax",
            "ReduceMean",
            "Pow",
            "Sqrt",
            "Div",
        ],
    )
    onnx.save(fp16_model, str(fp16_path))


def export_model(profile_id: str, output_dir: Path, opset: int = 17) -> None:
    profile = get_model_profile(profile_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    tok_dir = output_dir / "tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/6] Loading HuggingFace checkpoint: {profile.hf_repo_id} ...")
    t0 = time.perf_counter()
    model = AutoModel.from_pretrained(profile.hf_repo_id, dtype=torch.float32)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(profile.hf_repo_id)
    processor = AutoProcessor.from_pretrained(profile.hf_repo_id)
    tokenizer.save_pretrained(str(tok_dir))
    print(f"      Loaded in {time.perf_counter() - t0:.1f}s")

    # Inspect exact tokenizer & model parameters
    sample_texts = ["一张关于猫狗猪的图片", "微信收付款码", "a photo of a poker game", "wepoker"]
    hf_enc = tokenizer(
        sample_texts,
        padding="max_length",
        max_length=profile.max_text_length,
        truncation=True,
        return_tensors="np",
    )
    pad_token_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    eos_token_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else None
    use_attention_mask = "attention_mask" in hf_enc and profile.architecture == "clip"

    # Detect whether HF tokenizer lowercases & appends EOS automatically
    hf_ids = hf_enc["input_ids"]
    sample_lower = tokenizer(["A PHOTO"], padding="max_length", max_length=profile.max_text_length, truncation=True)["input_ids"][0]
    sample_plain = tokenizer(["a photo"], padding="max_length", max_length=profile.max_text_length, truncation=True)["input_ids"][0]
    tokenizer_lowercase = bool(sample_lower == sample_plain)
    tokenizer_append_eos = bool(
        eos_token_id is not None
        and any(eos_token_id in row.tolist() for row in hf_ids)
    )

    # Extract calibrated logit_scale & logit_bias directly from checkpoint
    logit_scale = float(model.logit_scale.detach().cpu().item()) if hasattr(model, "logit_scale") else 4.60517
    logit_bias = float(model.logit_bias.detach().cpu().item()) if hasattr(model, "logit_bias") else 0.0

    # Extract image preprocessing stats from processor when present
    img_proc = getattr(processor, "image_processor", None)
    image_mean = list(getattr(img_proc, "image_mean", profile.image_mean))
    image_std = list(getattr(img_proc, "image_std", profile.image_std))

    meta = {
        "profile_id": profile.profile_id,
        "model_id": profile.hf_repo_id.split("/")[-1],
        "hf_repo_id": profile.hf_repo_id,
        "architecture": profile.architecture,
        "scoring_mode": profile.scoring_mode,
        "image_size": profile.image_size,
        "embedding_dim": profile.embedding_dim,
        "max_text_length": profile.max_text_length,
        "pad_token_id": pad_token_id,
        "eos_token_id": eos_token_id,
        "tokenizer_lowercase": tokenizer_lowercase,
        "tokenizer_append_eos": tokenizer_append_eos,
        "use_attention_mask": use_attention_mask,
        "logit_scale": logit_scale,
        "logit_bias": logit_bias,
        "image_mean": [float(x) for x in image_mean],
        "image_std": [float(x) for x in image_std],
    }
    meta_path = output_dir / "model_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # Verify FastTokenizerAdapter bit-exact parity with HuggingFace AutoTokenizer
    print("[2/6] Verifying Rust FastTokenizerAdapter parity with AutoTokenizer ...")
    fast_tok = FastTokenizerAdapter.from_model_dir(output_dir, meta)
    fast_ids, _ = fast_tok.encode_batch(sample_texts)
    if not np.array_equal(fast_ids, hf_ids):
        # Diagnose mismatch and adjust append_eos if tokenizer.json post-processor already adds it
        print("      Note: Checking raw token IDs alignment...")
        for i, txt in enumerate(sample_texts):
            if not np.array_equal(fast_ids[i], hf_ids[i]):
                print(f"      Text='{txt}' HF[:10]={hf_ids[i][:10].tolist()} Fast[:10]={fast_ids[i][:10].tolist()}")
        raise RuntimeError("FastTokenizerAdapter output does not match HuggingFace AutoTokenizer!")
    print("      PASS: 100% bit-exact tokenizer parity on Chinese + English samples.")

    # Export Vision Encoder ONNX
    print("[3/6] Exporting Vision Encoder ONNX (FP32) ...")
    vision_wrapper = VisionEncoderWrapper(model).eval()
    dummy_pixel = torch.randn(1, 3, profile.image_size, profile.image_size, dtype=torch.float32)
    vision_onnx_path = output_dir / "vision_encoder.onnx"
    with torch.no_grad():
        torch_v_out = vision_wrapper(dummy_pixel).numpy()
        torch.onnx.export(
            vision_wrapper,
            (dummy_pixel,),
            str(vision_onnx_path),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=["pixel_values"],
            output_names=["image_embeds"],
            dynamic_axes={"pixel_values": {0: "batch"}, "image_embeds": {0: "batch"}},
            dynamo=False,
        )

    # Verify Vision ONNX parity
    v_sess = ort.InferenceSession(str(vision_onnx_path), providers=["CPUExecutionProvider"])
    ort_v_out = v_sess.run(None, {"pixel_values": dummy_pixel.numpy()})[0]
    v_cos = float(np.sum(torch_v_out * ort_v_out))
    print(f"      Vision ONNX exported ({vision_onnx_path.stat().st_size / 1e6:.1f} MB), cosine={v_cos:.6f}")
    assert v_cos >= 0.999, f"Vision ONNX parity failed: cosine={v_cos}"

    # Convert Vision Encoder to FP16 ONNX for RTX 4060 Ti Tensor Cores
    print("[4/6] Generating Vision Encoder FP16 ONNX (dynamic + static bs=1 CUDA Graph) ...")
    vision_fp16_path = output_dir / "vision_encoder_fp16.onnx"
    _convert_vision_to_fp16(vision_onnx_path, vision_fp16_path)
    print(f"      Vision FP16 ONNX saved ({vision_fp16_path.stat().st_size / 1e6:.1f} MB)")
    vision_static_fp16_path = output_dir / STATIC_BS1_FP16_FILENAME
    build_static_bs1_fp16_onnx(vision_onnx_path, vision_static_fp16_path)
    print(
        f"      Vision Static bs=1 FP16 ONNX saved ({vision_static_fp16_path.stat().st_size / 1e6:.1f} MB)"
    )

    # Export Text Encoder ONNX
    print("[5/6] Exporting Text Encoder ONNX (FP32) ...")
    text_wrapper = TextEncoderWrapper(model, use_attention_mask=use_attention_mask).eval()
    dummy_ids = torch.tensor(hf_ids, dtype=torch.long)
    text_onnx_path = output_dir / "text_encoder.onnx"
    with torch.no_grad():
        if use_attention_mask:
            dummy_mask = torch.tensor(hf_enc["attention_mask"], dtype=torch.long)
            torch_t_out = text_wrapper(dummy_ids, dummy_mask).numpy()
            torch.onnx.export(
                text_wrapper,
                (dummy_ids, dummy_mask),
                str(text_onnx_path),
                export_params=True,
                opset_version=opset,
                do_constant_folding=True,
                input_names=["input_ids", "attention_mask"],
                output_names=["text_embeds"],
                dynamic_axes={
                    "input_ids": {0: "batch"},
                    "attention_mask": {0: "batch"},
                    "text_embeds": {0: "batch"},
                },
                dynamo=False,
            )
        else:
            torch_t_out = text_wrapper(dummy_ids).numpy()
            torch.onnx.export(
                text_wrapper,
                (dummy_ids,),
                str(text_onnx_path),
                export_params=True,
                opset_version=opset,
                do_constant_folding=True,
                input_names=["input_ids"],
                output_names=["text_embeds"],
                dynamic_axes={"input_ids": {0: "batch"}, "text_embeds": {0: "batch"}},
                dynamo=False,
            )

    t_sess = ort.InferenceSession(str(text_onnx_path), providers=["CPUExecutionProvider"])
    feed = {"input_ids": hf_ids}
    if use_attention_mask:
        feed["attention_mask"] = hf_enc["attention_mask"]
    ort_t_out = t_sess.run(None, feed)[0]
    t_cos = float(np.mean(np.sum(torch_t_out * ort_t_out, axis=-1)))
    print(f"      Text ONNX exported ({text_onnx_path.stat().st_size / 1e6:.1f} MB), cosine={t_cos:.6f}")
    assert t_cos >= 0.999, f"Text ONNX parity failed: cosine={t_cos}"

    # Write SHA-256 integrity manifest
    print("[6/6] Writing manifest.json with SHA-256 checksums ...")
    artifacts = [
        vision_onnx_path,
        vision_fp16_path,
        vision_static_fp16_path,
        text_onnx_path,
        meta_path,
    ]
    manifest = {
        "profile_id": profile.profile_id,
        "model_id": meta["model_id"],
        "files": {
            p.name: {
                "size_bytes": p.stat().st_size,
                "sha256": _sha256_file(p),
            }
            for p in artifacts
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"SUCCESS: Exported dual-tower ONNX artifacts to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export dual-tower open-vocabulary ONNX models")
    parser.add_argument("--model-profile", default="siglip2_b32_256")
    parser.add_argument("--output-dir", default="models/siglip2_b32_256")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()
    export_model(args.model_profile, Path(args.output_dir), opset=args.opset)


if __name__ == "__main__":
    main()
