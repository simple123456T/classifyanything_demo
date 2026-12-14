"""Plugin model registry defining supported dual-tower open-vocabulary model profiles."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ModelProfile:
    profile_id: str
    hf_repo_id: str
    architecture: str  # "siglip2" | "siglip" | "clip"
    scoring_mode: str  # "sigmoid" | "softmax"
    image_size: int
    embedding_dim: int
    max_text_length: int
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]
    description: str


MODEL_REGISTRY: dict[str, ModelProfile] = {
    "siglip2_b32_256": ModelProfile(
        profile_id="siglip2_b32_256",
        hf_repo_id="google/siglip2-base-patch32-256",
        architecture="siglip2",
        scoring_mode="sigmoid",
        image_size=256,
        embedding_dim=768,
        max_text_length=64,
        image_mean=(0.5, 0.5, 0.5),
        image_std=(0.5, 0.5, 0.5),
        description="Primary multilingual Chinese+English open-world model (64 patches, pure CPU <20ms INT8, native Sigmoid rejection)",
    ),
    "siglip2_b16_224": ModelProfile(
        profile_id="siglip2_b16_224",
        hf_repo_id="google/siglip2-base-patch16-224",
        architecture="siglip2",
        scoring_mode="sigmoid",
        image_size=224,
        embedding_dim=768,
        max_text_length=64,
        image_mean=(0.5, 0.5, 0.5),
        image_std=(0.5, 0.5, 0.5),
        description="Higher fine-grained detail multilingual model (196 patches, recommended for <=4060 Ti GPU FP16)",
    ),
    "cn_clip_vit_b16": ModelProfile(
        profile_id="cn_clip_vit_b16",
        hf_repo_id="OFA-Sys/chinese-clip-vit-base-patch16",
        architecture="clip",
        scoring_mode="softmax",
        image_size=224,
        embedding_dim=512,
        max_text_length=52,
        image_mean=(0.48145466, 0.4578275, 0.40821073),
        image_std=(0.26862954, 0.26130258, 0.27577711),
        description="Chinese-specialized CLIP alternative",
    ),
}


def get_model_profile(profile_id: str) -> ModelProfile:
    if profile_id not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY.keys()))
        raise ValueError(f"Unknown model profile '{profile_id}'. Available: {available}")
    return MODEL_REGISTRY[profile_id]
