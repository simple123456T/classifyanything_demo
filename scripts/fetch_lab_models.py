"""Fetch only the selected, revision-pinned public lab checkpoints. No gallery access."""

import argparse
import hashlib
from pathlib import Path

import httpx
from huggingface_hub import snapshot_download

LAB = Path(".cache/lab")
MODELS = {
    "cn": (
        "OFA-Sys/chinese-clip-vit-base-patch16",
        "36e679e65c2a2fead755ae21162091293ad37834",
        "pytorch_model.bin",
    ),
    "ram": (
        "xinyu1205/recognize-anything-plus-model",
        "84d4aee3a0265c4e0df1f714f0572011d1bf2ec3",
        "ram_plus_swin_large_14m.pth",
    ),
    "clip": (
        "openai/clip-vit-base-patch16",
        "57c216476eefef5ab752ec549e440a49ae4ae5f3",
        "pytorch_model.bin",
    ),
    "gen": (
        "Qwen/Qwen2.5-0.5B-Instruct",
        "7ae557604adf67be50417f59c2c2f167def9a775",
        "model.safetensors",
    ),
    "vl": (
        "Qwen/Qwen3-VL-2B-Instruct",
        "89644892e4d85e24eaac8bacfd4f463576704203",
        "model.safetensors",
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", choices=list(MODELS), nargs="+")
    args = parser.parse_args()
    for key in args.models:
        model, revision, weight = MODELS[key]
        dest = Path(".cache/chinese_clip_b16") if key == "cn" else LAB / key
        snapshot_download(
            repo_id=model,
            revision=revision,
            local_dir=dest,
            allow_patterns=[weight, "*.txt", "*.json"],
            ignore_patterns=["*/*"],
        )
    if "ram" in args.models:
        dest = LAB / "upstream/ram/models/swin_transformer.py"
        revision = "7cb804a8609e9f4b1a50b7f31436d2df40bb9481"
        url = f"https://raw.githubusercontent.com/xinyu1205/recognize-anything/{revision}/ram/models/swin_transformer.py"
        content = (
            dest.read_bytes()
            if dest.is_file()
            else httpx.get(url, timeout=45).raise_for_status().content
        )
        if (
            hashlib.sha256(content).hexdigest()
            != "6ad728f9eb9276b292cbdabe6f3f77bfea3c8603b8b672ec02331c9d467c386c"
        ):
            raise ValueError("Unexpected Swin source")
        if not dest.exists():
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes(content)


if __name__ == "__main__":
    main()
