.PHONY: env export quantize run-cpu run-gpu test benchmark accuracy

UV_CACHE_DIR := .cache/uv
HF_HOME := .cache/huggingface

env:
	UV_CACHE_DIR=$(UV_CACHE_DIR) uv sync --python 3.12 --extra gpu --extra export --extra dev

export:
	UV_CACHE_DIR=$(UV_CACHE_DIR) HF_HOME=$(HF_HOME) uv run python scripts/export_model.py --model-profile siglip2_b32_256 --output-dir models/siglip2_b32_256

quantize:
	UV_CACHE_DIR=$(UV_CACHE_DIR) HF_HOME=$(HF_HOME) uv run python scripts/quantize_openvino.py --model-dir models/siglip2_b32_256 --dataset-dir data/dataset --calibration-samples 200

run-cpu:
	CLASSIFY_CONFIG_FILE=configs/cpu_prod.yaml uv run uvicorn classifyanything.main:app --host 0.0.0.0 --port 8000

run-gpu:
	CLASSIFY_CONFIG_FILE=configs/gpu_4060ti.yaml uv run uvicorn classifyanything.main:app --host 0.0.0.0 --port 8000

test:
	uv run pytest tests/ -v --cov=classifyanything --cov-report=term-missing

benchmark:
	uv run python scripts/benchmark_sla.py --config configs/cpu_prod.yaml --dataset-dir data/dataset

accuracy:
	uv run python scripts/verify_accuracy.py --config configs/cpu_prod.yaml --dataset-dir data/dataset
