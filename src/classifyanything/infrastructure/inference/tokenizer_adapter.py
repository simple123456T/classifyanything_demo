"""Zero-torch Rust tokenizer adapter backed by HuggingFace tokenizers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer


class FastTokenizerAdapter:
    """High-speed Rust tokenizer matching exported model_meta.json padding & EOS rules."""

    def __init__(
        self,
        tokenizer_json_path: str | Path,
        *,
        max_length: int = 64,
        pad_token_id: int = 0,
        eos_token_id: int | None = 1,
        lowercase: bool = True,
        append_eos: bool = True,
    ) -> None:
        self.tokenizer = Tokenizer.from_file(str(tokenizer_json_path))
        self.max_length = max_length
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id
        self.lowercase = lowercase
        self.append_eos = append_eos

        # Disable internal auto-padding/truncation so we guarantee deterministic exact layout
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()

    @classmethod
    def from_model_dir(cls, model_dir: Path, meta: dict[str, Any]) -> FastTokenizerAdapter:
        tok_path = model_dir / "tokenizer" / "tokenizer.json"
        if not tok_path.exists():
            tok_path = model_dir / "tokenizer.json"
        if not tok_path.exists():
            raise FileNotFoundError(f"Tokenizer file not found under {model_dir}")
        return cls(
            tok_path,
            max_length=int(meta.get("max_text_length", 64)),
            pad_token_id=int(meta.get("pad_token_id", 0)),
            eos_token_id=meta.get("eos_token_id", 1),
            lowercase=bool(meta.get("tokenizer_lowercase", True)),
            append_eos=bool(meta.get("tokenizer_append_eos", True)),
        )

    def encode_batch(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Encode texts -> (input_ids [N, L] int64, attention_mask [N, L] int64)."""
        processed = [t.lower().strip() if self.lowercase else t.strip() for t in texts]
        encodings = self.tokenizer.encode_batch(processed, add_special_tokens=True)

        n = len(encodings)
        max_len = self.max_length
        input_ids = np.full((n, max_len), self.pad_token_id, dtype=np.int64)
        attention_mask = np.zeros((n, max_len), dtype=np.int64)

        for row, enc in enumerate(encodings):
            ids = list(enc.ids)
            if self.append_eos and self.eos_token_id is not None:
                if not ids or ids[-1] != self.eos_token_id:
                    if len(ids) >= max_len:
                        ids = ids[: max_len - 1] + [self.eos_token_id]
                    else:
                        ids.append(self.eos_token_id)
                else:
                    ids = ids[:max_len]
            else:
                ids = ids[:max_len]

            length = len(ids)
            if length > 0:
                input_ids[row, :length] = ids
                attention_mask[row, :length] = 1

        return input_ids, attention_mask
