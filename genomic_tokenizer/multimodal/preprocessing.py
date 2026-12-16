"""Consistent CDS tokenization for the GTEmbed + pytorch-widedeep pipeline."""

from collections.abc import Sequence
from typing import Any

import numpy as np


class GenomicPreprocessor:
    """Wrap the actual GT tokenizer; never implement a parallel codon mapping.

    `transform()` returns numpy.int64 data in the adapter's [N,2,L] layout.
    Length is checked *before* padding; overflow raises by default instead
    of silently losing part of the CDS. No fitting or learned vocabulary.
    """

    def __init__(
        self,
        tokenizer: Any = None,
        *,
        max_length: int = 2048,
        overflow: str = "error",
        padding: str = "max_length",
    ) -> None:
        if not isinstance(max_length, int) or max_length <= 0:
            raise ValueError("max_length must be a positive integer")
        if overflow not in {"error", "truncate"}:
            raise ValueError("overflow must be 'error' or 'truncate'")
        if padding not in {"max_length", "longest"}:
            raise ValueError("padding must be 'max_length' or 'longest'")
        if tokenizer is None:
            from genomic_tokenizer import GenomicTokenizer

            tokenizer = GenomicTokenizer(model_max_length=max_length)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.overflow = overflow
        self.padding = padding

    def transform(self, sequences: Sequence[str]) -> np.ndarray:
        if isinstance(sequences, str):
            sequences = [sequences]
        sequences = list(sequences)
        if not sequences:
            raise ValueError("sequences must not be empty")
        for index, sequence in enumerate(sequences):
            if not isinstance(sequence, str) or not sequence.strip():
                raise ValueError(f"Empty or non-string sequence at index {index}")
        # Unlike lossy truncation, this first call measures all true token lengths.
        raw = self.tokenizer(
            sequences, padding=False, truncation=False, add_special_tokens=True
        )
        raw_ids = raw["input_ids"]
        if raw_ids and isinstance(raw_ids[0], int):
            raw_ids = [raw_ids]
        lengths = [len(ids) for ids in raw_ids]
        if len(lengths) != len(sequences):
            raise ValueError("Tokenizer returned a different number of sequences")
        if any(length == 0 for length in lengths):
            raise ValueError("Tokenizer returned an empty encoded sequence")
        over = [i for i, length in enumerate(lengths) if length > self.max_length]
        if over and self.overflow == "error":
            raise ValueError(
                f"Encoded CDS exceeds max_length={self.max_length} at indexes {over[:10]}; "
                "set overflow='truncate' only when scientifically justified"
            )
        target_length = (
            self.max_length
            if self.padding == "max_length"
            else min(self.max_length, max(lengths))
        )
        tokens = self.tokenizer(
            sequences,
            padding="max_length",
            max_length=target_length,
            truncation=self.overflow == "truncate",
            add_special_tokens=True,
            return_attention_mask=True,
        )
        ids = np.asarray(tokens["input_ids"], dtype=np.int64)
        mask = np.asarray(tokens["attention_mask"], dtype=np.int64)
        if ids.ndim != 2 or ids.shape != mask.shape:
            raise ValueError(
                "Tokenizer must return aligned 2-D input_ids and attention_mask"
            )
        # Allow tokenizer to return actual length if padding behavior differs
        # Just ensure batch dimension matches and sequence length <= target_length
        if ids.shape[0] != len(sequences):
            raise ValueError(f"Expected {len(sequences)} sequences, got {ids.shape[0]}")
        if ids.shape[1] > target_length:
            raise ValueError(
                f"Sequence length {ids.shape[1]} exceeds target_length {target_length}"
            )
        if np.any((mask != 0) & (mask != 1)) or np.any(mask.sum(axis=1) == 0):
            raise ValueError("Invalid or empty attention mask")
        return np.stack((ids, mask), axis=1)

    def fit_transform(self, sequences: Sequence[str]) -> np.ndarray:
        return self.transform(sequences)
