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
        id_rows = tokens["input_ids"]
        mask_rows = tokens["attention_mask"]
        if id_rows and isinstance(id_rows[0], (int, np.integer)):
            id_rows = [id_rows]
        if mask_rows and isinstance(mask_rows[0], (int, np.integer)):
            mask_rows = [mask_rows]
        if len(id_rows) != len(sequences) or len(mask_rows) != len(sequences):
            raise ValueError(f"Expected {len(sequences)} sequences from tokenizer")

        pad_id = self.tokenizer.pad_token_id
        padding_side = getattr(self.tokenizer, "padding_side", "right")
        normalized_ids = []
        normalized_masks = []
        for row_ids, row_mask in zip(id_rows, mask_rows):
            row_ids = list(row_ids)
            row_mask = list(row_mask)
            if len(row_ids) != len(row_mask):
                raise ValueError(
                    "Tokenizer returned unaligned input_ids and attention_mask"
                )
            if len(row_ids) > target_length:
                if self.overflow != "truncate":
                    raise ValueError(
                        f"Tokenizer returned a sequence longer than target_length {target_length}"
                    )
                if getattr(self.tokenizer, "truncation_side", "right") == "left":
                    row_ids, row_mask = (
                        row_ids[-target_length:],
                        row_mask[-target_length:],
                    )
                else:
                    row_ids, row_mask = (
                        row_ids[:target_length],
                        row_mask[:target_length],
                    )
            pad_count = target_length - len(row_ids)
            if pad_count:
                if pad_id is None:
                    raise ValueError(
                        "Tokenizer must define pad_token_id to pad sequences"
                    )
                pad_ids = [pad_id] * pad_count
                pad_mask = [0] * pad_count
                if padding_side == "left":
                    row_ids = pad_ids + row_ids
                    row_mask = pad_mask + row_mask
                else:
                    row_ids = row_ids + pad_ids
                    row_mask = row_mask + pad_mask
            normalized_ids.append(row_ids)
            normalized_masks.append(row_mask)

        ids = np.asarray(normalized_ids, dtype=np.int64).copy()
        mask = np.asarray(normalized_masks, dtype=np.int64).copy()
        if ids.ndim != 2 or ids.shape != mask.shape or ids.shape[1] != target_length:
            raise ValueError(
                "Tokenizer must return aligned input_ids and attention_mask"
            )
        if np.any((mask != 0) & (mask != 1)) or np.any(mask.sum(axis=1) == 0):
            raise ValueError("Invalid or empty attention mask")
        return np.stack((ids, mask), axis=1)

    def fit_transform(self, sequences: Sequence[str]) -> np.ndarray:
        return self.transform(sequences)
