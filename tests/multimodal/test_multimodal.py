"""Focused unit tests; no network access needed."""

from unittest.mock import Mock

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from genomic_tokenizer.multimodal import (
    GenomicPreprocessor,
    GTEmbedLoader,
    GTEmbedWideDeepAdapter,
)


class DummyEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(30, 128)

    def forward(self, *, input_ids, attention_mask):
        vals = self.emb(input_ids)
        mask = attention_mask.unsqueeze(-1)
        return (vals * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)


class FakeTokenizer:
    """Exercise the preprocessor logic without a Hub dependency."""

    pad_token_id = 4

    def __call__(
        self, texts, padding=False, truncation=False, max_length=None, **kwargs
    ):
        results = [[2] + [7] * (len(t) // 3) + [1] for t in texts]
        if truncation:
            results = [x[:max_length] for x in results]
        if padding == "max_length":
            masks = [[1] * len(x) + [0] * (max_length - len(x)) for x in results]
            results = [x + [4] * (max_length - len(x)) for x in results]
        else:
            masks = [[1] * len(x) for x in results]
        return {"input_ids": results, "attention_mask": masks}


class UnpaddedTokenizer(FakeTokenizer):
    pad_token_id = 4
    padding_side = "right"

    def __call__(self, texts, truncation=False, max_length=None, **kwargs):
        return super().__call__(
            texts, padding=False, truncation=truncation, max_length=max_length
        )


def test_shapes_and_frozen_eval():
    pp = GenomicPreprocessor(FakeTokenizer(), max_length=16)
    X = pp.transform(["ATGGCC", "ATG"])
    assert X.shape == (2, 2, 16)
    model = GTEmbedWideDeepAdapter(DummyEncoder(), freeze=True)
    model.train()
    assert not model.encoder.training
    output = model(torch.tensor(X))
    assert output.shape == (2, 128)
    assert not output.requires_grad


def test_preprocessor_pads_tokenizers_that_ignore_padding():
    pp = GenomicPreprocessor(UnpaddedTokenizer(), max_length=16)
    X = pp.transform(["ATGGCC", "ATG"])
    assert X.shape == (2, 2, 16)
    assert X[:, 1, :].sum(axis=1).tolist() == [4, 3]


def test_finetuning_gradient():
    pp = GenomicPreprocessor(FakeTokenizer(), max_length=16)
    x = torch.as_tensor(pp.transform(["ATGGCC"])).float()
    model = GTEmbedWideDeepAdapter(DummyEncoder(), freeze=False)
    model(x).sum().backward()
    assert model.encoder.emb.weight.grad is not None


def test_overflow_raises_unless_explicit():
    pp = GenomicPreprocessor(FakeTokenizer(), max_length=5)
    with pytest.raises(ValueError, match="exceeds"):
        pp.transform(["ATG" * 10])
    X = GenomicPreprocessor(
        FakeTokenizer(), max_length=5, overflow="truncate"
    ).transform(["ATG" * 10])
    assert X.shape == (1, 2, 5)


def test_failure_modes():
    with pytest.raises(ValueError):
        GenomicPreprocessor(FakeTokenizer()).transform([])
    with pytest.raises(ValueError):
        GTEmbedWideDeepAdapter(DummyEncoder())(torch.ones((2, 8)))
    with pytest.raises(ValueError, match="Review"):
        GTEmbedLoader(trust_remote_code=False).load()
