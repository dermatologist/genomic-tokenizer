"""A neural representation branch compatible with pytorch-widedeep's deeptext.

X_text is one integer array with shape (batch, 2, sequence_length):
channel 0 = input_ids, channel 1 = attention_mask. Both are required.
"""

from collections.abc import Mapping

import torch
from torch import nn


class GTEmbedWideDeepAdapter(nn.Module):
    """Expose GTEmbed's sequence-level embedding as a custom WD component.

    `output_dim` is the interface pytorch-widedeep uses to compose branches.
    Frozen encoders stay in eval mode through `Trainer.fit()` calls.
    """

    def __init__(
        self, encoder: nn.Module, *, output_dim: int = 128, freeze: bool = True
    ):
        super().__init__()
        if not isinstance(encoder, nn.Module):
            raise TypeError("encoder must be a torch.nn.Module")
        if not isinstance(output_dim, int) or output_dim < 1:
            raise ValueError("output_dim must be a positive integer")
        self.encoder = encoder
        self._output_dim = output_dim
        self.frozen = bool(freeze)
        if self.frozen:
            self.encoder.requires_grad_(False)
            self.encoder.eval()

    @property
    def output_dim(self) -> int:
        """Output dimension required by pytorch-widedeep for component composition."""
        return self._output_dim

    def train(self, mode: bool = True):
        super().train(mode)
        if self.frozen:
            self.encoder.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor) or x.ndim != 3 or x.shape[1] != 2:
            raise ValueError("X_text must have shape [batch, 2, sequence_length]")
        if x.shape[0] == 0 or x.shape[2] == 0:
            raise ValueError("Empty batch or sequence")
        # Cast here because some WD batch paths convert arrays to float tensors.
        ids, mask = x[:, 0, :].long(), x[:, 1, :].long()
        if not torch.all((mask == 0) | (mask == 1)).item():
            raise ValueError("attention_mask must contain only 0 or 1")
        if not torch.all(mask.sum(dim=1) > 0).item():
            raise ValueError("Every sequence must contain at least one visible token")
        # torch.no_grad prevents a graph from being retained for a frozen branch.
        with torch.set_grad_enabled(not self.frozen and torch.is_grad_enabled()):
            result = self.encoder(input_ids=ids, attention_mask=mask)
        # Published model's forward returns [batch,128]; support a few common
        # standard-wrapper output variants without pooling token-level tensors.
        if isinstance(result, Mapping):
            result = result.get("embeddings", result.get("sentence_embedding"))
        elif hasattr(result, "embeddings"):
            result = result.embeddings
        if not isinstance(result, torch.Tensor):
            raise TypeError("Encoder must return a tensor or mapping with 'embeddings'")
        if result.ndim != 2 or result.shape != (x.shape[0], self.output_dim):
            raise ValueError(
                f"Expected encoder output [{x.shape[0]}, {self.output_dim}]; "
                f"received {tuple(result.shape)}"
            )
        if not torch.isfinite(result).all().item():
            raise ValueError("Encoder embeddings contain non-finite values")
        return result
