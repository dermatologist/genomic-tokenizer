"""Load the published GTEmbed custom Hugging Face model and tokenizer.

The loader intentionally uses the model repository's AutoModel interface,
not a speculative local checkpoint structure. Remote code must be explicitly
trusted by the caller. Pin a revision for repeatable experiments.
"""

from dataclasses import dataclass
from typing import Any, Optional

import torch

DEFAULT_REPO = "beapen/genomic-cds-embedding-dim128-v1"


@dataclass
class GTEmbedLoader:
    """Factory for (tokenizer, PyTorch encoder) backed by a GTEmbed Hub model.

    The checkpoint's HF implementation controls its encoding and normalization.
    On load, `model` and `tokenizer` are set and also returned by `load()`.

    Args:
        repo_id: Hugging Face repository ID (default: "beapen/genomic-cds-embedding-dim128-v1")
        revision: Model revision/commit hash for reproducible experiments (default: None)
        trust_remote_code: Whether to trust remote code from the HF repo (default: True)
        device: Device to load the model on (default: "cpu")
    """

    repo_id: str = DEFAULT_REPO
    revision: Optional[str] = None
    trust_remote_code: bool = True
    device: str = "cpu"

    def __post_init__(self) -> None:
        self.model: Optional[torch.nn.Module] = None
        self.tokenizer: Optional[Any] = None

    def load(self) -> tuple[Any, torch.nn.Module]:
        """Download or load from HF cache; use only with vetted remote code."""
        if not self.trust_remote_code:
            raise ValueError(
                "This GTEmbed model uses custom Hugging Face code. "
                "Review the repository and explicitly set trust_remote_code=True."
            )
        from transformers import AutoModel, AutoTokenizer

        options = {"trust_remote_code": self.trust_remote_code}
        if self.revision is not None:
            options["revision"] = self.revision
        tokenizer = AutoTokenizer.from_pretrained(self.repo_id, **options)
        model = AutoModel.from_pretrained(self.repo_id, **options)
        if not isinstance(model, torch.nn.Module):
            raise TypeError("AutoModel did not return a torch.nn.Module")
        model.to(torch.device(self.device))
        model.eval()
        self.tokenizer, self.model = tokenizer, model
        return tokenizer, model

    def as_adapter(self, *, freeze: bool = True, output_dim: int = 128):
        """Build the wide-deep compatible module after a successful load."""
        from .adapter import GTEmbedWideDeepAdapter

        if self.model is None:
            raise RuntimeError("Call load() before as_adapter()")
        return GTEmbedWideDeepAdapter(self.model, output_dim=output_dim, freeze=freeze)
