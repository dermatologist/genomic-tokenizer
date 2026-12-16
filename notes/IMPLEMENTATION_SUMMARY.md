# GTEmbed + pytorch-widedeep Integration - Implementation Summary

## Overview

Successfully implemented GTEmbed integration with pytorch-widedeep for multimodal genomic and clinical prediction tasks. The implementation follows the custom component pattern documented in pytorch-widedeep's examples.

## Changes Made

### 1. Updated `pyproject.toml`

Added optional `[widedeep]` dependency group:

```toml
[project.optional-dependencies]
widedeep = [
    "torch>=2.0.0",
    "huggingface-hub>=0.16.0",
    "pytorch-widedeep>=1.2.0",
]
```

**Installation**: Users can install with `pip install genomic-tokenizer[widedeep]`

### 2. Enhanced `genomic_tokenizer/multimodal/adapter.py`

Changed `output_dim` from attribute to **property** to match pytorch-widedeep's expected interface:

```python
@property
def output_dim(self) -> int:
    """Output dimension required by pytorch-widedeep for component composition."""
    return self._output_dim
```

This ensures compatibility with the framework's component validation logic.

### 3. Created Example Notebook

Added `examples/gtembed_widedeep_integration.ipynb` demonstrating:

- Installing optional dependencies
- Loading GTEmbed model with explicit trust
- Preprocessing CDS sequences
- Building multimodal WideDeep models
- Training and evaluation
- Running integration tests

## Architecture

```
CDS sequence → Genomic Tokenizer → GTEmbed → 128-dim representation
                                                        \
                                                         → Deep Head → Prediction
Clinical features → TabPreprocessor → TabMlp → 64-dim representation /
```

## Key Components

### 1. GTEmbedLoader

- Handles explicit-trust loading of custom HF encoder and tokenizer
- Supports device placement and revision pinning
- Provides `as_adapter()` factory method

### 2. GenomicPreprocessor

- Converts CDS strings to `[N, 2, L]` numpy arrays
- Channel 0: input_ids, Channel 1: attention_mask
- Configurable max_length with overflow handling ("error" or "truncate")
- Faithful to the original Genomic Tokenizer

### 3. GTEmbedWideDeepAdapter

- `nn.Module` with `output_dim` property
- Supports frozen and trainable encoder modes
- Validates input shape and attention mask
- Ensures finite embeddings

## Usage Example

```python
from genomic_tokenizer.multimodal import (
    GTEmbedLoader, GTEmbedWideDeepAdapter, GenomicPreprocessor,
)
from pytorch_widedeep.models import WideDeep, TabMlp
from pytorch_widedeep.preprocessing import TabPreprocessor
from pytorch_widedeep import Trainer

# Load model
loader = GTEmbedLoader(trust_remote_code=True, revision="main")
tokenizer, encoder = loader.load()

# Preprocess genomic data
preprocessor = GenomicPreprocessor(tokenizer, max_length=2048, overflow="error")
X_text = preprocessor.transform(cds_sequences)

# Prepare tabular data
tab_pp = TabPreprocessor(continuous_cols=["age", "variant_score"])
X_tab = tab_pp.fit_transform(train_frame)
tab_model = TabMlp(
    column_idx=tab_pp.column_idx,
    continuous_cols=tab_pp.continuous_cols,
    mlp_hidden_dims=[64, 32]
)

# Build multimodal model
model = WideDeep(
    deeptabular=tab_model,
    deeptext=loader.as_adapter(freeze=True, output_dim=128),
    head_hidden_dims=[64, 32],
    pred_dim=1
)

# Train
trainer = Trainer(model, objective="binary")
trainer.fit(X_tab=X_tab, X_text=X_text, target=labels, n_epochs=10, batch_size=32)
```

## Test Results

All 18 tests pass:

- ✅ 4 multimodal integration tests
- ✅ 14 core tokenizer tests

```bash
$ uv run pytest -v
============================== 18 passed in 5.13s ==============================
```

## Integration Strategy Recommendations

Based on the implementation plan, three strategies are supported:

| Strategy                    | GTEmbed Weights | Fusion Approach  | Primary Advantage             |
| --------------------------- | --------------- | ---------------- | ----------------------------- |
| A. Precomputed embeddings   | Frozen          | Tabular model    | Simple, reproducible baseline |
| B. Custom GTEmbed component | Frozen          | Shared deep head | Clean multimodal architecture |
| C. End-to-end GTEmbed       | Trainable       | Shared deep head | Task-specific adaptation      |

**Recommendation**: Start with Strategy B (frozen encoder with deep head), use Strategy A as baseline, then evaluate Strategy C if justified.

## Verification Against pytorch-widedeep Examples

The implementation was verified against:

- `07_custom_components.ipynb`: Custom component integration pattern
- `16_Using_a_custom_hugging_face_model.ipynb`: Custom HF model adaptation
- `wide_deep.py`: Component assembly and dispatch logic

Key requirements met:

- ✅ `output_dim` property (not just attribute)
- ✅ Returns representation, not final prediction
- ✅ Compatible with `Trainer.fit()` interface
- ✅ Supports frozen and trainable modes
- ✅ Works with `head_hidden_dims` for fusion

## Important Considerations

### Security

- Remote code must be explicitly trusted (`trust_remote_code=True`)
- Always pin to specific revision/commit for reproducibility
- Review Hugging Face repository code before use

### Biological Validity

- This model is for **research purposes only**
- Not clinically validated
- CDS-level embeddings ≠ patient-level representations
- Prevent data leakage from related transcripts/genes across splits

### Performance

- Default `overflow="error"` prevents silent truncation
- Maximum sequence length: 2,048 tokens
- Use GPU for faster training if available

## Next Steps

For production deployment:

1. Pin model revision to specific commit hash
2. Implement proper train/validation/test splits
3. Choose task-appropriate metrics (AUROC, AUPRC, Recall@K)
4. Evaluate frozen vs. fine-tuned performance
5. Document biological limitations and data provenance

## References

- [GTEmbed Model Card](https://huggingface.co/beapen/genomic-cds-embedding-dim128-v1)
- [pytorch-widedeep Repository](https://github.com/jrzaurin/pytorch-widedeep)
- [Custom Components Example](https://github.com/jrzaurin/pytorch-widedeep/blob/main/examples/notebooks/07_custom_components.ipynb)
- [Implementation Plan](notes/implementation-plan.md)
- [Integration Guide](notes/INTEGRATION.md)
