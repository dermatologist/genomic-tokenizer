# Quick Start: GTEmbed + pytorch-widedeep

## Installation

Install the optional widedeep dependencies:

```bash
# Using pip
pip install genomic-tokenizer[widedeep]

# Using uv
uv pip install 'genomic-tokenizer[widedeep]'
```

## Minimal Working Example

```python
from genomic_tokenizer.multimodal import GTEmbedLoader, GenomicPreprocessor
from pytorch_widedeep.models import WideDeep, TabMlp
from pytorch_widedeep.preprocessing import TabPreprocessor
from pytorch_widedeep import Trainer
import pandas as pd
import numpy as np

# 1. Load GTEmbed model (REVIEW CODE FIRST!)
loader = GTEmbedLoader(
    repo_id="beapen/genomic-cds-embedding-dim128-v1",
    revision="main",  # Pin to specific commit for production
    trust_remote_code=True,  # Only after reviewing remote code
    device="cpu"  # or "cuda"
)
tokenizer, encoder = loader.load()

# 2. Prepare genomic sequences
preprocessor = GenomicPreprocessor(tokenizer, max_length=2048, overflow="error")
cds_sequences = ["ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAG"] * 100  # Your CDS data
X_text = preprocessor.transform(cds_sequences)

# 3. Prepare tabular features
df = pd.DataFrame({
    "age": np.random.uniform(20, 80, 100),
    "variant_score": np.random.uniform(0, 1, 100),
})
tab_pp = TabPreprocessor(continuous_cols=["age", "variant_score"])
X_tab = tab_pp.fit_transform(df)

# 4. Build multimodal model
tab_model = TabMlp(
    column_idx=tab_pp.column_idx,
    continuous_cols=tab_pp.continuous_cols,
    mlp_hidden_dims=[64, 32]
)

model = WideDeep(
    deeptabular=tab_model,
    deeptext=loader.as_adapter(freeze=True, output_dim=128),
    head_hidden_dims=[64, 32],
    pred_dim=1
)

# 5. Train
labels = np.random.randint(0, 2, 100)  # Your labels
trainer = Trainer(model, objective="binary")
trainer.fit(X_tab=X_tab, X_text=X_text, target=labels, n_epochs=10, batch_size=32)

# 6. Evaluate
predictions = trainer.predict(X_tab=X_tab, X_text=X_text)
```

## Key Parameters

### GTEmbedLoader

- `repo_id`: Hugging Face repository (default: `beapen/genomic-cds-embedding-dim128-v1`)
- `revision`: Git revision/commit hash (pin for reproducibility)
- `trust_remote_code`: Must be `True` (review code first!)
- `device`: `"cpu"` or `"cuda"`

### GenomicPreprocessor

- `tokenizer`: Loaded GTEmbed tokenizer
- `max_length`: Maximum sequence length (default: 2048)
- `overflow`: `"error"` (raise) or `"truncate"` (silent truncation)
- `padding`: `"max_length"` or `"longest"`

### GTEmbedWideDeepAdapter (via `loader.as_adapter()`)

- `freeze`: `True` (frozen encoder) or `False` (fine-tune)
- `output_dim`: Embedding dimension (default: 128)

## Common Patterns

### Pattern 1: Frozen Encoder (Recommended Starting Point)

```python
genomic_component = loader.as_adapter(freeze=True, output_dim=128)
```

### Pattern 2: Fine-tuning (After Establishing Baseline)

```python
genomic_component = loader.as_adapter(freeze=False, output_dim=128)
```

### Pattern 3: Precomputed Embeddings (Simplest Baseline)

```python
# Precompute once
embeddings = loader.as_adapter(freeze=True)(torch.tensor(X_text)).numpy()

# Add to tabular features
df["gtembed_0"] = embeddings[:, 0]
# ... add all 128 dimensions ...

# Train with TabMlp only
tab_model = TabMlp(...)
model = WideDeep(deeptabular=tab_model, pred_dim=1)
```

## Troubleshooting

### Error: "This GTEmbed model uses custom Hugging Face code"

**Solution**: Set `trust_remote_code=True` after reviewing the code at the Hugging Face repository.

### Error: "Encoded CDS exceeds max_length"

**Solution**: Either:

- Set `overflow="truncate"` (if scientifically justified)
- Filter out very long sequences
- Use a different aggregation strategy

### Error: "Every sequence must contain at least one visible token"

**Solution**: Check that your CDS sequences are not empty and contain valid codons.

### CUDA Out of Memory

**Solution**:

- Reduce `batch_size`
- Use smaller `mlp_hidden_dims` and `head_hidden_dims`
- Switch to CPU: `device="cpu"`

## Running Tests

```bash
# Run all tests
uv run pytest -v

# Run only multimodal tests
uv run pytest tests/multimodal/test_multimodal.py -v
```

## See Also

- [Full Example Notebook](examples/gtembed_widedeep_integration.ipynb)
- [Implementation Summary](IMPLEMENTATION_SUMMARY.md)
- [Implementation Plan](notes/implementation-plan.md)
- [Integration Guide](notes/INTEGRATION.md)

## Important Notes

⚠️ **Research Use Only**: This model has not been clinically validated.

⚠️ **Data Leakage**: Ensure no transcript/gene overlap across train/test splits.

⚠️ **Reproducibility**: Always pin the `revision` parameter to a specific commit hash.

⚠️ **Security**: Review the Hugging Face repository code before setting `trust_remote_code=True`.
