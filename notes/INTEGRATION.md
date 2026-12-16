# GTEmbed integration patch for genomic-tokenizer

This bundle adds **three public components** under `genomic_tokenizer.multimodal`:

- `GTEmbedLoader`: explicit-trust loading of the published custom HF encoder and tokenizer.
- `GTEmbedWideDeepAdapter`: `nn.Module` with `output_dim` for the WD `deeptext` branch.
- `GenomicPreprocessor`: faithful tokenizer-based conversion of CDS strings to `[N,2,L]` arrays.

Copy the `genomic_tokenizer/multimodal` directory into your `genomic-tokenizer`
repository and add `tests/test_multimodal.py` to its `tests` directory. Existing
`genomic_tokenizer/__init__.py` does not need changing. Optional dependencies:
`torch`, `transformers`, `huggingface_hub`, and `pytorch-widedeep` (for full use).

## Minimal application

```python
from genomic_tokenizer.multimodal import (
    GTEmbedLoader, GTEmbedWideDeepAdapter, GenomicPreprocessor,
)
from pytorch_widedeep.models import WideDeep, TabMlp
from pytorch_widedeep.preprocessing import TabPreprocessor
from pytorch_widedeep import Trainer

loader = GTEmbedLoader(trust_remote_code=True, revision="YOUR_REVIEWED_COMMIT")
tokenizer, encoder = loader.load()
preprocessor = GenomicPreprocessor(tokenizer, max_length=2048, overflow="error")
X_text = preprocessor.transform(cds_sequences)  # numpy [N,2,2048]; use your CDSs

tab_pp = TabPreprocessor(continuous_cols=["age", "variant_score"])
X_tab = tab_pp.fit_transform(train_frame)
tab_model = TabMlp(column_idx=tab_pp.column_idx,
                   continuous_cols=tab_pp.continuous_cols,
                   mlp_hidden_dims=[64, 32])
model = WideDeep(deeptabular=tab_model,
                 deeptext=loader.as_adapter(freeze=True, output_dim=128),
                 head_hidden_dims=[64, 32], pred_dim=1)
trainer = Trainer(model, objective="binary")
trainer.fit(X_tab=X_tab, X_text=X_text, target=labels,
            n_epochs=1, batch_size=8)
```

`cds_sequences`, `train_frame` and `labels` are application-provided, in *the
same row order*. Fix train/test splits before fitting tabular preprocessing.
The remote model includes custom code; carefully review and pin it. This
model is for research, not clinical use. Any CDS longer than 2048 encoded
tokens raises by default. The source tokenizer defaults to **left padding**;
do not override its padding side unless that matches the pretrained model.

## Test

```bash
python -m pytest tests/test_multimodal.py -q
```

These tests use fake tokenization and fake model outputs; they do not validate
actual Hugging Face checkpoint loading. A further integration smoke test should
load the pinned model and check the output shape, norm and `Trainer.fit()`.

Sources:
- https://github.com/dermatologist/genomic-tokenizer/blob/develop/genomic_tokenizer/core.py
- https://huggingface.co/beapen/genomic-cds-embedding-dim128-v1
- https://github.com/jrzaurin/pytorch-widedeep
