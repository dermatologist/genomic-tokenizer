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
