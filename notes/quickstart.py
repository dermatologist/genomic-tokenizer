import warnings

import numpy as np
import pandas as pd
from pytorch_widedeep import Trainer
from pytorch_widedeep.models import TabMlp, WideDeep
from pytorch_widedeep.preprocessing import TabPreprocessor

from genomic_tokenizer.multimodal import GenomicPreprocessor, GTEmbedLoader

# Suppress external library warnings
warnings.filterwarnings("ignore", message="Continuous columns will not be normalised")
warnings.filterwarnings(
    "ignore",
    message="This DataLoader will create.*worker processes",
    category=UserWarning,
)
warnings.filterwarnings(
    "ignore",
    message="The given NumPy array is not writable",
    category=UserWarning,
)
warnings.filterwarnings(
    "ignore",
    message="This process.*is multi-threaded, use of fork()",
    category=DeprecationWarning,
)

# 1. Load GTEmbed model (REVIEW CODE FIRST!)
loader = GTEmbedLoader(
    repo_id="beapen/genomic-cds-embedding-dim128-v1",
    revision="main",  # Pin to specific commit for production
    trust_remote_code=True,  # Only after reviewing remote code
    device="cpu",  # or "cuda"
)
tokenizer, encoder = loader.load()

# 2. Prepare genomic sequences
preprocessor = GenomicPreprocessor(tokenizer, max_length=2048, overflow="error")
# Example: Prepare synthetic CDS sequences for demonstration
# In practice, replace with your actual CDS sequences
# Note that the number of sequences must match the number of tabular samples. Here we create 3 sequences for demonstration purposes.
sample_cds_sequences = [
    "ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAG",  # Short sequence
    "ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAG" * 10,  # Longer sequence
    "ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAG" * 50,  # Longer sequence
]
X_text = preprocessor.transform(sample_cds_sequences)

# 3. Prepare tabular features (last values must match number of sequences)
df = pd.DataFrame(
    {
        "age": np.random.uniform(20, 80, 3),
        "variant_score": np.random.uniform(0, 1, 3),
    }
)
tab_pp = TabPreprocessor(continuous_cols=["age", "variant_score"])
X_tab = tab_pp.fit_transform(df)

# 4. Build multimodal model
tab_model = TabMlp(
    column_idx=tab_pp.column_idx,
    continuous_cols=tab_pp.continuous_cols,
    mlp_hidden_dims=[64, 32],
)

model = WideDeep(
    deeptabular=tab_model,
    deeptext=loader.as_adapter(freeze=True, output_dim=128),  # type: ignore
    head_hidden_dims=[64, 32],
    pred_dim=1,
)

# 5. Train
labels = np.random.randint(0, 2, 3)  # Last value must match number of sequences
trainer = Trainer(model, objective="binary")
trainer.fit(
    X_tab=X_tab, X_text=X_text, target=labels, n_epochs=10, batch_size=2, workers=1
)

# 6. Evaluate
predictions = trainer.predict(X_tab=X_tab, X_text=X_text)
