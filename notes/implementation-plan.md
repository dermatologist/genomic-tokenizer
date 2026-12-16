Bell, I investigated the architecture of pytorch-widedeep, its support for custom components, and your GTEmbed 128-dimensional genomic CDS embedding model.

My conclusion is that GTEmbed can be integrated into pytorch-widedeep without modifying the framework itself. More importantly, there is a natural way to incorporate it as a genomic representation branch alongside clinical, phenotypic, or other tabular features.

I recommend starting with a frozen GTEmbed encoder and a trainable fusion network, then evaluating end-to-end fine-tuning.

One limitation of this investigation: I verified the integration pattern against the framework's source and reviewed your Hugging Face model card, but I have not executed an integration against the actual GTEmbed checkpoint. The checkpoint-loading and forward-pass compatibility still need testing.

1. Understanding how pytorch-widedeep handles custom models

The central class is WideDeep, defined in:

wide_deep.py

Its architecture organizes models into several components:

Component	Purpose	Potential genomic application
wide	Direct linear feature contributions	Known genetic risk indicators
deeptabular	Neural representation of structured features	Phenotypes, clinical variables, genomic annotations
deeptext	Neural representation of token sequences	GTEmbed processing tokenized CDS
deepimage	Neural representation of images	Histopathology or radiology
deephead	Fusion and prediction network	Combining genomic and clinical representations

The library explicitly supports custom models. Its documentation states that custom components need an output_dim property representing the number of features produced by their final activation layer. They do not necessarily need to inherit from BaseWDModelComponent.

This is the crucial extension point.

What happens internally?

When constructing a WideDeep model:

You supply one or more neural-network components.
The framework examines their output_dim attributes.
It builds the required prediction layers.
During the forward pass, it invokes the components.
It combines their outputs.

The specific combination depends on whether you configure a deep head.

Without a deep head, the framework maps component representations to prediction dimensions and adds their contributions.

With a deep head, the component representations are concatenated and passed to a shared network.

This behavior is visible in _forward_component, _forward_component_with_head, and _set_model_component in wide_deep.py.

For GTEmbed, I recommend using a deep head. It allows the model to learn nonlinear interactions between genomic representations and clinical variables.

2. What your GTEmbed model contributes

Your model is available at:

beapen/genomic-cds-embedding-dim128-v1

Its documented specifications are:

Property	GTEmbed
Architecture	Transformer encoder
Encoder layers	2
Attention heads	4
Hidden dimension	256
Output dimension	128
Embedding normalization	L2 normalized
Vocabulary	26 tokens
Maximum sequence length	2,048 tokens
Training objective	Contrastive instance discrimination
Training dataset	GENCODE v50 human protein-coding CDS
Genome assembly	GRCh38

The model uses your biologically compressed Genomic Tokenizer, representing coding sequences through amino-acid-level codon abstractions rather than ordinary character-level DNA tokens.

This matters for integration because GTEmbed is not a conventional Hugging Face text transformer.

Its documented loading procedure uses:

GenomicTokenizer
ModelConfig
CDSEmbeddingModel
A PyTorch checkpoint named model.pt

The model card documents a forward interface that accepts input_ids and optionally attention_mask, returning a [batch_size, 128] embedding.

Consequently, I would not begin with pytorch-widedeep's generic HFModel class.

Instead, I would create a small adapter around your native GTEmbed model.

3. Proposed architecture

The first useful implementation could combine:

A CDS sequence encoder using GTEmbed.
A tabular encoder using TabMlp.
A shared deep head.
A task-specific prediction layer.

Conceptually:

CDS sequence → Genomic Tokenizer → GTEmbed → 128-dimensional representation

Clinical/phenotypic variables → TabPreprocessor → TabMlp → learned tabular representation

The two representations are concatenated and passed to the fusion head to predict the research target.

For example, suppose the tabular branch produces 64 features.

The fusion network could receive:

z=[zgenomic;zclinical]z = [z_{\text{genomic}};z_{\text{clinical}}]

where:

zgenomic∈R128,zclinical∈R64z_{\text{genomic}}\in\mathbb{R}^{128},\qquad z_{\text{clinical}}\in\mathbb{R}^{64}

Therefore:

z∈R192z\in\mathbb{R}^{192}

A fusion head could transform these 192 features into a prediction.

This is an illustrative architecture, not an empirically optimized configuration.

4. Building the custom GTEmbed component

The most important implementation is an adapter that exposes GTEmbed using the interface expected by WideDeep.

Below is the proposed implementation.

import torch
from torch import nn


class GTEmbedWideDeepAdapter(nn.Module):
    """
    Adapts a pretrained GTEmbed encoder for pytorch-widedeep.

    Expected input:
        Tensor[B, 2, L]

    Channel 0:
        Token IDs

    Channel 1:
        Attention mask

    Output:
        Tensor[B, 128]
    """

    def __init__(
        self,
        encoder: nn.Module,
        embedding_dim: int = 128,
        freeze: bool = True,
    ):
        super().__init__()

        self.encoder = encoder
        self.output_dim = embedding_dim
        self.freeze_encoder = freeze

        if freeze:
            for parameter in self.encoder.parameters():
                parameter.requires_grad = False

            self.encoder.eval()

    def train(self, mode: bool = True):
        super().train(mode)

        if self.freeze_encoder:
            self.encoder.eval()

        return self

    def forward(self, x):
        input_ids = x[:, 0, :].long()
        attention_mask = x[:, 1, :].long()

        if self.freeze_encoder:
            with torch.no_grad():
                embeddings = self.encoder(
                    input_ids,
                    attention_mask=attention_mask,
                )
        else:
            embeddings = self.encoder(
                input_ids,
                attention_mask=attention_mask,
            )

        if embeddings.ndim != 2:
            raise ValueError(
                "GTEmbed must return a 2D tensor."
            )

        if embeddings.shape[1] != self.output_dim:
            raise ValueError(
                "Unexpected GTEmbed embedding dimension."
            )

        return embeddings


The adapter performs four important functions:

Exposes output_dim, satisfying the framework's component contract.
Converts the incoming tensor into the arguments GTEmbed expects.
Supports either frozen or trainable encoder weights.
Returns a representation rather than a final task prediction.

The adapter can be passed directly as deeptext.

Although a DNA coding sequence is not ordinary natural-language text, deeptext is the most appropriate existing interface because the input is a token sequence.

The [B, 2, L] input representation is an adapter design choice, not a requirement imposed by GTEmbed.

5. Preparing genomic input

I recommend handling tokenization outside the model.

For each sequence:

Apply the official Genomic Tokenizer.
Obtain input_ids.
Obtain attention_mask.
Pad to a consistent length.
Package both arrays into a combined tensor.

An illustrative preprocessing function is:

import numpy as np


def prepare_genomic_inputs(
    sequences,
    tokenizer,
    max_length=2048,
):
    tokenized = tokenizer(
        sequences,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    input_ids = tokenized["input_ids"]
    attention_mask = tokenized["attention_mask"]

    combined = torch.stack(
        [input_ids, attention_mask],
        dim=1,
    )

    return combined.numpy().astype(np.int64)


This preprocessing design must be checked against the installed genomic-tokenizer version. The model card confirms batched tokenization with padding and attention masks, but does not establish that every argument above is supported.

An important biological consideration: Do not accept silent truncation as a default preprocessing policy.

GTEmbed has a documented maximum of 2,048 tokens. Longer CDS inputs need an explicit strategy, such as exclusion, validated segmentation, or aggregation of multiple embeddings.

6. Integrating GTEmbed with TabMlp

Once GTEmbed is loaded as a PyTorch module, constructing the multimodal model is straightforward.

from pytorch_widedeep.models import (
    WideDeep,
    TabMlp,
)
from pytorch_widedeep.preprocessing import (
    TabPreprocessor,
)
from pytorch_widedeep import Trainer


# genomic_encoder is a loaded CDSEmbeddingModel

genomic_component = GTEmbedWideDeepAdapter(
    encoder=genomic_encoder,
    embedding_dim=128,
    freeze=True,
)

# Example tabular variables
tab_preprocessor = TabPreprocessor(
    embed_cols=["phenotype_category"],
    continuous_cols=["age", "variant_score"],
)

X_tab = tab_preprocessor.fit_transform(
    train_dataframe
)

tabular_component = TabMlp(
    column_idx=tab_preprocessor.column_idx,
    cat_embed_input=tab_preprocessor.cat_embed_input,
    continuous_cols=tab_preprocessor.continuous_cols,
    mlp_hidden_dims=[128, 64],
)

model = WideDeep(
    deeptabular=tabular_component,
    deeptext=genomic_component,
    head_hidden_dims=[128, 64],
    pred_dim=1,
)

trainer = Trainer(
    model,
    objective="binary",
)

trainer.fit(
    X_tab=X_tab,
    X_text=X_genomic,
    target=y_train,
    n_epochs=10,
    batch_size=32,
)


Here, train_dataframe, X_genomic, y_train, and genomic_encoder are inputs supplied by the research pipeline.

This example uses a binary classification objective solely to demonstrate the integration.

A critical requirement is that each row of X_tab, X_genomic, and y_train represents the same observation.

The framework's examples establish the use of Trainer, X_tab, X_text, custom components, and multimodal training.

Before relying on this code for experiments, the exact tensor-compatible Trainer input path should be smoke-tested against the installed framework version.

7. An alternative: precompute the embeddings

There is another approach I would seriously consider for your first experiment.

Instead of executing GTEmbed during every training batch:

Load your pretrained GTEmbed model.
Generate a 128-dimensional embedding for each relevant CDS.
Store these embeddings.
Combine them with structured features.
Train a downstream pytorch-widedeep model.

This separates expensive representation generation from downstream task learning.

It also provides a convenient way to compare several models using exactly the same genomic features.

For example, your training data might contain:

Feature group	Variables
Genomic representation	gtembed_0 through gtembed_127
Clinical	Age, laboratory measurements
Phenotypic	HPO-derived indicators
Variant information	Consequence, allele frequency, annotation scores
Outcome	Research classification target

You could then use TabPreprocessor and TabMlp to learn over the combined feature set.

This does not exercise a custom GTEmbed component, but it is an important baseline.

8. Which integration strategy should you choose?

I would evaluate three distinct strategies.

Strategy	GTEmbed weights	Fusion approach	Primary advantage
A. Precomputed embeddings	Frozen	Tabular model	Simple, reproducible baseline
B. Custom GTEmbed component	Frozen	Shared deep head	Clean multimodal architecture
C. End-to-end GTEmbed	Trainable	Shared deep head	Task-specific adaptation

My recommendation is B as the target architecture, with A as the initial experimental baseline.

Strategy C should follow only after establishing whether the frozen representation contains useful task-related information.

Because GTEmbed was trained with a contrastive representation-learning objective rather than a particular clinical target, downstream predictive usefulness should be demonstrated rather than assumed.

9. Important implementation details that I would verify

Several details deserve attention before turning the adapter into a reusable library.

Checkpoint loading

Your Hugging Face repository documents downloading config.json and model.pt, constructing CDSEmbeddingModel, and loading its state dictionary.

The model card does not describe a standard AutoModel.from_pretrained() interface. Therefore, the original GTEmbed classes should be used rather than assuming Transformers compatibility.

Tokenizer fidelity

The exact tokenizer vocabulary, token order, padding convention, and preprocessing behavior must match the pretrained checkpoint.

Freezing behavior

Disabling gradients is not enough by itself. The encoder should also remain in evaluation mode when frozen so that any stochastic training behavior is disabled.

Prediction versus representation

GTEmbed must return its 128-dimensional embedding, not a task-specific prediction. WideDeep will construct the downstream prediction mechanism.

Input alignment

The CDS, clinical variables, labels, and any variant-level annotations must correspond to the same sample or explicitly defined biological relationship.

Embedding granularity

This is particularly important for your genomic research.

A CDS-level embedding is not inherently a patient-level representation. If one patient has multiple candidate genes or variants, the project needs a principled aggregation or gene-ranking design.

Data leakage

Splitting samples randomly may overestimate generalization if closely related transcripts, multiple variants from the same gene, or repeated patient observations appear across training and test sets.

10. Proposed implementation plan

I would organize the work into five phases.

Phase 1: Verify independent GTEmbed inference

Before integrating with pytorch-widedeep:

Load ModelConfig and CDSEmbeddingModel.
Load model.pt.
Tokenize a representative CDS.
Confirm an output of shape [1, 128].
Test batched input with padding.
Check that the outputs are finite and approximately unit-normalized.
Establish handling of sequences exceeding 2,048 tokens.

Acceptance criterion: Reproducible, deterministic embeddings for fixed inputs in evaluation mode.

Phase 2: Implement the adapter

Add a reusable Python module implementing GTEmbedWideDeepAdapter.

Test:

Batch sizes of 1 and greater than 1.
CPU execution and GPU execution if available.
Frozen and unfrozen encoder modes.
Expected output dimensions.
Padding and attention-mask handling.
Backpropagation through the adapter when unfrozen.

Acceptance criterion: The component passes forward- and backward-pass tests.

Phase 3: Integration smoke test

Construct a minimal WideDeep model using:

GTEmbed as deeptext.
TabMlp as deeptabular.
A shared deep head.

Run a single forward pass, followed by a small training experiment.

Check that the main model produces the expected prediction shape, without hidden type or device mismatches.

Acceptance criterion: Training and prediction execute successfully without modifying pytorch-widedeep.

Phase 4: Experimental benchmarking

Compare:

Tabular predictors only.
GTEmbed embeddings only.
Combined tabular and GTEmbed representations.
Combined representations with trainable GTEmbed, if justified.

Report appropriate metrics and uncertainty estimates for the selected research task.

For gene prioritization, ranking metrics such as Recall@K and mean reciprocal rank may be more appropriate than ordinary classification accuracy.

For variant pathogenicity classification, AUROC, AUPRC, and calibration should be considered, with attention to class imbalance and leakage.

Phase 5: Research evaluation and documentation

Create:

A reproducible loading example.
A multimodal training notebook.
Configuration files specifying checkpoint and tokenizer revisions.
Unit tests for the adapter.
Documentation describing biological limitations and data provenance.
A benchmark comparing frozen and fine-tuned embeddings.
11. Research opportunity

Given your ongoing GTEmbed research, I think the most interesting contribution is not simply demonstrating that the model works with pytorch-widedeep.

It is demonstrating whether a biologically informed CDS representation contributes complementary information to structured biomedical features.

For example, a possible research question is:

Does combining codon-informed genomic embeddings with structured phenotypic and variant annotations improve disease-gene prioritization compared with using either information source independently?

That is a testable hypothesis.

The framework provides a useful experimental environment because the genomic representation and structured input branches can be evaluated independently and together.

Your model card explicitly identifies disease-gene discovery and gene prioritization as research-oriented use cases, while also noting that the released model has not been clinically validated.

12. Relevant upstream examples

The following files are particularly valuable for implementation:

Resource	Why it matters
07_custom_components.ipynb	Custom component integration
16_Usign_a_custom_hugging_face_model.ipynb	Custom Hugging Face model adaptation
20_Using_huggingface_within_widedeep.ipynb	Built-in Hugging Face integration
wide_deep.py	Actual component assembly and dispatch logic
readme_snippets.py	Multimodal training patterns

These examples are listed in the project repository, and the implementation source confirms the custom-component contract.

Final recommendation

I would implement this as a small independent integration package rather than modifying either upstream project.

A suitable design would have three public components:

GTEmbedLoader, responsible for loading the checkpoint and tokenizer.
GTEmbedWideDeepAdapter, responsible for exposing the embedding model as a compatible neural-network component.
GenomicPreprocessor, responsible for reproducible CDS tokenization and batching.

This separation would allow your GTEmbed models to be used within pytorch-widedeep while preserving their original implementation and supporting future embedding variants.

