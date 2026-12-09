# LLM Post-Training Lab

**Controlled experiments in language-model adaptation, data quality, and parameter-efficient fine-tuning.**

A reproducible, CPU-scale research lab: learn a small causal Transformer from real technical documentation, adapt it to routing API descriptions, and measure what happens when training labels are wrong or examples are duplicated. A strong lexical baseline and negative results are deliberately retained.

[Methodology](docs/methodology.md) · [Data provenance](data/README.md) · [Results report](reports/reference/report.html) · [Validation](docs/validation.md)

## Reference experiment

| Quantity | Value |
|---|---:|
| Pretraining documents | 395 (336 train, 59 validation) |
| Downstream API descriptions | 469 (264 train, 61 validation, 144 test) |
| Routing classes | 8 |
| Decoder parameters | 202,368 |
| Pretraining token positions processed | 537,600 |
| Neural fine-tuning fits | 39 (24 initial, 15 exploratory follow-up) |
| Held-out description groups | 78 |

All data are extracted from actual CPython, scikit-learn and SciPy documentation. No customer records or proprietary enterprise data are used. Training and validation use disjoint document/description groups; the tokenizer is fitted on pretraining-train documents only. Dataset hashes and upstream licenses are included.

## Results

![Pretraining learning curve](reports/reference/pretraining_loss.png)

The held-out next-token cross-entropy fell from 6.657 to 4.042 nats. This is an improvement in the language-model objective, not proof of downstream transfer.

![Fine-tuning learning curves](reports/reference/finetuning_loss.png)

| Method | Accuracy | Macro F1 | Trainable parameters |
|---|---:|---:|---:|
| Character TF-IDF + logistic regression, full text | 88.2% | 0.829 | — |
| Character TF-IDF + logistic regression, matched context | 87.5% | 0.814 | — |
| Randomly initialized Transformer, full fine-tuning | 75.9% | 0.725 | 202,368 |
| Pretrained Transformer, full fine-tuning | 47.7% | 0.427 | 202,368 |
| LoRA rank 2 | 10.9% | 0.032 | 5,760 |
| LoRA rank 8 | 18.1% | 0.052 | 23,040 |
| LoRA rank 16 | 14.6% | 0.057 | 46,080 |
| LoRA rank 8 + task-token adaptation (exploratory) | 39.6% | 0.318 | 24,448 |

Neural results are means over seeds 13, 37 and 71. The same pretrained checkpoint is reused. TF-IDF means term frequency–inverse document frequency; LoRA means low-rank adaptation. The matched-context baseline receives the same truncated description as the neural methods. All metrics are recomputable from saved predictions.

![Held-out performance across experimental arms](reports/reference/heldout_performance.png)

### Data quality at fixed update budget

Each neural fine-tuning arm sees the same nominal row count, batch size and optimizer-step budget. Corrupted arms introduce 25% label flips, replace about 40% of unique descriptions with repeats, or combine these defects. The validation and test sets remain clean.

![Matched-budget data quality experiment](reports/reference/data_quality.png)

In the full-fine-tuning follow-up, clean data reaches 47.7% accuracy, versus 25.7% with label noise, 38.9% with duplication and 33.6% with both. The paired group-bootstrap accuracy difference for clean minus label noise is +22.0 percentage points, with a descriptive 95% interval of [+12.8, +26.4]. The adapter results are weaker and are not monotonically ordered by defect severity. These follow-up comparisons were added after examining the original results; they are exploratory, not independent confirmation.

### Parameter efficiency and failure analysis

![Parameter efficiency](reports/reference/parameter_efficiency.png)

The initial rank-8 adapter produces a structurally valid answer in 99.5% of cases but achieves only 18.1% accuracy. Allowing selected task-token rows in the embedding and output projection to adapt improves accuracy to 39.6% while training 24,448 parameters (10.8% of the adapted model). This variant is not vanilla LoRA. The result suggests a useful debugging hypothesis about frozen task-token representations rather than demonstrating competitive LLM performance.

![Confusion matrices](reports/reference/confusion_matrices.png)

## Experiment design

```mermaid
flowchart LR
  A[Real Python and scikit-learn docs] --> B[Document-level split]
  B --> C[BPE tokenizer and causal pretraining]
  C --> D[Shared decoder checkpoint]
  E[SciPy API descriptions] --> F[Similarity-grouped split]
  F --> G[Clean or corrupted training examples]
  D --> H[Full tuning or LoRA]
  G --> H
  F --> I[Clean validation and held-out test]
  H --> I
  G --> J[TF-IDF baseline on clean data]
  J --> I
  I --> K[Metrics, confidence intervals, failure analysis]
```

The decoder uses two causal self-attention blocks, four heads, a 64-dimensional hidden state and an 80-token context. The supervised objective predicts a reserved routing label and an end-of-sequence token, with no loss on prompt tokens. LoRA injects a low-rank update `W + (alpha/r) B A` into linear projections while freezing the base weights. Model selection uses clean validation loss, not test metrics.

## Run locally

Python 3.11+ is recommended. The reference environment is recorded in `reports/reference/summary.json`. Once dependencies are installed, the core experiments run without network access or an API key.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
posttrain verify --data data
python -m pytest -q
```

Quick end-to-end smoke run:

```bash
posttrain run --data data --config configs/smoke.json --out reports/local-smoke
```

Reproduce the reference and follow-up experiments in fresh output directories:

```bash
posttrain run --data data --config configs/reference.json --out reports/local-reference
posttrain run --data data --config configs/followup.json \
  --base-run reports/local-reference --out reports/local-followup
posttrain report --out reports/local-reference --extra reports/local-followup
```

Open `reports/local-reference/report.html` in a browser. To regenerate the supplied plots without retraining:

```bash
posttrain report --out reports/reference --extra reports/followup
```

All reference experiments were executed on CPU. CUDA and Apple Metal Performance Shaders (MPS) device options are implemented but not verified here. Differences in library versions or devices may affect numerical results.

### Optional open-weight model adaptation

The separate `scripts/hf_lora.py` implements response-masked supervised fine-tuning using Hugging Face Transformers and Parameter-Efficient Fine-Tuning (PEFT). It supports a standard LoRA adapter and an optional NormalFloat4 quantized LoRA (QLoRA) path for NVIDIA CUDA hardware. This path is supplied as an extension and has **not** been run in the offline environment; none of its results are included above. See `python scripts/hf_lora.py --help` after installation. For a small pretrained model:

```bash
python -m pip install -e '.[hf]'
python scripts/hf_lora.py --model HuggingFaceTB/SmolLM2-135M \
  --out reports/hf-clean
```

Use the script's supported quantization option only on compatible CUDA hardware after installing `.[hf,quant]`. Model downloads are subject to upstream license terms and availability. See [methodology](docs/methodology.md) and the script help before comparing optional runs.

## Repository layout

```text
configs/       Fixed experiment configurations
data/          Versioned documentation snapshots, hashes and source licenses
src/           Tokenization, decoder, adapters, corruption, training, evaluation
scripts/       Snapshot preparation, optional PEFT training, guarded private upload
reports/       Actual logs, predictions, plots, summaries and selected checkpoints
tests/         Leakage, masking, adapter, metric and end-to-end regression tests
docs/          Protocol, limitations and validation
```

## Limitations and next experiments

The trained model is a compact research decoder, not a general-purpose large language model. The task is narrow and has a strong lexical signal. Pretraining domains differ from the routing task; the shared learning rate and fixed update budget are not optimized separately for each method. Related description groups and a modest test sample limit statistical generalization. The follow-up was motivated by seen test results. Larger open-weight models, independently held-out datasets, multiple pretraining initializations and matched compute/memory measurements are natural next experiments. There is no measured claim about GPU, multi-GPU, QLoRA, or production performance.

## References

- [Hu et al., LoRA: Low-Rank Adaptation of Large Language Models (2021)](https://arxiv.org/abs/2106.09685)
- [Dettmers et al., QLoRA: Efficient Finetuning of Quantized LLMs (2023)](https://arxiv.org/abs/2305.14314)
- [Vaswani et al., Attention Is All You Need (2017)](https://arxiv.org/abs/1706.03762)
- [SentencePiece](https://github.com/google/sentencepiece) · [PEFT documentation](https://huggingface.co/docs/peft/)
- [CPython](https://github.com/python/cpython) · [scikit-learn](https://scikit-learn.org/) · [SciPy](https://scipy.org/)

Code: MIT license. Extracted data and upstream notices: [data licenses](data/README.md).
