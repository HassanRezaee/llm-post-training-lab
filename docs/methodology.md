# Experimental protocol

## Task and splits

Eight SciPy submodules are routing labels. The input is a short API description, with the target symbol and fully qualified package references redacted. The target is a reserved label token followed by end-of-sequence. Descriptions were extracted from actual public API docstrings. There are no CAE, OneClick, or customer records.

The 395 pretraining documents come from CPython help topics and selected scikit-learn docstrings. They were deduplicated and split at document level. The downstream descriptions come only from SciPy; no SciPy task records are deliberately included in pretraining. Similar task descriptions are grouped using connected components of word-trigram Jaccard similarity ≥0.62, conflicting-label groups are dropped, and groups are assigned to train/validation/test by class. This creates unequal row counts: the held-out test contains large related groups, particularly distributions and linear algebra routines. It reduces direct duplicate leakage but cannot rule out all semantic similarities. The BPE tokenizer is fitted only on pretraining-train text; reserve task/answer/label tokens before training.

## Model and objectives

The compact decoder uses learned token and position embeddings, two causal self-attention blocks, four heads, pre-layer normalization, a GELU feed-forward network, and an untied output projection. The core uses PyTorch scaled dot-product attention with a causal mask. It learns next-token cross-entropy over document-local windows. No pretraining window crosses a document boundary.

Supervised fine-tuning predicts exactly two response tokens. For prompt p and answer a=(class,EOS), minimize `-sum_t log P(a_t | p,a_<t) / 2`. Prompt tokens are not loss targets. Validation always uses clean labels, and the checkpoint with lowest clean validation response-token loss is selected. The test set is not used for the selection within a run.

LoRA freezes dense weights and adapts each attention/feed-forward linear layer and the output projection with `W + (alpha/r) B A`, alpha=2r. B starts at zero. The optional task-token variant additionally trains additive row offsets for the reserved token embeddings and output projection (including EOS). This is not vanilla LoRA; it tests whether frozen task-specific token rows contribute to the observed failure. A separate optional PEFT script supports real model weights and NF4 QLoRA on CUDA. It is not used for the offline results.

## Controlled defects and budget

The reference config specifies the initial eight arms before execution. Every supervised neural run uses the same 160 optimizer steps, 16 samples per update, context 80 and the same three seeds. For each seed, clean and noisy arms use the same input row inventory; noise changes 25% of labels to a different class. Duplicate arms retain roughly 60% of unique rows per label and fill the original class count with repeated draws. Combined defects duplicate and then flip labels. This controls nominal row count and update budget, not effective information content. Full and LoRA share a learning rate, which is a fixed-budget comparison rather than an exhaustive per-method hyperparameter search.

After inspecting the initial run, a separate exploratory follow-up added three full-model data quality arms and two LoRA-with-task-token arms. They reuse the same base checkpoint and splits. Do not treat this follow-up as an independent confirmatory test; the original held-out results were already seen. The same caveat applies to any hypothesis suggested by the initial test outcomes. The matched-context TF-IDF baseline is an additional fairness check.

## Measurements

- Restricted classification: softmax over the eight legal label logits at the response position; accuracy, macro F1, negative log likelihood and top-label expected calibration error. This excludes probability mass on invalid tokens by definition.
- Unrestricted format: greedily decode a token then a second token; valid iff the first is a legal label and the second EOS. Exact generation requires both valid format and correct label.
- Classical baseline: character n-gram TF-IDF + logistic regression, trained on clean data only. Both full-description and matched-context variants are reported; the former may receive additional text beyond the neural truncation limit.
- Paired group bootstrap: resample held-out description groups with replacement, retain all examples and matched seeds in a sampled group, calculate mean correctness differences. Report 2.5% and 97.5% quantiles of 1,000 replicates. This is conditional on fixed trained models and data; not a confidence guarantee across new domains or pretrained initializations.
- Parameter counts are actual `numel()` for trainable tensors. Runtime is local wall time for optimization and validation, not accelerator cost or peak memory.

See the saved `summary.json`, `runs.json`, `predictions.jsonl`, `training_history.jsonl` and config. Prediction rows retain IDs, groups and probabilities so metrics can be independently verified. `report` regenerates all charts from those records. The fixed base checkpoint is shared across fine-tuning seeds; their standard deviation is not independent pretraining variance.

## Interpretation boundaries

Small data and model capacity, domain mismatch, fixed learning rates, short context, and grouped test imbalance can all affect results. The pretrained encoder is a decoder trained locally from scratch, not a general-purpose LLM. Poor accuracy is preserved instead of removed. The original LoRA arms often collapse to a few classes despite valid generation. The follow-up improves adaptation, but the lexical baseline remains much stronger. There is no measured claim about multi-GPU training, 4-bit quantization, production reliability, or large model behavior.
