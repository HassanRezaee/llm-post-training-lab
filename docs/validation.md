# Validation record

Reference execution: December 9, 2026. The offline experiment used the CPU, the versioned documentation snapshots in `data/`, and the committed configurations. The environment and per-fit metrics are included in the machine-readable summaries.

- Executed the 24 initial fine-tuning fits and 15 exploratory follow-up fits. Both full-text and context-matched lexical baselines were fitted.
- Ran `python -m pytest -q --cov=posttrain_lab --cov-report=term`: **42 tests passed; 88% statement coverage**. The optional Hugging Face GPU training extension is not included in that coverage target and was not executed.
- Verified source snapshot hashes, disjoint document and description groups, corruption controls, answer-only loss masking, causal attention, adapter parameter freezing and counts, checkpoint round trips, and prediction-level metric recomputation.
- Regenerated the learning curves, data-quality comparison, held-out performance, parameter-efficiency chart, and confusion matrices from actual logs and predictions. Inspected the rendered figures.
- The test suite exercises a complete smoke pretraining/fine-tuning/report-generation pipeline on CPU. It also reproduces selected reference checkpoint predictions.

Unverified: CUDA/MPS numerical behavior, live Hugging Face model download/training, quantized fine-tuning, the Docker build, remote GitHub Actions execution, and an authenticated private repository upload. No such results are claimed.
