# Data provenance and licenses

The JSONL files are extracted from installed, openly licensed documentation, not generated customer queries. `provenance.json` records source package versions and SHA-256 hashes. The original names are retained as record IDs for audit, but the model receives only `text`, never `id`, `source`, `group`, or the label field as input. The response label is used only as the supervised target.

| Source | Snapshot | Use | Terms |
|---|---|---|---|
| [CPython 3.13.5](https://github.com/python/cpython/tree/v3.13.5/Lib/pydoc_data) | `pydoc_data.topics` | Causal pretraining | [PSF license](https://docs.python.org/3.13/license.html); documentation examples also available under 0BSD |
| [scikit-learn 1.8.0](https://github.com/scikit-learn/scikit-learn/tree/1.8.0) | Public API docstrings, selected modules | Causal pretraining | BSD-3-Clause |
| [SciPy 1.17.0](https://github.com/scipy/scipy/tree/v1.17.0) | Public API descriptions, eight modules | Supervised intent routing | BSD-3-Clause, subject to upstream notices |

Copyright belongs to the original projects and their contributors. Upstream license notices from the installed distributions are included under `licenses/`. This project's proposed MIT license applies to its original implementation, not to the extracted upstream text. The Python Software Foundation license and notices also cover Python documentation modifications: selected topics were serialized and split; API docstrings were selected, truncated, and normalized. SciPy task descriptions were shortened and API names/references redacted. Synthetic label corruption and duplication are generated at run time only.

No claims are made that upstream text covers real support tickets, or that pretrained models have not encountered related technical prose elsewhere. This is a narrow documentation-routing task. The recorded results are not an external public benchmark leaderboard.

Recreate the snapshot with Python 3.13.5 and the package versions in `provenance.json`:

```bash
pip install -e '.[prepare]'
python scripts/prepare_snapshot.py --out data/recreated
```

The checked-in snapshots are the canonical reference data. Snapshot preparation may change across patch versions or builds; compare hashes. The regular offline training path does not require installing the original source libraries at the exact preparation versions.
