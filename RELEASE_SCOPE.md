# Public release scope

Source snapshot selected from the private `LazyPlex/LLM-Model` repository on 2026-12-12. Canonical public release: https://github.com/LazyPlex/genesis-native .

Included by explicit allowlist:
- `genesis.py`, `tokenizer.py`, `prepare_data.py`, `smoke_experiment.py`
- `benchmark_splits.py`, `instruction.py`, `synthetic_native.py`
- four small deterministic unit-test modules
- `requirements.txt` and newly written public documentation

Excluded:
- all private repository history and internal workflow files
- all corpora and source registries, including possible third-party text
- all checkpoints, trained weights, GPU outputs and notebooks
- internal planning reports, cloud addresses, storage manifests and authorization details

## What has and has not been checked

The selected source files were reviewed for obvious credential-token patterns, external-service calls and dependency boundaries before publication. That screening is **not** a formal security audit or a complete third-party licensing investigation. The project license applies to the published original code and documents only; any redistributor must comply with third-party dependency licenses separately.

No state of the private training project was modified to prepare this public source snapshot. The public release does not claim that the 1B/2B/8B research lineages are represented by trained, downloadable models.
