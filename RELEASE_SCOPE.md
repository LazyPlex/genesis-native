# Public release scope

Canonical public release: https://github.com/LazyPlex/genesis-native
Last reviewed: 25 December 2026.

This repository is a public reference snapshot selected from the private
`LazyPlex/LLM-Model` flagship repository. The flagship remains private; this
snapshot does not mirror it and does not represent its current internal state
beyond the dated summary in [STATUS.md](STATUS.md).

Included:
- Small reference source files (`genesis.py`, `tokenizer.py`,
  `prepare_data.py`, `smoke_experiment.py`, `benchmark_splits.py`,
  `instruction.py`, `synthetic_native.py`)
- Four small deterministic unit-test modules under `tests/`
- `requirements.txt`, CI configuration under `.github/workflows/`, and public
  documentation (`README.md`, `STATUS.md`, `VALIDATION.md`,
  `CONTRIBUTING.md`, `SECURITY.md`, `LICENSE`)

Excluded:
- All private repository history and internal workflow files
- All corpora and source registries, including possible third-party text
- All checkpoints, trained weights, GPU outputs, and notebooks
- Internal planning reports, cloud addresses, storage manifests, and
  authorisation details
- Genesis Flexi / Flexi-90 and LP AI code, data, and weights

## Licence

The published original code and documents in this repository are under the
MIT licence in [LICENSE](LICENSE), copyright LazyPlex. That licence grants no
rights to private Lazy Plex research, third-party datasets, or external
models. Redistributors must comply with third-party dependency licences
separately.

## Checks and their limits

Selected source files were screened for obvious credential patterns,
external-service calls, and dependency boundaries before publication. That
screening is not a formal security audit or a complete third-party licensing
investigation. No trained model is offered, and no capability claim beyond
reference-code mechanics is made.
