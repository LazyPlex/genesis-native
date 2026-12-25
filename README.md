# Genesis Native: public reference snapshot

**Status as of 25 December 2026: maintained public reference snapshot. Not a usable model.**

This repository is a small, public, from-scratch PyTorch reference implementation
published by Lazy Plex. It is **not** the Genesis Native flagship project, it
contains **no trained or downloadable model**, and it is **not** a
production-ready assistant or evidence of GPT-class performance.

## Relationship to the flagship project

- The flagship Genesis Native research project is the **private**
  `LazyPlex/LLM-Model` repository. It is not public, and no private weights,
  datasets, checkpoints, notebooks, credentials, or internal reports are
  published here.
- This repository (`LazyPlex/genesis-native`) is a separate, deliberately
  limited public reference snapshot selected from that work. It does not track
  the flagship day to day, and nothing here should be read as the flagship's
  current state beyond the dated status note below.
- Genesis Flexi / Flexi-90 and LP AI are separate projects again. They are not
  in this repository and are not represented by this snapshot.

## Honest status of the flagship research (25 December 2026)

- Certification: **0/20**. Nothing has been promoted.
- The binding failure is **coherent generation**. Language learning is
  measurable, but reliable coherent answers to unseen questions have not been
  demonstrated.
- The roughly 1B-parameter line is **parked**. No new 1B training runs without
  the founder's explicit direction.
- No usable Genesis model is available, here or elsewhere. Any earlier wording
  implying a trained, downloadable, or production model was inaccurate and has
  been removed.
- The long-term research ceiling is 10 billion dense parameters. That is a
  ceiling, not a trained model. No 10B model is claimed.

## What is included

- `genesis.py`: small causal decoder-only transformer reference code with
  randomly initialised weights, training/evaluation/generation helpers, and
  checkpoint/resume support.
- `tokenizer.py`: reversible UTF-8 byte / byte-pair tokenizer reference code.
- `prepare_data.py`: document deduplication, deterministic train/validation
  splits, hashes and provenance metadata. Declared licences must be
  independently verified before any use.
- `smoke_experiment.py`, `instruction.py`, `benchmark_splits.py`,
  `synthetic_native.py`: tiny synthetic / experimental helpers. They test
  pipeline mechanics only and are not evidence of generalisation.
- `tests/`: small regression tests for masking, training updates, tokenizer
  round-trip, dataset separation, and CPU resume.

## Quick start

Python 3.11+ is recommended; CPU is enough for the reference code and tests.
Install the dependency in `requirements.txt`, then run the unit tests with
Python's standard test discovery over the `tests/` directory. Expect toy
behaviour only: output from a briefly trained tiny model can be nonsensical
and is not a conversational model. No pretrained weights or external LLM API
are needed, and none are provided.

If you train on your own text, use only material you have the rights to use,
with separate train and validation files. A claimed licence tag in a data
file is not permission to copy, redistribute, or train on content.

## Validation and its limits

See [VALIDATION.md](VALIDATION.md). The last recorded verified run of this
public reference code was on 25 December 2026 (7 unit tests and a 5-step
synthetic CPU smoke run, local Python 3.12, CPU PyTorch). Passing those tests verifies reference-code mechanics only.
It does not demonstrate language-model competence, generalisation, or the
quality of any private research weights. No independent reproduction or full
security audit has been completed.

Continuous integration is configured under `.github/workflows/`. Its presence
is not, by itself, evidence that the current commit has passed CI; check the
Actions tab for an actual run result.

## Scope, licence, and contribution

- Release scope and exclusions: [RELEASE_SCOPE.md](RELEASE_SCOPE.md)
- Dated status note: [STATUS.md](STATUS.md)
- Licence: MIT, see [LICENSE](LICENSE). The licence covers the published
  original code and documents in this repository only. No rights are granted
  to third-party datasets, external models, or private Lazy Plex research.
- Contributions: [CONTRIBUTING.md](CONTRIBUTING.md). Security reports:
  [SECURITY.md](SECURITY.md).

Maintainer: LazyPlex. Founder/developer: Suraj Singh.
Canonical public repository: https://github.com/LazyPlex/genesis-native
