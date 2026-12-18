# Genesis Native: open-source research reference

**Status:** experimental research code. **Not** a pretrained model, a production-ready assistant, or evidence of GPT-class performance.

Genesis Native is an independent, from-scratch PyTorch implementation of a small causal language model, with a reversible UTF-8 byte tokenizer, optional deterministic byte-pair tokenizer, training and evaluation scripts, checkpoint/resume support, a rights-conscious corpus preparation tool, and controlled instruction-learning experiments.

This is a deliberately limited **public reference release** prepared from the private Genesis development project. It does **not** contain private model weights, datasets, research notebooks, cloud credentials, benchmark answer keys, or internal operational reports. A fully trained public model is not offered.

## What is included

- `genesis.py`: causal decoder-only transformer, randomly initialized weights, train/evaluate/generate, checkpoint recovery with training fingerprints.
- `tokenizer.py`: Unicode round-trip byte-pair tokenizer and serialized token merges.
- `prepare_data.py`: exact document deduplication, deterministic document-level train/validation splits, hashes and provenance metadata. Declared licenses **must be independently verified**.
- `smoke_experiment.py`: tiny original synthetic CPU next-byte training example.
- `instruction.py`, `benchmark_splits.py`, `synthetic_native.py`: experimental response-only supervision and controlled split construction. Not evidence of broad generalization.
- `tests/`: core regression tests for causal masking, training updates, tokenizer round-trip, dataset separation and exact CPU resume.

## Quick start

Python 3.11+ recommended. CPU works for the small smoke experiment.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python smoke_experiment.py --steps 20 --output data/smoke-001
python genesis.py sample --checkpoint data/smoke-001/genesis.pt --prompt "Record" --tokens 30
```

The synthetic experiment uses constructed sentences and only tests a tiny next-token learning pipeline. The output can be nonsensical and **is not a conversational model**. No downloaded pretrained weights or external LLM API are needed for the above steps.

## Using your own approved text

For a small, rights-reviewed text file, provide separate train and validation files, each longer than the selected context length:

```bash
python genesis.py train --data your-train.txt --validation your-validation.txt --context 64 --width 64 --layers 2 --heads 4 --steps 20 --output data/my-first-model.pt
python genesis.py sample --checkpoint data/my-first-model.pt --prompt "Hello" --tokens 20
```

To prepare your own reviewed JSONL document collection:

```bash
python prepare_data.py --input your-corpus.jsonl --output data/prepared --allow-license CC0-1.0
```

Each JSONL document must declare `text`, `source` and `license`. A claimed license tag is **not** permission to copy, redistribute, or train on content. Review actual rights, privacy, and terms first.

## Reproducible validation

The original public release passed [7 unit tests and a 5-step CPU training/checkpoint smoke test](https://github.com/LazyPlex/LazyPlex/actions/runs/49009217746). See [VALIDATION.md](VALIDATION.md) for the exact scope and limitations. Those results do not imply general language-model competence. Continuous integration for this dedicated repository is also configured under [GitHub Actions](https://github.com/LazyPlex/genesis-native/actions).

## Private research progress and GPU funding (2026-12-18)

Genesis Native is a bootstrapped research project of Lazy Plex (https://lazyplex.com), India. This MIT-licensed repository is the public, reproducible reference release, not the full development repository.

**Primary development repository:** https://github.com/LazyPlex/LLM-Model (**private**; authentication and permission required). The private repository contains the evolving architecture, training infrastructure, internal evaluation code and research records. Private model checkpoints and data are not published here. Selected supporting evidence may be shared with legitimate research-funding reviewers upon request, subject to confidentiality and data rights.

### Current research and engineering status

- **Native model:** the team reports a 1.026-billion-parameter experimental model developed from random initialization, with GPU training conducted on Kaggle and checkpoint integrity checks. The longer-term research ceiling is 10 billion dense parameters; no trained 10B model is claimed.
- **Corpus:** the December internal project report records 2,120,972 unique admitted native training tokens after provenance, deduplication, privacy and contamination screening. Admission is not the same as tokens processed during training.
- **Evaluation:** the private repository merged a strict readiness gate for 20 capability categories, with a successful full evaluator CPU integration CI run (December 16). This validates evaluation software, not model competence.
- **Training reliability:** native training rollback, bounded replay, optimizer-state validation and restart regression tests were integrated into the private repository on December 16. The corresponding CPU integration CI run completed successfully.
- **Data governance:** shared privacy and URL-provenance checks and extraction quarantine were merged into private corpus curation on December 16.
- **Neural research:** internal controlled experiments investigate analytical semantic attention, associative memory, fixed-weight computational circuits, gradient interference, gated memory and replay. Positive small-scale results have not yet established reliable transfer to the full model.
- **Known limitations:** the internal retention-ladder report records a loss improvement from 4.1133 to 3.9969 without exact-match gains on its 112-item development set. Its promotion gate failed. Coherent generation, reliable capability acquisition and knowledge retention at billion-parameter scale remain unresolved. No production readiness, GPT-class performance or peer-reviewed breakthrough is claimed.

The December 16 repository integration and CI statements were checked against the private GitHub project. Other numerical research results above are team-reported internal results; the underlying checkpoints, datasets and run receipts are not included in this public release. The public reference can be evaluated independently using the instructions above.

### Research compute request

We are seeking up to **10,000 NVIDIA H100 GPU hours**, with an initial milestone-based allocation of 1,000 hours also useful. The requested allocation is a proposed budget, not a measured requirement. The immediate priorities are establishing a stable training baseline, measuring throughput and memory requirements, testing learning and retention methods against matched controls, and reporting reproducible results. Subject to those gates and sufficient rights-reviewed data, the longer-term training objective is up to 20 billion processed tokens, with scaling experiments only after smaller configurations demonstrate meaningful results.

Planned deliverables include baseline and ablation results, GPU-hour and token accounting, checkpoint integrity records, held-out evaluations, negative results, and a public non-confidential research summary. Current free, time-limited GPU access constrains sustained experiments and reproducibility.

**Research contact:** info@lazyplex.com  
**Founder/developer:** Suraj Singh — https://github.com/surajsingh5803

## Research boundaries

The separately maintained private Genesis development line investigates larger architectures, instruction learning, multilingual behavior and reproducible evaluation. A research target of up to **10 billion dense parameters** is a resource ceiling, not a statement that such a model has been trained or released. The public reference here contains only the smaller functional implementations and tests; no private checkpoints are redistributed. Benchmark scores and wider model quality cannot be inferred from passing these unit tests.

## Open source and contribution

Source code is published under the MIT license. No rights are granted here to third-party text datasets or external models. Issues and pull requests with reproducible tests, documentation and clear provenance are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

Maintainer: LazyPlex. Personal developer profile: https://github.com/surajsingh5803

**Canonical public repository:** https://github.com/LazyPlex/genesis-native

This source release was reviewed and copied from an earlier public reference snapshot. The original private Genesis research code and checkpoints remain in a separate private repository.
