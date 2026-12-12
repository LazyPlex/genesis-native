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

## Research boundaries

The separately maintained private Genesis development line investigates larger architectures, instruction learning, multilingual behavior and reproducible evaluation. A research target of up to **10 billion dense parameters** is a resource ceiling, not a statement that such a model has been trained or released. The public reference here contains only the smaller functional implementations and tests; no private checkpoints are redistributed. Benchmark scores and wider model quality cannot be inferred from passing these unit tests.

## Open source and contribution

Source code is published under the MIT license. No rights are granted here to third-party text datasets or external models. Issues and pull requests with reproducible tests, documentation and clear provenance are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

Maintainer: LazyPlex. Personal developer profile: https://github.com/surajsingh5803

**Canonical public repository:** https://github.com/LazyPlex/genesis-native

This source release was reviewed and copied from an earlier public reference snapshot. The original private Genesis research code and checkpoints remain in a separate private repository.
