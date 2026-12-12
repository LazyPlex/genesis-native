# Public release validation

## Verified run

- GitHub Actions: https://github.com/LazyPlex/LazyPlex/actions/runs/49009217746
- Execution date: 2026-12-12 UTC
- Workflow: `Genesis Native public reference validation`
- Status: **completed / success** on the public `genesis-native-public` branch
- Environment: standard GitHub-hosted Ubuntu runner, Python 3.11, CPU PyTorch in a fresh workflow checkout

### Tests

`python -m unittest discover -s tests -v`

Result: **7 tests passed**, including tokenizer Unicode round-trip, causal attention, small training update, generation, data split/deduplication, and exact CPU resume.

### Smoke training

`python smoke_experiment.py --steps 5 --output data/public-ci-smoke`

- Synthetic next-byte corpus, not an instruction benchmark
- Randomly initialized **120,192-parameter** reference model
- Exactly **5 optimizer steps** completed
- Validation cross-entropy: **5.5382847 -> 4.8060408**
- Output checkpoint file and metrics JSONL were checked by the workflow
- No external teacher models, private weights, customer data, or paid cloud GPU

### Limits

Passing these unit tests does **not** demonstrate a capable assistant, generalization to unrelated language tasks, or the quality of private 1B/2B research weights. This report verifies only the **public reference source** committed to the public branch and tested in the linked workflow.

No external independent reproduction or full security audit has been completed. Any future contributor should run tests and examine source licensing and training-data provenance before reuse.
