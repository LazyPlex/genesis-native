# Public reference validation

Last reviewed: 25 December 2026.

## Last recorded verified run

- Date: 25 December 2026 IST
- Base commit: `23ad233d` plus this documentation update (no source or test
  changes)
- Environment: local Linux, Python 3.12, CPU PyTorch 2.16
- Result: 7 unit tests passed (tokenizer round-trip, causal attention, small
  training update, generation, data split/deduplication, exact CPU resume),
  plus a 5-step synthetic CPU smoke training run that produced a checkpoint
  and metrics file (final step 5, synthetic next-byte prediction only).

Earlier recorded run: 2026-12-12 UTC on a GitHub-hosted Ubuntu runner,
Python 3.11, CPU PyTorch, same 7 tests and 5-step smoke run.

## Current verification state

- CI is configured under `.github/workflows/` to run the test suite and the
  synthetic smoke run. A configured workflow is not a passing result; only an
  actual completed run on the Actions tab counts as CI evidence.

## Limits

Passing these unit tests does not demonstrate a capable assistant,
generalisation to unrelated language tasks, or the quality of any private
research weights. Certification of the flagship research stands at 0/20 with
nothing promoted, and coherent generation remains the binding failure; see
[STATUS.md](STATUS.md). No external independent reproduction or full security
audit has been completed.
