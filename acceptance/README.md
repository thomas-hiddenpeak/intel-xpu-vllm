# Release acceptance

This module verifies an already-running W4G32 + MTP2 OpenAI-compatible service.
It never starts, stops, or inspects a container or accelerator.

## Contract

- ModelScope EvalScope is pinned to `1.9.0`.
- Performance uses three identical runs, each with two warmups followed by 20
  formal requests at parallelism 1, exactly 256 input tokens and 64 output
  tokens, seed 42, temperature 0, streaming, and `ignore_eos=true`.
- MTP activation is proven from isolated Prometheus counter deltas. EvalScope's
  approximate speculative acceptance field is not used as the MTP gate.
- Quality uses ARC-Challenge items 0–19 and all 19 `computer_network` C-Eval
  items. Candidate items are aligned to the versioned golden by index, sample
  ID, target, and non-assistant prompt SHA-256. A golden-correct item becoming
  wrong is a hard failure; generated-text byte equality is not a quality gate.

The fixed quality set is a small deployment canary, not a full benchmark or a
production-quality claim.

## Offline validation

```bash
scripts/acceptance.sh validate
```

This validates both JSON contracts and runs deterministic positive and negative
self-tests. It does not contact a service.

## Run against an existing service

```bash
scripts/setup-evalscope.sh

scripts/acceptance.sh run \
  --base-url http://127.0.0.1:8000 \
  --model qwen3.6-35b-a3b-awq-ct-mtp-2 \
  --tokenizer-path /absolute/path/to/readable/tokenizer \
  --output-root /absolute/path/to/new-acceptance-result
```

The evidence runner intentionally rejects authenticated endpoints because
EvalScope 1.9.0 persists its API key in `benchmark_args.json`. Run this canary
against a trusted local unauthenticated endpoint; authentication can remain
enabled on the separately exposed production interface.

The runner refuses to overwrite its result root. It preserves EvalScope DBs,
arguments and summaries, three pairs of Prometheus snapshots, quality reports,
logs, and a non-secret run configuration. `acceptance-summary.json` is written
last as the machine-readable commit marker. `result-manifest.sha256` covers the
preceding evidence files.

## Reanalyze saved evidence

```bash
scripts/acceptance.sh analyze \
  --output-root /absolute/path/to/acceptance-result
```

The analyzer exits zero only when endpoint identity, all three performance and
MTP windows, aggregate performance thresholds, and both quality datasets pass.
