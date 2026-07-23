# Contributing

Contributions should preserve the repository's central contract: a reproducible, digest-addressed Intel XPU vLLM image with separately verified model weights.

## Scope

The production path is the reviewed W4G32 + MTP=2 + eager + stock MoE tile + single-sequence configuration. Experimental graph, RMSNorm, alternate tile, remap, concurrency, or MTP-depth candidates must not silently alter that default. Keep experiments isolated until their semantic, stability, and performance gates pass.

Do not commit:

- model weights, GGUF, checkpoints or generated binary kernels;
- `.env`, API keys, access tokens, private keys or credential-bearing logs;
- user-specific absolute paths;
- raw business prompts, outputs, evaluation databases or large profiler traces;
- generated caches and virtual environments.

## Development workflow

1. Create a focused branch from current `main`.
2. Make the smallest coherent change and update its tests and documentation.
3. Run the same static checks as CI.
4. For image or runtime changes, build an isolated candidate and record its exact digest. Do not retag an untested local image as a release.
5. Submit a PR explaining the motivation, provenance, safety boundary, tests and rollback.

Useful local checks:

```bash
python3 -m compileall -q tools docker/tests release
python3 release/validate_manifest.py
python3 tools/derive-mtp-checkpoint.py --help
python3 tools/derive-quantized-lm-head.py --help
git diff --check
```

When available locally, also run Ruff, ShellCheck, yamllint and hadolint as configured in `.github/workflows/ci.yml`.

## Patch requirements

Every vendored patch must document:

- upstream repository, PR/issue/commit and license provenance;
- exact upstream base to which it applies;
- why the change is still needed;
- an apply check and a focused semantic/static test;
- removal criteria once the fix is available in the pinned upstream image.

Avoid Docker build steps that depend on an unrecorded local image, an unpinned branch, a mutable download, or a Git object that only happens to exist inside a base image. External wheels and archives require fixed URLs/revisions and SHA256 verification.

## Model tooling requirements

Derivation tools must treat source checkpoints as read-only, reject ambiguous or unexpected tensor layouts, write atomically where practical, and emit provenance. Changes to quantization, MTP mapping, safetensors indexes or ignored weight rules require positive and negative fixtures. Never assume hard links will survive an arbitrary copy; model distribution is defined by the logical file set and `model/model.lock.json`.

## Performance and correctness changes

A throughput improvement is not sufficient by itself. A promotion PR must state:

- exact image digest, model lock and profile hash;
- hardware/driver/power state;
- frozen workload and framework version;
- cold-start repetitions and variance;
- output-token conservation and MTP counters;
- per-item quality deltas, including correct-to-wrong cases;
- OOM, restart, device-reset and API-error status;
- expected gain, regression limits and rollback digest.

Results from a different power state, workload, context length, concurrency or model are supporting evidence only and must not be merged into the incumbent headline number.

## Pull request checklist

- [ ] No secrets, weights, absolute user paths or large generated artifacts are included.
- [ ] Base images, downloads and dependencies are pinned and attributable.
- [ ] Static/unit tests cover the changed behavior and negative paths.
- [ ] User-facing configuration and security implications are documented.
- [ ] Runtime changes include exact-digest XPU evidence or are explicitly marked non-promotable.
- [ ] The change has a clear rollback path.

By contributing, you agree that your contribution is provided under the repository's license and that you have the right to submit any vendored code or patch.
