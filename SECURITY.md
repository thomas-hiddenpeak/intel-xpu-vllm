# Security Policy

## Supported versions

Security fixes are provided for the latest non-prerelease version. Release candidates and older releases may be used for investigation but are not guaranteed to receive fixes.

This project packages an experimental Intel XPU inference stack. Support covers the repository's Docker build, patches, deployment files, release tooling, and documentation. Upstream vLLM, PyTorch, Intel drivers, Docker, model weights, and datasets retain their own security and disclosure processes.

## Reporting a vulnerability

Please use GitHub Private Vulnerability Reporting for this repository. Do not open a public issue for a suspected vulnerability and do not attach credentials, private model files, production prompts, or exploit data to a public discussion.

Include, where possible:

- affected Git tag, full Git commit, and image digest;
- host OS/kernel and Intel driver versions;
- whether the issue reproduces without model or user data;
- minimal reproduction steps and impact;
- any temporary mitigation already tested.

Maintainers will acknowledge a complete report as capacity allows, coordinate validation, and publish a new immutable release if a repository change is required. No fixed response or remediation deadline is promised.

## Handling secrets

If a token or private key has been exposed, revoke it immediately before reporting. Removing it from the latest commit does not remove it from Git history, caches, package layers, workflow logs, or forks.

Operational hardening guidance is maintained in [docs/security.md](docs/security.md).
