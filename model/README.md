# Model artifact

Model weights are deliberately not stored in this Git repository. The release
expects the derived checkpoint `Qwen3.6-35B-A3B-AWQ-CT-MTP-W4G32` to be
downloaded from an approved model store or reconstructed from its licensed
sources.

`model.lock.json` is the release integrity contract. It contains the exact
relative path, byte length, and SHA-256 for all 17 logical files in the
validated checkpoint (22,331,543,127 bytes total). It does not require the
files to retain their original hard-link inode relationships.

Verify a model directory before starting vLLM:

```bash
./scripts/verify-model.sh /absolute/path/to/Qwen3.6-35B-A3B-AWQ-CT-MTP-W4G32
```

To create a lock for a newly reconstructed or intentionally revised model:

```bash
python3 scripts/model-manifest.py generate \
  --model-dir /absolute/path/to/model \
  --output /tmp/model-lock.json
```

Do not replace the release lock with a generated lock until the revised model
has passed the same quality and performance gates. See `docs/model.md` for
provenance, derivation, permissions, and runtime compatibility details.
