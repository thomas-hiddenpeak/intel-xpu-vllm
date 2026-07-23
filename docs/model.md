# 35B release model preparation and integrity

This page defines the formal v0.1.0 35B model contract. The runtime can also
load the separately evaluated `Qwen3.6-27B-AWQ-INT4` checkpoint through
`profiles/qwen27-awq-mtp3.env`, but that compatibility path does not reuse this
17-file lock, derivation recipe, or release attestation. See
`evidence/qwen36_27b_mtp_evalscope.md` for its evidence boundary.

The 27B profile instead uses
`model/qwen36-27b-awq-int4.engineering.lock.json`: a complete 19-file SHA-256
identity for the locally evaluated checkpoint. It improves reproducibility but
does not promote the 27B path to a formal image/model acceptance contract.

## Release model

The validated checkpoint is
`Qwen3.6-35B-A3B-AWQ-CT-MTP-W4G32`. It is a derived, non-GGUF checkpoint with:

- a compressed-tensors W4A16 group-128 target body and native XPU MoE path;
- one BF16 MTP layer, excluded from target quantization by `re:^mtp\.`;
- a W4A16 symmetric group-32 `ParallelLMHead` with BF16 scales;
- one quantized `lm_head` shared by the target and MTP draft models.

The logical checkpoint contains 17 files and 22,331,543,127 bytes. The weights
are not bundled with either Git or the runtime image.

## Runtime coupling

This model must be used with the release's patched image. Its original
`model.safetensors` still physically contains the superseded BF16
`lm_head.weight`, although the derived index maps only the packed W4 tensors.
The runtime therefore needs both of these guards:

1. pass the compressed-tensors quantization config to the target and MTP
   `ParallelLMHead` constructors;
2. ignore the stale physical `lm_head.weight` only when it is unexpected.

A stock vLLM image does not satisfy this checkpoint contract.

## Integrity check

After obtaining the model, run the full release lock verification:

```bash
./scripts/verify-model.sh /absolute/path/to/Qwen3.6-35B-A3B-AWQ-CT-MTP-W4G32
```

Success must report 17 files, 22,331,543,127 bytes, and 17 checked hashes.
Verification streams the two large shards and can take some time. Missing,
extra, unreadable, size-mismatched, symlinked, or hash-mismatched files fail
closed.

The manifest tool also supports generating a lock for a reconstructed model:

```bash
python3 scripts/model-manifest.py generate \
  --model-dir /absolute/path/to/reconstructed-model \
  --output /tmp/reconstructed-model-lock.json

python3 scripts/model-manifest.py verify \
  --model-dir /absolute/path/to/reconstructed-model \
  --manifest /tmp/reconstructed-model-lock.json
```

`--size-only` creates an explicitly incomplete manifest. Strict verification
rejects such a manifest unless `--allow-incomplete` is supplied. That override
is suitable only for diagnosis, never for a release or deployment gate.

## Reconstruct the locked model

The release lock uses base checkpoint revision
`f9d2d0e69a095bbea6551baa6c41e25074201774`. The following recipe avoids
machine-specific paths in provenance and produces the two non-destructive
derivation stages. The output directories must not already exist.

```bash
export MODEL_ROOT=/srv/models/intel-xpu-vllm-v0.1.0
export BASE_MODEL="${MODEL_ROOT}/Qwen3.6-35B-A3B-AWQ-CT"
export MTP_MODEL="${MODEL_ROOT}/Qwen3.6-35B-A3B-AWQ-CT-MTP-BF16"
export RELEASE_MODEL="${MODEL_ROOT}/Qwen3.6-35B-A3B-AWQ-CT-MTP-W4G32-v0.1.0"
export BASE_REVISION=f9d2d0e69a095bbea6551baa6c41e25074201774
export MTP_SHA256=68b2cabe2ff84bf3ba0fde0af082795e175a7ab427cb78e3b53df96e1d4dc929

mkdir -p "${MODEL_ROOT}"
hf download mattbucci/Qwen3.6-35B-A3B-AWQ-CT \
  --revision "${BASE_REVISION}" --local-dir "${BASE_MODEL}"
curl --fail --location --retry 5 \
  --output "${MODEL_ROOT}/mtp.safetensors" \
  https://modelscope.cn/models/RedHatAI/Qwen3.6-35B-A3B-NVFP4/resolve/master/model_mtp.safetensors
printf '%s  %s\n' "${MTP_SHA256}" "${MODEL_ROOT}/mtp.safetensors" \
  | sha256sum --check --strict

python3 tools/derive-mtp-checkpoint.py \
  --source "${BASE_MODEL}" \
  --mtp "${MODEL_ROOT}/mtp.safetensors" \
  --output "${MTP_MODEL}" \
  --expected-sha256 "${MTP_SHA256}" \
  --source-id "mattbucci/Qwen3.6-35B-A3B-AWQ-CT@${BASE_REVISION}" \
  --source-url \
    https://modelscope.cn/models/RedHatAI/Qwen3.6-35B-A3B-NVFP4/resolve/master/model_mtp.safetensors

sudo docker run --rm --entrypoint bash \
  --volume "${PWD}:/workspace:ro" \
  --volume "${MODEL_ROOT}:/models" \
  "${VLLM_IMAGE}" -lc \
  'source /opt/intel/oneapi/setvars.sh --force >/dev/null &&
   python3 /workspace/tools/derive-quantized-lm-head.py \
     /models/Qwen3.6-35B-A3B-AWQ-CT-MTP-BF16 \
     /models/Qwen3.6-35B-A3B-AWQ-CT-MTP-W4G32-v0.1.0 \
     --group-size 32 --acknowledge-unindexed-source-tensor'

./scripts/verify-model.sh "${RELEASE_MODEL}"
```

The final verification is the authority: do not deploy an output that does
not match all 17 hashes in `model/model.lock.json`. The two stages are:

1. `tools/derive-mtp-checkpoint.py` attaches the standalone BF16 MTP head to
   the immutable base revision.
2. `tools/derive-quantized-lm-head.py --group-size 32` replaces the indexed
   BF16 output head with packed W4 weights and BF16 scales.

The standalone MTP source used by the validated model was:

```text
https://modelscope.cn/models/RedHatAI/Qwen3.6-35B-A3B-NVFP4/resolve/master/model_mtp.safetensors
SHA-256: 68b2cabe2ff84bf3ba0fde0af082795e175a7ab427cb78e3b53df96e1d4dc929
Size: 1,689,283,656 bytes
```

Only the standalone BF16 MTP file was used from that repository; the NVFP4
target model was not used. Before redistributing any model files, independently
review the licenses and terms of the base checkpoint, Qwen model, and MTP
source. This repository's code license does not grant model redistribution
rights.

## Hard links and permissions

The development machine used hard links to avoid duplicating the large source
shards. Hard-link inode identity is a storage optimization, not a runtime
requirement; a copied or model-hub version is valid when all 17 locked files
match by size and SHA-256.

Do not edit any shared safetensors file in place. If reconstructing locally,
write to a new directory and retain the source checkpoint as rollback.

The model directory must be traversable and every locked file readable by the
container process and by the host-side EvalScope tokenizer. Prefer a dedicated
model group and group-readable files, for example `g+rX`, rather than
root-owned `0700/0600` files or world-writable permissions. Mount only the
exact model directory read-only into the serving container.
