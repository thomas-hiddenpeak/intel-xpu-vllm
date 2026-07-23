# Deployment

## Host contract

The validated machine is an Intel Core Ultra 7 258V / Arc 140V Lunar Lake
system with approximately 32 GiB unified memory. The container does not ship
the host kernel, firmware, Intel compute driver, BIOS policy or power/thermal
configuration. Those must be compatible on every target host.

## Prepare

1. Install Docker Engine with the Compose v2 plugin, plus `curl`, `jq`, and
   Python 3 for the repository helpers.
2. Confirm that `/dev/dri/renderD*` exists.
3. Choose a profile and put its complete model directory on local storage.
4. Copy `profiles/qwen35-w4g32-mtp2.env` (formal release baseline) or
   `profiles/qwen27-awq-mtp3.env` (engineering compatibility) to `.env`, then
   set `MODEL_DIR`.
5. Run `make doctor` and `./scripts/verify-model.sh` for either profile. The
   selected profile automatically chooses the formal 35B lock or the separate
   27B engineering lock.

## Local build and run

```bash
make build
make up
make wait
make smoke
```

The service is published only on `127.0.0.1:8000` by default. Set an API key
and configure the host firewall before changing the bind address.

The Compose wrapper exposes the image entrypoint's model, dtype, MTP depth,
context, batching, concurrency, and execution controls through `.env`. Defaults
remain the sealed 35B/MTP2 contract. The experimental 27B profile selects BF16,
MTP3, a 1,024-token service context, and single-sequence execution. It has a
separate engineering model lock, but is not covered by the final-image 27B
attestation or the 35B acceptance thresholds.

## Registry release

For a published build, replace `VLLM_IMAGE` with the immutable registry
reference recorded in the GitHub release manifest:

```text
ghcr.io/OWNER/intel-xpu-vllm@sha256:REGISTRY_DIGEST
```

Pull it before starting Compose; `make up` deliberately uses `--pull never` so
a benchmark cannot silently switch image identity:

```bash
make pull
make up
make wait
make smoke
```

`make pull` rejects tag-only references. Do not use `latest` for a benchmark
or production deployment.

The image is only the runtime. For the formal 35B profile, a target host must
also obtain or reconstruct the separately locked 22.3 GB model and pass
`scripts/verify-model.sh`. The 27B compatibility profile requires its complete
external checkpoint and an independently pinned revision/hash set; this
repository publishes only an engineering 27B model lock, not a formal release
attestation. Until a legally
reviewed model distribution channel exists, pulling the image alone cannot run
either service.

## Offline transfer

On the source machine run `make export-offline`. Transfer the `.tar.zst` and
its `.sha256` sidecar, then run `scripts/import-offline.sh IMAGE.tar.zst` on
the target. Transfer the model separately with a tool that preserves hard
links, or copy the complete logical directory and verify every file.

## Security boundary

The default Compose service maps `/dev/dri` plus its `by-path` device index,
mounts the exact model leaf read-only, drops Linux capabilities except
`DAC_OVERRIDE`, and enables no-new-privileges. The retained capability is proven
necessary for the formal 35B checkpoint because its hard-linked source shards
have mixed owners and mode 0600. The current wrapper conservatively retains it
for the 27B profile too, although the 27B files do not establish that need.
Prefer normalized read-only mode 0644 and remove the capability only after a
profile-specific negative/positive permission test. Do not expose the API
publicly without authentication.
