# Deployment

## Host contract

The validated machine is an Intel Core Ultra 7 258V / Arc 140V Lunar Lake
system with approximately 32 GiB unified memory. The container does not ship
the host kernel, firmware, Intel compute driver, BIOS policy or power/thermal
configuration. Those must be compatible on every target host.

## Prepare

1. Install Docker Engine with the Compose v2 plugin.
2. Confirm that `/dev/dri/renderD*` exists.
3. Put the complete derived W4G32+MTP model on local storage.
4. Copy `.env.example` to `.env` and set `MODEL_DIR`.
5. Run `make doctor` and `./scripts/verify-model.sh`.

## Local build and run

```bash
make build
make up
make wait
make smoke
```

The service is published only on `127.0.0.1:8000` by default. Set an API key
and configure the host firewall before changing the bind address.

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

The image is only the runtime. A target host must also obtain or reconstruct
the separately locked 22.3 GB model and pass `scripts/verify-model.sh`.
Until a legally reviewed model distribution channel is published, transfer
the complete release model within the organization or follow the immutable
reconstruction recipe in `docs/model.md`; pulling the image alone cannot run
the service.

## Offline transfer

On the source machine run `make export-offline`. Transfer the `.tar.zst` and
its `.sha256` sidecar, then run `scripts/import-offline.sh IMAGE.tar.zst` on
the target. Transfer the model separately with a tool that preserves hard
links, or copy the complete logical directory and verify every file.

## Security boundary

The default Compose service maps `/dev/dri` plus its `by-path` device index,
mounts the exact model leaf
read-only, drops Linux capabilities except `DAC_OVERRIDE`, and enables
no-new-privileges. The one retained capability is needed by the validated
checkpoint because hard-linked source shards have mixed owners and mode 0600.
Prefer normalizing a redistributed checkpoint to read-only mode 0644, then
retest whether this capability can be removed. Do not expose the API publicly
without authentication.
