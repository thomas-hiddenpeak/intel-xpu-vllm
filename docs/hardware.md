# Hardware and host compatibility

## Validated host

The release baseline was measured on this host class:

| Component | Validated value |
|---|---|
| CPU/platform | Intel Core Ultra 7 258V, Lunar Lake |
| Integrated GPU | Intel Graphics PCI `8086:64a0` (Arc 140V class) |
| Memory | 32 GiB unified system memory |
| Architecture | `linux/amd64` |
| OS | Ubuntu 24.04.4 LTS |
| Kernel | `6.17.0-29-generic` |
| Kernel GPU driver | `xe` |
| Intel compute runtime | `26.18.38308.1` |
| Level Zero loader | `libze1 1.17.44` |
| Swap during validation | 8 GiB |

This is an experimental client-GPU deployment. The dated Intel vLLM base image
is not a production-support statement for Lunar Lake.

## What the container does not carry

The image fixes vLLM, PyTorch XPU, oneAPI userspace components, patched Python
code, and XPU kernels. It does not carry the host kernel, `xe` driver, firmware,
BIOS, Intel Dynamic Tuning policy, memory configuration, or thermal/power
limits. Those remain part of the reproducibility contract and can materially
change throughput.

An equivalent target should provide:

- the same `8086:64a0` graphics device and `xe` driver, or a separately
  revalidated Intel XPU;
- at least 32 GiB RAM for the formal 35B 22.3 GB logical checkpoint and runtime
  working memory; 27B was also evaluated only on this 32 GiB host, so no lower
  memory minimum is claimed;
- a render node below `/dev/dri` accessible to the container runtime;
- compatible Level Zero/OpenCL userspace and host driver versions;
- adequate cooling and the same performance/power policy during comparison.

Swap is a recovery buffer, not a substitute for model capacity. Unexpected
swap growth during inference invalidates a performance comparison.

## Capture a target inventory

Run the read-only inventory helper before deployment:

```bash
./scripts/host-inventory.sh > host-inventory.txt
```

It records OS, kernel, CPU, memory, PCI graphics identity, DRM nodes, driver,
Intel userspace packages, compute tools, and container CLI version. It does not
contact the Docker daemon and omits hostname, network addresses, DMI serials,
and container state.

Compare the result with the validated table before attributing a difference to
vLLM. Preserve the inventory beside every acceptance result.

## Minimum preflight expectations

Before starting the service, require all of the following:

1. `lspci -nnk` shows the expected Intel GPU and `Kernel driver in use: xe`.
2. At least one `/dev/dri/renderD*` node exists and is accessible.
3. Level Zero or PyTorch XPU enumeration finds the device.
4. Available memory is sufficient and no unrelated model service owns the GPU.
5. For the formal 35B profile, the 17-file model lock verifies completely. A
   compatibility model requires its own pinned revision and hashes.

Performance comparisons should use the same AC power state, thermal settling,
BIOS/DTT policy, and background workload. A container image alone cannot make
two hosts performance-identical.
