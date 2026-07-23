# Downstream patch provenance

All five files in this directory are project-authored downstream modifications
to [vLLM](https://github.com/vllm-project/vllm), applied to upstream commit
`0a4756bb5f3a11ca85655082284e52d69a8376ff` as shipped by the pinned Intel
base image. No upstream PR or merge is claimed for these local changes.

Because the patches modify Apache-2.0-licensed vLLM source, the patches are
distributed under Apache License 2.0, reproduced in
`LICENSE.apache-2.0.txt`. The repository-root MIT license applies to the
project's independent code and documentation; it does not replace upstream
licenses.

| Patch | Local purpose | Validation | Removal criterion |
| --- | --- | --- | --- |
| `vllm-xpu-gdn-spec-state.patch` | Pass speculative-decoding GDN metadata through the XPU operator used with XPU kernels 0.1.9. | Clean `git apply`, Python compile, exact MTP counters and end-to-end XPU acceptance. | Remove after the pinned upstream vLLM/XPU stack supports the same GDN speculative-state contract. |
| `xpu-compressed-tensors-wna16-moe.patch` | Route compressed-tensors W4A16 MoE layers to WNA16 on XPU. | Clean `git apply`, Python compile, loader-path log assertion and end-to-end XPU acceptance. | Remove after upstream routes this quantization scheme correctly on XPU. |
| `xpu-compressed-tensors-wna16-moe-native.patch` | Add the native XPU INT4 expert backend for W4A16 MoE. | Clean `git apply`, Python compile, native-backend log assertion and performance/quality gates. | Remove after equivalent native INT4 expert support is present in the pinned upstream release. |
| `qwen3_5-ct-checkpoint-compat.patch` | Load the packed scalar shared-expert gate and map the derived Qwen3.5 checkpoint safely. | Clean `git apply`, Python compile, strict model lock, successful full model load and quality gates. | Remove after upstream supports this compressed-tensors checkpoint layout without the compatibility loader. |
| `qwen3_5-quantized-lm-head.patch` | Apply the quantization config to target/MTP `ParallelLMHead` and ignore only the superseded unindexed BF16 head. | Focused `check_quantized_lm_head_patch.py`, clean load, target/draft weight-sharing logs and full acceptance. | Remove after upstream supports the derived quantized head and stale-tensor guard. |

The exact patch bytes are also recorded by every generated release manifest.
Any rebase to a different vLLM commit requires a new image version and full
Intel XPU acceptance; a successful textual apply alone is insufficient.
