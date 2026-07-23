# Intel XPU vLLM — Qwen3.6 35B-A3B W4G32 + MTP2

这是当前 Intel Lunar Lake XPU 优化成果的精简发布仓库。Git 仓库保存可重建
源码、部署配置和验收合同；Docker/OCI Registry 交付运行镜像；约 21 GiB 的
模型权重单独管理，不进入 Git 或镜像。

## 已冻结的发布基线

- Qwen3.6-35B-A3B compressed-tensors W4A16 MoE
- W4G32 `lm_head`
- MTP speculative decoding，`num_speculative_tokens=2`
- eager、并发 1、512 token 上下文、stock N64 MoE kernel
- 固定 Intel XPU 基础镜像（内含 vLLM `0.21.1.dev17`）、vLLM XPU kernels 0.1.9
- `linux/amd64`，实验性 Lunar Lake 支持

RMSNorm、full-decode graph、N128/N256、small-M remap、MTP3/4 和并发 2
均未进入发布镜像，因为它们没有通过完整晋级门禁。

## 快速开始

```bash
cp .env.example .env
# 编辑 .env，只需先正确填写 MODEL_DIR
make doctor
./scripts/verify-model.sh
make build
make up
make wait
make smoke
```

完整 EvalScope 验收：

```bash
./scripts/setup-evalscope.sh
ACCEPTANCE_TOKENIZER_PATH=/absolute/readable/path/to/model make acceptance
```

停止服务会释放模型占用的 XPU/统一内存，无需重启宿主机：

```bash
make stop
```

## 发布模型

当前派生模型依赖本仓库中的定制 loader。不要用普通 vLLM 镜像加载，也不要
只复制新增的 `model-lm-head-w4g32.safetensors`；目标设备需要完整逻辑模型目录。
详见 [模型说明](docs/model.md)。

## 发布镜像

Git tag `v*` 只构建并推送私有 SHA 候选，产出 SBOM 与 provenance；它不会
自动成为正式版本。候选的精确 digest 必须先在 Intel XPU 实机完成验收并生成
绑定 digest 的 attestation，再由人工触发受保护的发布工作流进行同 digest
提升、签名和 release manifest 生成。部署必须使用 `@sha256:`，不能依赖
`latest`。公开发布前仍需确认 GitHub 归属、可见性以及模型和上游许可。

部署、硬件、性能和发布流程分别见：

- [部署说明](docs/deployment.md)
- [硬件合同](docs/hardware.md)
- [性能基线](docs/performance.md)
- [发布流程](docs/release.md)
- [安全边界](docs/security.md)

## 当前证据

本机封版镜像 ID 为
`sha256:8211504190c21a01cb60c6bd36edd3a95344b8b8fbf2457f13ae5cdc6782495e`。
最终三轮输出吞吐为 `28.6867 / 28.7686 / 28.7234 tok/s`，中位数
`28.7234 tok/s`，MTP 精确接受率均为 `71.02%`；ARC 15/20、C-Eval
13/19，API error、OOM 和容器重启均为 0。迁移硬门仍为三轮中位数至少
`25.47 tok/s`。详见[封版验证](evidence/v0.1.0_local_release_validation.json)。

## 许可证

仓库自身代码采用 MIT。基础镜像、上游补丁、工具和模型权重仍遵循各自许可；
模型权重不包含在本仓库中。本项目目前为实验性工程发布，不是 Intel 官方产品。
