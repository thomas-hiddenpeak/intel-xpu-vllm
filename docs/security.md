# 部署安全说明

## 信任边界

容器固定的是 vLLM、PyTorch XPU、XPU kernels 和仓库 patch。它不会固定或隔离宿主机的 Linux kernel、Intel GPU 驱动、固件、BIOS、电源/散热策略以及 Docker daemon。模型文件同样来自容器之外。

Docker daemon 权限等价于宿主机 root 权限。只有受信任的管理员可以构建、加载镜像或修改 Compose、模型目录和 Environment 审批。

## 最小权限部署

默认部署应：

- 只映射 `/dev/dri`，不使用 `--privileged`；
- 只读挂载具体模型叶目录，而不是整个用户目录或模型仓库根目录；
- 使用私有 IPC 和 bridge network；
- 容器内监听 `0.0.0.0`，但宿主机端口仅发布到 `127.0.0.1`；
- `cap_drop: [ALL]` 后加回 `DAC_OVERRIDE` 并启用 `no-new-privileges`；该 capability 只在 35B 混合属主 checkpoint 上证明为必要，当前 Compose 对 27B 也保守保留；
- 把缓存和临时目录放入明确的 volume/tmpfs；
- 设置健康检查、停止宽限期和资源监控。

35B 派生模型目录包含混合属主的 `0600` hard-link shard。实机最小权限探测确认：只使用 `cap_drop: [ALL]` 时容器无法读取完整模型；唯一加回 `DAC_OVERRIDE` 后，17 个 lock 文件全部可读且 XPU probe 通过。因此 35B 当前发布合同是 **drop all + add only DAC_OVERRIDE**，不是零 capability，也不需要 `privileged`。这不是所有兼容模型的固有需求；27B 文件当前不需要借此绕过 `0600`，但 Compose 尚未拆分 profile-specific capability。只有完成对应负向与正向探测后，才能为该 profile 移除它。

只有在同一候选 digest 的 XPU 实测证明必要时，才逐项放宽其他限制。不得为了绕过模型目录权限问题而启用 `privileged`，也不得无依据增加 `SYS_ADMIN` 等宽泛 capability。

模型目录的所有父目录必须允许容器身份遍历，config、index 和每个 shard 必须在所选 profile 的 capability 合同下可读。35B 上线前应从实际镜像内部执行 17 个 lock 文件的只读打开测试以及“移除 `DAC_OVERRIDE` 应被 `0600` shard 拒绝”的负向检查，防止 Compose 权限悄然扩大。模型挂载保持 `:ro`，派生过程使用独立、显式可写的工作目录。

## 网络和鉴权

服务默认只允许本机访问。需要局域网或反向代理访问时：

1. 设置高强度 API key；
2. 使用 TLS 终止和主机防火墙；
3. 限制源地址、请求体大小、并发和速率；
4. 不向不受信任用户暴露 metrics、debug、profiler 或容器管理接口。

LLM API key 不提供租户隔离、提示词安全或输出可信保证。面向不受信任输入时仍需业务层鉴权、配额、审计、内容策略和超时。

## 密钥

- 不提交 `.env`、HF/ModelScope token、GHCR token、API key、私钥或包含它们的日志。
- 本机 secret 文件权限使用 `0600`；生产环境优先使用 secret manager。
- 不把 secret 写入 Dockerfile `ARG`、镜像 layer、Compose command 或 GitHub Actions 输出。
- 工作流使用最小权限 `GITHUB_TOKEN` 和 GitHub OIDC，不保存长期 cosign 私钥。

如果 secret 曾进入 Git 历史或工作流日志，应立即吊销并轮换；仅删除最新文件不够。

## 供应链验证

部署时使用 GitHub Release manifest 中的 digest，并验证 Sigstore 身份：

```bash
cosign verify \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com \
  --certificate-identity-regexp \
  '^https://github\.com/[^/]+/[^/]+/\.github/workflows/publish\.yml@refs/tags/v' \
  ghcr.io/<owner>/<repository>@sha256:<digest>
```

同时核对：

- manifest 的 Git commit、Dockerfile/patch/profile/model-lock SHA；
- OCI provenance 和 SBOM；
- 基础 Intel 镜像 digest；
- 模型文件的完整 SHA256，而不只是目录名或 tag。

GHCR digest 只证明镜像内容身份，不证明模型或宿主机驱动身份。模型 lock 与主机清单必须单独校验。

## GitHub Actions 与自托管 XPU runner

公开仓库的自托管 runner 不得执行来自 fork 的任意 PR。XPU runner 仅用于受保护分支、手工批准的 workflow 或 release environment；不要把长期云凭证放在 runner 上。每次任务后清理容器、临时模型写目录和工作区 secret。

第三方 Actions 应限制在必要范围，并由 Dependabot 维护。更高保证场景可把 action tag 固定到审核过的完整 commit SHA。

## 模型与数据

容器镜像不分发模型。发布或镜像模型前必须独立审查模型、MTP 增量权重、tokenizer 和数据集许可证。模型输入、输出和评测 DB 可能包含敏感信息；默认不上传原始业务请求或 profiler trace。

派生模型使用硬链接时，对任一共享 shard 的原地修改会影响所有链接。派生工具应只读打开源目录、向新目录写入，并在发布前重新计算完整模型 lock。

## 运行时更新

定期更新宿主机 kernel、Intel compute runtime、Docker 和基础镜像，但任何变更都可能改变正确性或性能。先在隔离设备按完整验收协议验证，再更新生产 digest。不得在已发布容器内用交互式 `pip install` 或手工 patch 制造不可追踪状态。

安全问题的报告方式见仓库根目录的 `SECURITY.md`。
