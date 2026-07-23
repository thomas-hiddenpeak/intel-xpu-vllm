# 发布与复用流程

本仓库采用“GitHub 维护源码、GHCR 分发运行镜像、模型仓库或本地目录分发权重”的三层结构。模型权重不进入 Git 历史，也不打包进容器镜像。

## 发布物

每个正式版本由以下不可变标识共同定义：

- Git tag 和完整 commit SHA；
- `ghcr.io/<owner>/<repository>@sha256:<digest>`；
- `profiles/qwen35-w4g32-mtp2.env` 的 SHA256；
- `model/model.lock.json` 的 SHA256；
- Intel 基础镜像 digest、生产 Dockerfile 和全部 patch 的 SHA256；
- GitHub build provenance、OCI SBOM、Sigstore keyless 签名；
- 与该候选 digest 和 Git commit 绑定的外部 XPU acceptance attestation；
- `release-manifest.json` 及其 `SHA256SUMS`。

镜像 tag 便于阅读，digest 才是部署和回滚时的身份。文档、Compose 和故障报告应优先记录 digest，不依赖 `latest`。

## 仓库初始化设置

在第一次发布前，由仓库管理员完成：

1. 在 GitHub Actions 设置中允许工作流读取仓库并写入 Packages；工作流只使用自动生成的 `GITHUB_TOKEN`，不需要长期 GHCR 密钥。
2. 创建名为 `ghcr-release` 的 Environment，配置 required reviewer。reviewer 只应在候选 digest 已于同配置 Intel XPU 设备通过验收后批准。
3. 创建 Actions repository variable `GHCR_RELEASE_ENABLED=true`；缺少该显式开关时手工发布工作流会失败。
4. 保护 `main` 和 `v*` tag，要求 CI 通过，并限制谁可以创建 release tag。
5. 启用 GitHub Private Vulnerability Reporting、Dependabot 和 secret scanning。
6. 根据基础镜像、补丁和模型许可证决定仓库及 GHCR package 的 public/private 可见性；完成法律审查前保持 GHCR package 私有。

`publish.yml` 中的镜像 owner 直接取自 `github.repository_owner`，随后转为 GHCR 要求的小写形式；仓库改名或转移 owner 后无需手工修改镜像地址。

## 版本规则

允许两种 tag：

- 候选：`vMAJOR.MINOR.PATCH-rc.N`，例如 `v0.1.0-rc.1`；
- 正式：`vMAJOR.MINOR.PATCH`，例如 `v0.1.0`。

仓库版本描述本仓库的镜像、补丁、启动合同和模型派生合同，不冒充上游 vLLM 版本。上游组件版本单独记录在 `release/components.json`。

以下变化至少提升 minor 版本：运行参数默认值、量化或 MTP 语义、模型 lock、硬件合同、基础镜像或关键 patch。安全修复和不改变合同的维护修改可提升 patch 版本。

## 发布门禁

发布前必须确认：

- `docker/Dockerfile` 的基础镜像使用 `@sha256:` 固定；tag-only 基础镜像会被 manifest 生成器拒绝；
- 正式 profile 不包含本机绝对路径、密钥或用户专属值；
- 模型 lock 包含完整逻辑模型目录的路径、大小和 SHA256；
- 生产镜像不含 GGUF、模型 shard、私钥、`.env` 或原始 profiling 数据；
- CI 的 Python、Shell、JSON、workflow 和 Dockerfile 静态检查通过；
- 同一候选 digest 已完成容器内模型可读检查、XPU probe、启动、smoke、MTP counter、质量和性能验收；
- 测试中没有 OOM、device reset、API error 或容器意外重启。

GitHub-hosted runner 没有目标 Intel XPU，因此它只能构建和做静态检查，不能替代实机验收。

## 候选构建、实机证明与正式提升

创建并推送签名 tag：

```bash
git tag -s v0.1.0-rc.1 -m "Intel XPU vLLM v0.1.0-rc.1"
git push origin v0.1.0-rc.1
```

tag 只触发 `.github/workflows/candidate.yml`：

1. 复跑可复用 CI，核对 tag、根 `VERSION` 和 profile 版本。
2. 只构建一次并推送 `sha-<full-git-sha>` 私有候选；summary 给出精确的 `image@sha256:...`。
3. GitHub runner 生成 SBOM 和 build provenance，但不声称通过 XPU 验收，也不创建版本 tag 或 GitHub Release。

测试者按候选 digest 拉取镜像，在 Intel XPU 主机完成完整验收，然后生成证明：

```bash
python release/generate_acceptance_attestation.py \
  --root . \
  --acceptance-summary acceptance-results/CANDIDATE/acceptance-summary.json \
  --result-manifest acceptance-results/CANDIDATE/result-manifest.sha256 \
  --image ghcr.io/OWNER/REPOSITORY \
  --digest sha256:CANDIDATE_DIGEST \
  --commit FULL_TAGGED_COMMIT_SHA \
  --profile profiles/qwen35-w4g32-mtp2.env \
  --model-lock model/model.lock.json \
  --output /tmp/external-xpu-attestation.json

sha256sum /tmp/external-xpu-attestation.json
```

生成器会重新核对 PASS summary、75 项结果 manifest、每个结果文件、profile
和模型锁，并把它们绑定到候选 digest 与 Git commit。将该 JSON 放到工作流可读
的 HTTPS 地址后，人工触发 `Publish tested GHCR digest`，填写 tag、digest、
attestation URL、attestation SHA256，并输入 `PROMOTE`。

手工工作流会先验证 SHA 候选与 tag commit、下载并核对 attestation，再进入
`ghcr-release` Environment 等待 required reviewer。批准后才会：

1. 对同一个候选 digest 增加版本 tag，不重新构建；
2. 使用 GitHub OIDC 进行 Sigstore 签名；
3. 生成绑定 attestation 的 release manifest 和 basename-only `SHA256SUMS`；
4. 创建 GitHub Release 并附上三份元数据文件。

每个 tag 都有自己的候选 digest。即使 RC 已通过，正式 tag 触发的新候选也必须按其实际 digest 再验收；不得把“源码看起来相同”当成镜像身份相同。

如果验收失败，不触发手工发布，保留 SHA 候选供取证，不创建版本镜像 tag，也不要删除或复用 Git tag 来掩盖失败。修复后递增 RC 编号。

## 实机验收交接

在审核 Environment 前，测试者应保存至少以下信息：

- 候选的 GHCR digest、Git SHA 和模型 lock SHA；
- GPU PCI ID、CPU、内存、BIOS/固件、Linux kernel 和 Intel compute runtime 版本；
- 容器内 PyTorch、vLLM、XPU kernels 和 compressed-tensors 版本；
- 两次独立冷启动状态；
- 固定 EvalScope 协议的成功率、质量分数、吞吐中位数与离散度；
- MTP draft、accepted token 和 acceptance counter；
- 容器 restart count、OOMKilled、Xe reset 和 API error 检查。

基线证据位于 `evidence/`。它说明当前配置曾经达到的结果，不能自动证明新 digest 已通过。外部 attestation 提供机器可核对的 digest/commit/结果绑定；Environment 批准记录提供人工审核边界。两者缺一不可。

## 使用与回滚

使用者应从 GitHub Release 的 manifest 复制不可变引用：

```bash
docker pull ghcr.io/<owner>/<repository>@sha256:<digest>
```

版本 tag 只用于发现：

```bash
docker pull ghcr.io/<owner>/<repository>:v0.1.0
```

部署前应核对 tag 解析得到的 digest 与 release manifest 一致。回滚时直接把部署配置恢复为上一份已验收 manifest 中的 digest 和模型 lock；镜像回滚不能替代模型、profile 或宿主机驱动的同步回滚。

离线设备可以在联网机器按 digest 拉取并使用 `docker save` 导出，再对导出文件生成 SHA256。离线传输只是 GHCR 的副本，不应创建新的“内部 latest”身份。

## 发布后检查

发布完成后确认：

- GHCR 版本 tag 和 SHA tag 解析到相同 digest；
- GitHub Release 包含 `release-manifest.json` 与 `SHA256SUMS`；
- GitHub Release 同时包含 `external-xpu-attestation.json`，且三者能在下载目录直接用 `sha256sum -c SHA256SUMS` 校验；
- `cosign verify` 能验证目标 digest；
- Compose/README 中没有被改写为 tag-only 引用；
- package 可见性和模型下载说明与许可证决策一致。

已经发布的 tag、manifest 和证据应视为不可变。发现错误时发布新版本，并在旧 GitHub Release 中添加明确的弃用说明，不覆盖历史文件。
