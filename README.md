# Intel XPU vLLM Runtime for Qwen3.6

这是一个面向 Intel Lunar Lake XPU 的实验性 vLLM 运行时与可复现验收仓库。
镜像通过只读挂载加载外部模型，权重不进入 Git 或镜像。当前正式发布合同只
绑定 `Qwen3.6-35B-A3B-AWQ-CT-MTP-W4G32 + MTP2`。前代同栈镜像已对
`Qwen3.6-27B-AWQ-INT4 + MTP1～5` 完成既定小样本工程套件；当前封版镜像
提供相同配置入口和实验性 27B profile，但尚未完成最终 image ID 的精确复验。

> 状态：`linux/amd64`、单 Intel XPU、BF16、eager、并发 1、
> `--language-model-only`。已验证设备是 Intel Core Ultra 7 258V / Arc 140V；
> 本项目不是 Intel 官方产品，也不构成生产 SLA。

## 项目工作与可复用价值

在锁定的 Intel vLLM/XPU 基线中，Qwen3.6 的 compressed-tensors 低比特
MoE、GDN + MTP speculative decoding、派生量化输出头与可复现实机验收之间
存在多处衔接缺口。本项目把这些问题整理为一条覆盖模型准备、XPU 执行、评测
和发布的可重建、可验证、可迁移工程链路。

- **补齐 Intel XPU 的关键执行路径。** 项目为锁定的 vLLM 基线维护五个可审计
  的下游补丁，覆盖 GDN speculative state 传递、compressed-tensors W4A16
  MoE 路由与原生 INT4 expert backend、Qwen checkpoint 布局兼容，以及
  target/MTP 共享量化 `lm_head`。每个补丁都记录上游基线、验证方式和未来移除
  条件，详见[补丁来源与边界](docker/patches/PROVENANCE.md)。

- **把 35B 派生模型变成可验证的工程工件。** 在合法取得源权重后，仓库为
  正式 35B 路径提供 MTP 权重接入和 W4G32 `lm_head` 派生工具；源 checkpoint
  保持只读，工具检查 safetensors 结构、tensor shape、量化配置和来源哈希，
  最终再用完整文件清单、大小与 SHA-256 锁定逻辑模型。其他设备因此可以重建
  或核验这一 35B checkpoint，而不依赖本机绝对路径或 hard-link inode，详见
  [模型准备与完整性](docs/model.md)。

- **用分层门禁筛选优化，而不是只保留最快的一次。** 项目比较了 `lm_head`
  量化组大小、MTP 深度、MoE kernel tile、graph/eager、并发、RMSNorm 和
  small-M 等候选；只有同时满足吞吐、逐题质量、MTP counter、token 守恒和
  运行稳定性的组合才进入正式 profile。W4G32 最终晋级，而未通过或收益落在
  噪声内的候选被明确留在研究边界，详见[性能与晋级结果](docs/performance.md)和
  [W4G32 独立复核](evidence/g32_independent_validation.md)。前代同栈镜像上的
  27B MTP1～5 扫描还显示，draft 接受率与端到端吞吐并非单调关系，因此 profile
  需要按真实负载复测，详见
  [27B EvalScope 工程验证](evidence/qwen36_27b_mtp_evalscope.md)。

- **把简单测速升级为可复现验收。** EvalScope runner 固定 payload、预热、
  随机种子和输出长度，联合检查三轮中位数、逐题质量回退、精确 MTP counter、
  token 守恒和 API error，并生成完整性 manifest，供结果离线校验与重新分析；
  实机发布门禁再单独核对 OOM、设备 reset 与容器重启，详见
  [验收合同](acceptance/README.md)和[发布与复用流程](docs/release.md)。

- **把单机成果整理为可迁移的交付流程。** 仓库提供固定 digest 的构建配置、
  独立模型 profile 与 lock、主机体检、模型校验、smoke test、离线搬运和实机
  验收工具；候选镜像还可通过 SBOM、provenance、签名、外部 XPU attestation
  和 release manifest 完成可追溯提升与回滚，详见
  [发布与复用流程](docs/release.md)。

这些成果受锁定软件栈和已声明硬件合同约束，不代表补丁已经进入上游 vLLM，
也不构成所有 Intel XPU 的通用支持承诺。当前正式发布合同仍只绑定
35B-A3B/MTP2；27B 属于工程兼容路径，模型权重不随仓库或镜像分发。

## 能力总览

| 项目 | 35B-A3B 正式基线 | 27B 工程兼容路径（前代同栈证据） |
| --- | --- | --- |
| 模型 | `Qwen3.6-35B-A3B-AWQ-CT-MTP-W4G32`，MoE | `Qwen3.6-27B-AWQ-INT4`，dense text path |
| 量化 | compressed-tensors W4A16 MoE；共享 `lm_head` 为 W4G32 | compressed-tensors W4A16，4-bit asymmetric group-32 |
| MTP | `num_speculative_tokens=2` | 已评测 1～5；单轮方向性起点为 3，长生成可试 4 |
| 已测服务合同 | BF16、eager、TP=1、并发 1、512 token | BF16、eager、TP=1、并发 1、1024 token |
| 严格 256→64 | 三轮中位数 `28.7234 output tok/s` | MTP3 单轮 `7.5485 output tok/s` |
| 小质量门 | ARC 15/20、C-Eval 13/19 | 各档 ARC 20/20、GSM8K 20/20、C-Eval 15/19 |
| 证据等级 | 最终本机 image ID、模型 lock、profile 精确绑定的封版验收 | 同底座、同 XPU kernels 和同 MTP 栈的前代镜像既定小样本套件；最终 image ID 尚待低内存占用环境复验 |

表中性能和质量数字都不能用于比较 35B 与 27B 的模型优劣：模型结构、prompt、
上下文、profile、评测轮数和权重格式均不同。它们只说明各自固定合同在已验证
设备上的实测状态。

## 镜像包含什么

- 固定 Intel vLLM 基础镜像 digest，内含 vLLM `0.21.1.dev17` 和
  PyTorch XPU 2.11；
- vLLM XPU kernels `0.1.9`；
- OpenAI-compatible `/v1/models`、`/v1/chat/completions` 和
  `/v1/completions` 服务；
- Qwen3.5/Qwen3.6 GDN speculative state、MTP draft 执行和 metrics；
- compressed-tensors W4A16 路由、原生 XPU INT4 MoE expert 路径；
- 35B 派生 checkpoint、量化 `ParallelLMHead` 和 target/draft 共享 head
  所需的定制 loader；
- 可覆盖的模型路径、服务名、MTP 深度、上下文、并发、dtype 和执行模式；
- 默认仅绑定 `127.0.0.1`、只读模型挂载、健康检查，以及 drop-all 后保留
  `DAC_OVERRIDE` 的保守 capability 合同。

镜像不包含模型权重、宿主 Linux kernel、`xe` 驱动、固件、BIOS/DTT 策略，
也不能让不同硬件自动获得相同性能。

## 快速开始

### 35B-A3B 正式基线

```bash
cp profiles/qwen35-w4g32-mtp2.env .env
# 修改 .env 中的 MODEL_DIR
make doctor
./scripts/verify-model.sh
make build
make up
make wait
make smoke
```

这个 profile 受仓库内 17 文件、22.3 GB 的 `model/model.lock.json` 约束。
不要只复制新增的 `model-lm-head-w4g32.safetensors`；必须提供完整逻辑模型目录。

### 27B AWQ INT4 + MTP3（实验性兼容 profile）

```bash
cp profiles/qwen27-awq-mtp3.env .env
# 修改 .env 中的 MODEL_DIR
make doctor
./scripts/verify-model.sh
make build
make up
make wait
make smoke
```

27B profile 指向当前运行镜像，但最终 image ID 的 27B 精确复验仍待完成；
不要把下面的前代同栈成绩当作当前镜像 release attestation。profile 使用独立的
19 文件、20,467,236,018-byte 工程模型锁，不复用 35B lock，也不属于
`make acceptance` 的 35B 合同。

服务就绪后可调用 OpenAI-compatible API：

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.6-27b-awq-int4-mtp-3",
    "messages": [{"role": "user", "content": "只回答：Intel XPU 服务正常"}],
    "chat_template_kwargs": {"enable_thinking": false},
    "temperature": 0,
    "max_tokens": 48
  }'
```

停止容器即可释放模型占用的 XPU/统一内存，无需重启宿主机：

```bash
make stop
```

## 前代同栈镜像的 27B MTP 1～5 实测

EvalScope 1.9.0 严格性能协议为随机 token、256 输入/64 输出、
`ignore_eos=true`、并发 1、20 个正式请求和 2 个预热请求。每档均为 20/20
成功、0 API error：

| MTP | 输出吞吐 | 解码速度 | 平均延迟 | TTFT | Draft 接受率 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 6.5839 tok/s | 7.66 tok/s | 9.721 s | 1.495 s | 44.36% |
| 2 | 7.3346 tok/s | 8.63 tok/s | 8.726 s | **1.426 s** | 57.25% |
| **3** | **7.5485 tok/s** | **9.06 tok/s** | **8.478 s** | 1.525 s | 63.56% |
| 4 | 7.2840 tok/s | 8.71 tok/s | 8.786 s | 1.557 s | 66.37% |
| 5 | 6.5905 tok/s | 7.82 tok/s | 9.711 s | 1.657 s | **68.57%** |

接受率最高不等于吞吐最高。严格随机负载中 MTP3 最快；GSM8K 约 410-token
长生成中 MTP4 达到 `12.55 output tok/s`，优于 MTP3 的 `11.74 tok/s`。
单轮方向性起点是：通用单并发先试 MTP3，长生成尝试 MTP4，更看重 TTFT/KV
容量时选择 MTP2；MTP5 只应在真实高可预测流量验证后使用。每档只有一次服务
运行，执行顺序未随机化，也没有置信区间，接近的结果需要多轮交错复测。

27B 的 MTP1～5 在固定小样本上均得到 ARC-Challenge 前 20 题 20/20、
GSM8K 前 20 题 20/20、C-Eval `computer_network` 19 题 15/19。
这些是 0-shot、小样本、prompt-adapted 工程回归结果，不是完整排行榜分数。
协议、每档指标、镜像归因和限制见
[27B EvalScope 工程验证](evidence/qwen36_27b_mtp_evalscope.md)。

## 35B-A3B 封版证据

本机封版镜像 ID 为
`sha256:8211504190c21a01cb60c6bd36edd3a95344b8b8fbf2457f13ae5cdc6782495e`。
它是本机内容身份，不是可从 Registry 拉取的 digest。最终三轮输出吞吐为
`28.6867 / 28.7686 / 28.7234 tok/s`，中位数 `28.7234 tok/s`，
CV `0.1166%`；MTP 精确接受率均为 `71.02%`。ARC 15/20、C-Eval
13/19，API error、OOM 和容器重启均为 0。迁移硬门为三轮中位数至少
`25.47 tok/s`。详见
[封版验证](evidence/v0.1.0_local_release_validation.json)。

完整 35B EvalScope 验收：

```bash
./scripts/setup-evalscope.sh
ACCEPTANCE_TOKENIZER_PATH=/absolute/readable/path/to/35b-model make acceptance
```

## 兼容性与已知边界

- 已验证宿主为 Intel Core Ultra 7 258V / Arc 140V、32 GiB 统一内存、
  Ubuntu 24.04、`xe` 驱动；其他 Intel XPU 需要建立自己的基线。
- 当前仅验证单 XPU、TP=1、并发 1，以及 35B 的 512-token、27B 的
  1024-token 服务上下文；长上下文、并发吞吐和多卡不在声明范围内。
- 两个 profile 都使用 BF16。27B 的 FP16 工程测试曾产生连续异常字符，
  因此不要依据 checkpoint dtype 自动切换到 FP16。
- 当前只验证 `--language-model-only`。视觉输入和多模态 API 未验收。
- 不使用、也不声明支持 GGUF；仓库和镜像均不分发 GGUF 权重。
- 27B checkpoint 只有一个 MTP hidden layer；MTP2～5 是重复执行同一层，
  不是加载多个预测头。
- 27B 早期工程阶段 9 次冷启动中观察到 4 次 Xe device-lost/queue reset；
  成功的 EvalScope 运行期间没有 reset、OOM 或失败请求。此路径仍是实验性能力。
- RMSNorm、full-decode graph、N128/N256、small-M remap、35B MTP3/4 和
  并发 2 没有进入 **35B 正式 profile**。这不表示镜像二进制无法配置
  MTP3/4；27B 已明确评测这些深度。

## 发布与供应链状态

Git 仓库保存可重建源码、部署配置和验收合同；模型权重单独管理，不进入 Git
或镜像。代码仓库已经公开，但 GHCR 正式镜像仍受发布门禁控制：Git tag `v*`
只构建私有 SHA 候选；候选 digest 必须在 Intel XPU 实机完成绑定验收，随后由
受保护的手工工作流进行同 digest 提升、签名和 release manifest 生成。
部署必须使用 `@sha256:`，不能依赖 `latest`。

进一步文档：

- [部署说明](docs/deployment.md)
- [硬件合同](docs/hardware.md)
- [35B 模型与完整性](docs/model.md)
- [性能基线](docs/performance.md)
- [发布流程](docs/release.md)
- [安全边界](docs/security.md)

## 许可证

仓库自身代码和文档采用 MIT。对 Apache-2.0 vLLM 源码的下游补丁采用
Apache License 2.0。基础镜像、上游工具、模型权重和数据集仍遵循各自许可；
本仓库的许可证不授予模型再分发权利。
