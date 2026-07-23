# W4G32 候选独立验证报告

复核时间：2026-07-19（Asia/Shanghai）。复核对象为 `Qwen3.6-35B-A3B-AWQ-CT-MTP-W4G32`、MTP=2、eager、并发 1。全程只读：没有发送推理请求、没有启动或重启服务；只读取模型文件、Docker 配置/日志和已保存的 EvalScope/Prometheus 产物。

## 总体判断

**候选晋级结论：通过本轮工程筛选。证据包状态：Ready to share with stated scope。**

- 性能门禁通过：与 Stage6 完全相同的 EvalScope 参数和逐字节一致的 20 条正式 payload 下，输出吞吐由 `17.148` 提高到 `31.8454 tok/s`，相对提升 `85.7091%`；由 TPOT 换算的解码速率由约 `19.9800` 提高到 `40.7997 tok/s`，相对提升 `104.2024%`。
- 已执行的小样本质量门禁通过：ARC 从 `14/20` 到 `15/20`，C-Eval computer_network 保持 `13/19`；两组共 39 题没有 API error，也没有 correct→wrong。
- 原始 runner 曾把 Stage6 的尾部截断数 `19` 硬编码到 G32 summary；现已由保存的 SSE usage 与 Prometheus counter 离线重建，G32 正确值为 `12`，并加入动态守恒断言与 G32/Stage6 fixture。修复过程没有发送新请求。
- “target 与 draft 都量化”只能用于共享的 `lm_head`。主 target 的 MoE 是 native XPU W4A16；MTP draft body 由配置明确排除量化，日志也明确显示 `XPU Unquantized MoE backend`，随后共享 target 的量化 `lm_head`。不能表述为整个 draft 模型都已 W4 量化。

关键复核数值另存于 `g32_independent_validation_metrics.csv`。

## 1. 权重、索引和派生清单

### 1.1 配置语义

`config.json` 中：

- 主量化组 `group_0` 是 W4、group size 128，target 为 `Linear`。
- `lm_head_group` 是 W4、group size 32、symmetric、group strategy，target 精确为 `ParallelLMHead`。
- `ignore` 包含 `re:^mtp\.`，所以 MTP draft body 仍为 BF16；这与服务日志一致。
- `text_config` 为 40 层、256 experts、top-k 8、hidden size 2048、vocab size 248320，MTP 隐层数为 1。

候选小文件 SHA-256：

| 文件 | SHA-256 |
|---|---|
| `config.json` | `7d79bb44d55054f0073e9c2f7ec8d1735fa39bc8c4caa456e518843af5f731d8` |
| `model.safetensors.index.json` | `36cce72c10911f14de2b9c1fb025d3f3974a1370f80ee5c6685c88c813beed8a` |
| `derived-lm-head.json` | `dbcf94ddd11a0c633fbe8348940695ded765c8d15b253366c06b3aa8bf0a5c79` |
| `model-lm-head-w4g32.safetensors` | `425d575153d7e4085da20821ebc4846c68cc39449232d3076adf4ea8df61566f` |

### 1.2 派生 shard 的实际 header

`model-lm-head-w4g32.safetensors` 文件为 286,064,960 bytes，header 为 296 bytes，包含且只包含以下三个 tensor：

| key | dtype | shape | data bytes |
|---|---:|---:|---:|
| `lm_head.weight_shape` | I64 | `[2]` | 16 |
| `lm_head.weight_packed` | I32 | `[248320, 256]` | 254,279,680 |
| `lm_head.weight_scale` | BF16 | `[248320, 64]` | 31,784,960 |

这与 vocab=248320、K=2048、W4 packed（每个 I32 打包 8 个 4-bit 值）及 group size 32（每行 64 个 scale）严格一致。派生清单记录的源 `lm_head.weight` 为 BF16 `[248320, 2048]`，也与原始 shard header 一致。

### 1.3 索引完整性与 hard link

- 索引有 93,707 个映射 key，引用四个文件；所有被映射文件都存在，所有 key 都能在对应 safetensors header 中找到，header miss 为 0。
- 索引不再映射 `lm_head.weight`，而是映射 `weight_packed`、`weight_scale`、`weight_shape` 到新的 G32 shard。
- `model.safetensors`、`model-vision.safetensors`、`mtp.safetensors` 与 BF16+MTP 源目录分别是相同 inode：`2126092`、`2126070`、`9343871`。因此三份大文件确实是 hard link，而非不受控复制。
- 原 `model.safetensors` 物理上仍包含未映射的 BF16 `lm_head.weight` `[248320, 2048]`。定制镜像中的 target 与 MTP loader 都配置了 `ignore_unexpected_suffixes=["lm_head.weight"]`，且 `ParallelLMHead` 均传入 `quant_config`；这正是该派生目录能够安全加载的必要条件。换用没有此补丁的通用 vLLM 镜像并不安全。

派生清单所列源 `config.json` 和源 index hash 已独立重算，分别与清单中的 `0aef27...1b45`、`02704e...b04c` 完全相同。

### 1.4 两个非阻断的元数据口径 caveat

1. G32 index 的 `metadata.total_size=21,285,325,264`，按实际映射 tensor shape/dtype 重算为 `21,272,217,104`，相差 `13,108,160` bytes。BF16+MTP 源 index 也有完全相同的差值（`22,016,379,328` 对 `22,003,271,168`），因此这是继承的历史 metadata 口径，不是 G32 漏 tensor；不能把 `metadata.total_size` 当成纯 tensor data bytes。
2. `config.json` 的 `quantization_config.version` 为继承值 `0.15.1.dev10+ge515fd2`，派生清单和运行镜像实际使用的 `compressed-tensors` 均为 `0.15.0.1`。两者语义不同；对派生工具/运行时版本应引用 manifest 与镜像实测值，不应引用 config 中的继承字段。

## 2. 服务实际加载路径

Docker 只读复核结果：容器 `vllm-xpu-mtpw4g32` 使用镜像 `local/intel-vllm-ctmoe-lmhead-mtpw4:0.21.0-xpu-kernels0.1.9`，image ID 为 `sha256:5e3dac90a2cb589f0ce7edad6b621d0de8d67fa8abe17ccb579c08af745f2cb5`；在原始加载与评测复核时状态为 running、restart count 0、`OOMKilled=false`，启动模型路径正是 G32 目录，服务参数为 MTP=2、eager、max sequences=1。此处记录的是评测证据状态，不声明报告阅读时的当前服务状态。

日志与镜像代码共同确认：

- target 架构解析为 `Qwen3_5MoeForConditionalGeneration`，engine quantization 为 `compressed-tensors`，线性 kernel 为 `XPUwNa16LinearKernel`，MoE method 为 `CompressedTensorsWNA16MoEMethod`。
- target 权重载入后明确打印 `Using native XPUExpertsWNA16 for CT W4A16 MoE`。
- draft 架构解析为 `Qwen3_5MoeMTP`；其 `ParallelLMHead` 同样传入 quant config，加载完成后日志明确打印共享 target 的 `lm_head weights with the draft model`。因此 target 和 draft 使用的是同一份真实 G32 packed head，而不是为 draft 又加载 BF16 head。
- draft body 明确打印 `Using XPU Unquantized MoE backend`，与 `ignore re:^mtp\.` 一致。这是设计状态，不是 fallback 错误，但必须与“共享量化 head”区分。
- EvalScope 产物显示性能 20/20、质量 39/39 无 API error；容器没有 OOM、device reset 或意外重启证据。

## 3. EvalScope 性能复核

Stage6 与 G32 的 `benchmark_args.json` diff 只有 `outputs_dir`。二者均为 EvalScope 1.9.0 生成的 20×256→64、parallel=1、warmup=2、seed=42、temperature=0、stream=true、ignore_eos=true；tokenizer 路径相同。两份 DB 按 rowid 删除 `model` 后不仅 SHA-256 都为 `00d771...c9b5`，规范化字节流也经 `cmp` 验证完全相同。

| 指标 | Stage6 | G32 | 变化 |
|---|---:|---:|---:|
| 成功请求 | 20/20 | 20/20 | 一致 |
| prompt / output token | 5120 / 1280 | 5120 / 1280 | 一致 |
| Test Duration | 74.6443 s | 40.1942 s | -46.1524% |
| Output Throughput | 17.148 tok/s | 31.8454 tok/s | **+85.7091%** |
| TPOT 换算 decode | 19.9800 tok/s | 40.7997 tok/s | **+104.2024%** |
| TTFT | 578.65 ms | 465.34 ms | -19.5818% |
| TPOT | 50.05 ms | 24.51 ms | -51.0290% |
| ITL | 116.36 ms | 59.28 ms | -49.0547% |

独立算术检查：`1280 / 40.1942 = 31.8453906 tok/s`，与 summary 的 `31.8454` 一致。G32 formal20 手工回放为 `1280 / 40.796930528 = 31.3749094 tok/s`，仅比 EvalScope 结果低 `1.4774%`，方向和量级一致。

核心性能产物 SHA-256：

| 产物 | Stage6 | G32 |
|---|---|---|
| `benchmark_data.db` | `59efac4a...b3576` | `0fb9e4bc...b6ef0` |
| `benchmark_summary.json` | `e58f9e5e...b92999` | `41230e6c...88482` |

完整文件 hash 可由本报告给出的绝对相对路径重算；短写 hash 只用于快速人工识别，payload 身份使用上面的完整 SHA-256。

## 4. formal20、MTP counters 与 token 守恒

`formal20-replay` 有 20 个连续编号 response 文件；每个都包含一个 `[DONE]`，最终 usage 均为 256 prompt + 64 completion，合计 5120 + 1280 token；20 个 finish reason 均为 `length`，JSON error event 为 0。requests 删除 model 后与 Stage6 DB 的规范化字节流完全一致。

| 精确计数 | Stage6 | G32 |
|---|---:|---:|
| drafts | 549 | 525 |
| draft tokens | 1098 | 1050 |
| accepted | 730 | 747 |
| acceptance | 0.664845 | 0.711429 |
| returned token / iter | 2.295082 | 2.400000 |
| internal potential token / iter | 2.329690 | 2.422857 |
| truncated tail token | 19 | **12** |

G32 守恒式：

```text
draft_tokens = 2 * drafts = 2 * 525 = 1050
returned_incremental = generation_tokens - requests = 1280 - 20 = 1260
returned_per_iter = 1260 / 525 = 2.400000
internal_potential = drafts + accepted = 525 + 747 = 1272
truncated_tail = 1272 - 1260 = 12
acceptance = 747 / 1050 = 0.711428571
```

因此 G32 exact acceptance 比 Stage6 高 `4.6583` 个百分点，returned/iter 高 `4.5714%`；没有接受率回退。

**已修复的物化错误：** 原 `formal20-replay/summary.csv` 写成 `truncated_tail_tokens,19`，runner 中该值也曾硬编码为 `19`。这是 Stage6 的值，不是跨候选常量。当前 runner 和 summary 已改用：

```text
drafts + accepted - (generation_tokens - requests)
```

现有原始 response、before/after Prometheus 和 delta TSV 完整保留；`mtp_replay_summary.py` 已从这些证据重建 summary，并同时断言 request/response 数、SSE usage、counter 总量、`draft_tokens=k×drafts`、返回增量与内部 potential。fixture 验证 G32 得 12、Stage6 得 19，错误的 draft-token fixture 会被拒绝。

修正后的 `summary.csv` SHA-256 为 `b1de6693b3ac8466bdae4c0c74d6a67313579df0e3274213ded6df4ce45ef104`；动态分析器 SHA-256 为 `2dced38d37e71fff048abd92f27770ba048c0db7ee48c19c3109630b707bd943`，fixture 测试 SHA-256 为 `a0733ade58d9de035c29ee22b0196db16dc7c033921b5901da3a473f7d3f0114`。

另一个必须区分的口径：G32 EvalScope summary 自带 `Spec. Accept Rate=0.5938`、`Decoded Tok/Iter=2.4618`；隔离 formal20 counter 给出 `0.711429`、`2.400000`。Stage6 也存在类似差异（EvalScope `0.5794/2.3774`，隔离 counter `0.664845/2.295082`）。由于 EvalScope 没有保存生成这两个 summary 字段的前后 counter，不能将两组字段互相替代；需要 token 守恒或跨候选 acceptance 比较时，应使用已保存 before/after 的 formal20 精确 counter。

## 5. 质量与逐题变化

基线与 G32 的 ARC/C-Eval `task_config.yaml` 除输出 `work_dir` 外完全一致。复核还比较了 index、target、sample metadata 和所有非 assistant 消息：

- ARC 20 条样本身份 digest 在基线和候选均为 `8de65bf4...21a0`。
- C-Eval 19 条样本身份 digest 在基线和候选均为 `e7799f99...d373`。
- 两组 index 无重复、无缺失，target mismatch 为 0。

| 数据集 | 基线 | G32 | correct→wrong | wrong→correct | API error |
|---|---:|---:|---:|---:|---:|
| ARC-Challenge | 14/20 | 15/20 | 0 | 1（index 19） | 0 |
| C-Eval computer_network | 13/19 | 13/19 | 0 | 0 | 0 |

ARC 另有两条“仍然答错但抽取预测变化”：index 7 为 `T→S`、index 13 为 `I→B`；它们不构成 correct→wrong。现有严格逐题门禁因此通过。

**适用边界：** 39 题只能证明这个固定小门禁上未观测到回退，不能证明通用能力、长上下文、开放生成或全量 ARC/C-Eval 无损。候选进入更大回归集时仍应保留 BF16+MTP 对照和逐题 delta。

## 6. 已修复事项与建议

### 已完成修复

1. `run_mtp_w4_gate.sh` 已移除固定的 `1260/1280/19` 派生值，改由本次 response usage、Prom counter 和 profile 中的 speculative-token 数动态计算；G32 summary 已离线修正为 12。
2. campaign 叙事已改成“target 与 draft 共享 G32 quantized lm_head；target MoE 为 native XPU W4A16；draft body/MoE 为 BF16 XPU backend”，不再暗示整个 draft 都是 W4。
3. Acceptance/returned-per-iter 的主口径继续引用 formal20 before/after counter；EvalScope summary 的同名近似字段仅保留为框架报告值，不混算。

### 晋级建议

G32 可以晋级下一层端到端 A/B：性能增益远高于 3% 门槛，严格小样本门禁无 correct→wrong，权重、运行时路径和 token 守恒均已闭环。下一层应扩大质量样本并至少重复一次完全相同的 EvalScope perf；当前单次 20-request 结果足以做工程筛选，但不足以估计跨运行方差或做最终发布声明。

## 7. 主要证据路径

- 模型：`<MODEL_DIR>/Qwen3.6-35B-A3B-AWQ-CT-MTP-W4G32`
- G32 性能：`eval-results/qwen36-35b-mtp2-lmhead-w4g32-gate-20260719/perf256x64/`
- G32 formal20：`eval-results/qwen36-35b-mtp2-lmhead-w4g32-gate-20260719/formal20-replay/`
- G32 质量：`eval-results/qwen36-35b-mtp2-lmhead-w4g32-gate-20260719/{arc20,ceval-network}/`
- Stage6 对照：`eval-results/qwen36-35b-mtp2-stage6-eager-pl4-control-20260719/perf256x64/`
- Stage6 隔离 MTP counter：`reports/qwen36-theory-gap/sources/aligned_prometheus_counters.csv`
- 门禁 runner：`reports/optimization-campaign/sources/run_mtp_w4_gate.sh`
- 动态 replay 分析器：`reports/optimization-campaign/sources/mtp_replay_summary.py`
- 静态/fixture 测试：`docker/tests/check_mtp_replay_summary.py`
