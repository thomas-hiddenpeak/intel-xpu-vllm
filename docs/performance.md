# Validated performance baselines

## Formal 35B deployable configuration

The release incumbent is intentionally narrow:

- model: `Qwen3.6-35B-A3B-AWQ-CT-MTP-W4G32`;
- W4G32 quantized shared `lm_head`;
- MTP speculative depth `2`;
- eager execution, XPU Graph disabled;
- stock Xe2 W4A16 MoE tile N64;
- `max_num_seqs=1`, EvalScope parallelism 1;
- BF16 activations, 512-token maximum context.

For the 35B profile, MTP3/4, parallelism 2, full-decode graph, RMSNorm
candidates, small-M remap, and N128/N256 MoE variants are research results, not
release defaults. This statement does not limit the image's configurable MTP
depth: the separate 27B compatibility campaign evaluated depths 1 through 5.

## Reference workload

The comparable EvalScope 1.9.0 performance protocol is:

| Parameter | Value |
|---|---:|
| Dataset | random token workload |
| Requests | 20 |
| Warmups | 2 |
| Prompt length | exactly 256 tokens |
| Output length | exactly 64 tokens |
| Parallelism | 1 |
| Temperature | 0 |
| Seed | 42 |
| Streaming | enabled |
| EOS handling | ignored |

The early engineering gate observed `31.8454 output token/s`, but later runs on
the same payload measured `28.2431` and `28.3538 output token/s`. Their center,
`28.2985 output token/s`, is the useful recent reference. The early value is a
single high observation and must not be advertised as stable throughput.

The sealed local v0.1.0 image and portable release-model lock were then tested
for three complete rounds at `28.6867`, `28.7686`, and `28.7234 output tok/s`.
The median was `28.7234 tok/s`, the minimum was `28.6867 tok/s`, and population
CV was `0.1166%`. All three rounds passed the frozen migration threshold.

For the isolated early formal replay, all 20 requests returned exactly 256
prompt and 64 completion tokens. MTP counters were 525 target iterations,
1,050 draft tokens, and 747 accepted tokens (`71.1429%` exact acceptance), with
12 truncated tail tokens under the documented conservation equation.

## Small quality gate

Under the fixed release protocol:

| Dataset | Result |
|---|---:|
| ARC-Challenge, first 20 | 15/20 |
| C-Eval `computer_network`, all 19 | 13/19 |
| API errors | 0/39 |
| Baseline correct to candidate wrong | 0 |

This is a regression smoke gate, not a general model-quality claim or a
leaderboard score. It does not establish long-context, open-generation, or
production-domain equivalence.

## 27B engineering compatibility baseline

`Qwen3.6-27B-AWQ-INT4` was evaluated on the same runtime family and XPU kernels,
but not bound to the final v0.1.0 image ID. Under the same strict random 256-to-64
shape, MTP3 led the five-depth sweep at `7.5485 output tok/s`; on approximately
410-token GSM8K generations, MTP4 led at `12.55 output tok/s`. All five depths
scored ARC 20/20, GSM8K 20/20, and C-Eval network 15/19 on the fixed small set.

See `evidence/qwen36_27b_mtp_evalscope.md` for the complete single-run table, image
attribution, memory observations, cold-start risk, and evaluation limits. These
numbers are not part of the 35B release gate and cannot be compared directly
with the 35B throughput as a model-quality or efficiency ranking.

## Acceptance on another equivalent device

Use a cold, clean service and the exact model/image/profile. Record host
inventory, verify the model lock, perform two warmups, and then run at least
three complete 20-request rounds. Report every round and the median; do not
select the fastest run.

A practical initial same-configuration gate is:

- 20/20 successful requests per round, with exact token lengths;
- no OOM, device reset, container restart, or API error;
- median output throughput at least `25.47 token/s` (90% of the recent
  `28.2985` center);
- ARC at least 15/20 and C-Eval at least 13/19, with no release-baseline
  correct-to-wrong item;
- expected MTP counters and `draft_tokens = 2 × target_iterations`.

The throughput threshold is an engineering migration band, not an SLA. A host
outside the exact hardware, driver, power, or thermal contract requires a new
baseline instead of relaxing the integrity and quality gates.

## Evidence

The compact release evidence is retained in:

- `evidence/g32_independent_validation.md`
- `evidence/g32_independent_validation_metrics.csv`
- `evidence/report_quality_gate.csv`
- `evidence/report_mtp_close_repeat.csv`
- `evidence/v0.1.0_local_release_validation.json`
- `evidence/qwen36_27b_mtp_evalscope.md`

The independent report also documents the model index/header audit, target and
draft quantization split, exact payload identity, token conservation, and the
limits of the small evaluation set.
