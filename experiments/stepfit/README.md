# 按剩余输入长度调整预填充预算

单张 RTX 4090 跑 Qwen3-4B BF16，4 条长度为 551 token 的输入按两档到达率各回放 4 轮。相对混合步固定预算 512，**32 次调用中有 28 次预填充从两步减为一步**。原生 vLLM 在这 32 次中全都只用一步。本实验统计固定预算引入的额外预填充步数及动态调整后的变化。

从仓库根目录运行，无需 GPU 或第三方库。

```bash
python -B experiments/stepfit/verify.py
```

## 单次调度的预算分配

48 请求/秒，第 1 轮，工单 4 进入混合批时有 4 条请求要解码。预算 512 只够处理 508 个输入 token，剩下 43 个留到下一步。旧动态规则在 512 之后尝试 768，估计会超时。新规则 `stepfit` 额外试算刚好够用的 555。校准曲线给出 35.29 ms，落在 37.53 ms 的时间窗内，因此这次允许扩容。这里的 35.29 ms 是预测值。

| 工单 4 | 原生 native | 混合步 mixed512 | 旧动态 balanced | stepfit |
|---|---:|---:|---:|---:|
| 预填充 token 分配 | 551 | 508 + 43 | 508 + 43 | 551 |
| 客户端首 token，ms | 51.02 | 86.89 | 79.70 | 64.00 |

[调度器](../../native/latency_scheduler.py)只观察队首，扣除已计算和缓存命中的位置。[预算规则](../../native/budget.py)保留旧动态的时间窗与等待下限。仅当混合步基础额度为 512、所需总量更大且不超过 960 和引擎上限、预计能按时完成时才放宽。

同轮的工单 44 也有 551 个 token，却排在剩余 19 个位置的工单 43 后面。第 928 步有 14 个解码位置，工单 44 只分到 512 − 14 − 19 = 479，剩下 72 个仍要等第 929 步。可在[逐步分配](data/prefill.csv)筛选 `r1-48-stepfit` 核对。

## 配对结果

固定 64 条工单，其中 8 条输入按 [boundary-input](../../native/workloads.py) 扩到 551、635 或 887 token。16 条输出 128 个 token，其余 48 条输出 8 个。同一服务内轮换四种策略，每轮每档一遍，共 2,048 次调用。原生组经相同记录器调用上游调度，固定 512 组只限制解码与预填充并存的步骤。

下表只取 551 组的工单 4、28、44、60。首 token 时间从客户端实际发起算起。同轮同 ID 用 stepfit 减对照，每轮取 4 个差值的中位数，再报 4 轮中位数及范围，单位 ms。

| 到达率，请求/秒 | 对照 | 两步变一步 | 首 token 差值 [最小, 最大] |
|---:|---|---:|---:|
| 8 | mixed512 | 16/16 | −18.38 [−29.09, −14.48] |
| 8 | balanced | 16/16 | −21.25 [−27.12, −16.05] |
| 8 | native | 0/16 | +1.43 [−7.20, +7.13] |
| 48 | mixed512 | 12/16 | −42.30 [−70.15, −11.67] |
| 48 | balanced | 12/16 | −26.36 [−61.61, −3.87] |
| 48 | native | 0/16 | +11.20 [+0.13, +26.03] |

635 和 887 组均未触发扩容。放回全部 64 条看，在每秒 48 条的负载下，原生与 stepfit 的长回答最大输出间隔 P95 分别为 39.22 和 27.06 ms，首 token P95 为 925.11 和 974.65 ms，达标吞吐为 10.664 和 10.209 请求/秒。均为各组 4 轮中位数。不能把特定长度省下的调度步数外推为吞吐提升。

**输出没有严格等价。** stepfit 与原生、固定、旧动态各有 512 对，首 token 均相同，完整输出分别有 405、399、400 对一致。现有记录不能确定分叉原因。

## 复核数据

- [requests.csv](data/requests.csv) 每行一次调用。`start_ms`、`end_ms` 相对本轮本组第一次发起，`lag_ms` 为客户端迟发时间，`sse_ms` 是相对该请求发起的非空输出事件时间，保留六位小数。合并事件不拆开。两个 SHA-256 分别对应首 token 列表和完整输出 token 列表的紧凑 JSON。
- [prefill.csv](data/prefill.csv) 保留每个请求直到首 token 回调的实际调度记录。按 `case,id` 分组数行，核对 `assigned` 合计加上 `reused` 等于输入长度，并检查最后一步是否返回首 token。原始请求标识仅保留工单序号。
- [verify.py](verify.py) 检查到达轨迹和时间戳。每条流先取最大相邻 SSE 间隔，再对 16 条长流取最近秩 P95，此处等于最大值。达标要求首 token ≤250 ms 且所有间隔 ≤100 ms。达标请求数除以首个发出到末个结束的墙钟秒数得到达标吞吐。未按输出一致性筛选。

## 重新采集

Linux、单张可用 GPU、独立 Python 3.11 环境和本地 Qwen3-4B 权重。记录版本为 vLLM 0.32.0、PyTorch 2.13.0、Transformers 5.19.0、aiohttp 3.14.5。启用前缀缓存与分块预填充，eager，模型上下文 1,024，最多 16 个并行序列，服务总预算 2,048。每格预热 4 条，校准各长度 4 次。启动脚本须可读取 NVML，目标卡连续 15 秒空闲后才开始。原采样未发现目标卡有外部计算进程，不能排除共享主机竞争和采样间短任务。

在仓库根目录设置 `MODEL` 为模型目录、`GPU` 为物理卡序号。以下命令将新数据写到独立目录。

```bash
set -eu
python -m pip install -r native/requirements.txt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_NVML_BASED_CUDA_CHECK=1
out=$(mktemp -d)
python -B native/window.py --groups "${GPU:?}" --out "$out/run" --idle 15 --wait 2400 --limit 1500 -- \
  python -Bu native/slo_bench.py "${MODEL:?}" '{out}' --tp 1 --route auto --inputs boundary-input \
  --arms native mixed512 balanced stepfit --rates 48 8 --rounds 4 --offset 0 --reps 4
python -B native/slo_report.py "$out/run"
python -B experiments/stepfit/extract.py "$out/run" "$out/data"
python -B experiments/stepfit/verify.py "$out/data"
```

[extract.py](extract.py) 仅导出两份数据表，要求请求轨迹一致且无抢占。带路径复算新的结果时，不强制新机器复现归档的省步次数或输出一致率。
