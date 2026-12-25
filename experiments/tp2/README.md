# 双卡推理中长输入对流式解码延迟的影响

第 1 轮回放中，已有请求正在解码时，第 20 号工单到达，输入长度为 887 token。vLLM 原调度一次处理了这 887 个位置。`balanced` 先处理 481 个，下一步再处理 406 个，中间给正在生成的请求多一次输出机会。可以在[逐请求分块](prefills.csv)里对照 `tp-long` 下的 `r1-48-native` 和 `r1-48-balanced`。

## 客户端延迟与吞吐

两张 RTX 4090 以张量并行运行同一个 Qwen3-4B，BF16、TP=2、vLLM 0.32.0、eager、异步调度，启用前缀缓存和分块预填充。最大上下文 1,024、同时最多 16 条序列，原生调度步上限 2,048 token。每轮每个策略发出相同的 64 条请求，16 条生成 128 个 token，48 条生成 8 个。[加长组](../../native/workloads.py)只把 8 条输入从 355 个 token 扩展到 887 个，通过重复句子构造压力样本。每个单元先做 4 条预热，计分请求按固定速率发出，策略在同一服务中轮换，测四轮。

每条长回答取相邻非空 SSE 事件的最长间隔，再跨 16 条长回答取最近秩 P95，因此这里的 P95 恰好是这一轮最慢的一条。下表左侧为 `native`，由同一记录器调用原调度，右侧为 `balanced`。各列分别取四轮中位数。首事件从客户端实际发出开始计时。达标需首事件 ≤250 ms 且每个间隔 ≤100 ms。达标请求数除以从第一条发出到最后一条完成的秒数得到达标吞吐。

| 输入与到达率 | 长回答最大间隔 P95，ms | 全部请求首事件 P95，ms | 达标请求/秒 |
|---|---:|---:|---:|
| 原始，48 请求/秒 | 40.52 → 42.42 | 1,895.64 → 1,887.59 | 5.045 → 5.048 |
| 加长，48 请求/秒 | **84.12 → 49.49** | 2,029.67 → 2,051.25 | 4.494 → 4.652 |
| 加长，8 请求/秒 | 82.17 → 48.52 | 133.96 → 143.56 | 5.374 → 5.371 |

加长组每秒 48 条时，32 次加长输入在原调度下均一次处理完，在 `balanced` 下均被分块。按相同轮次和请求编号配对，64 对长回答中有 62 对的最大停顿缩短。逐轮结果如下。

| 轮次 | 原调度最大间隔 P95，ms | balanced 最大间隔 P95，ms | 原调度达标数 | balanced 达标数 |
|---|---:|---:|---:|---:|
| 1 | 82.662 | 50.101 | 36/64 | 36/64 |
| 2 | 80.518 | 48.872 | 34/64 | 38/64 |
| 3 | 88.602 | 51.837 | 34/64 | 35/64 |
| 4 | 85.587 | 48.857 | 34/64 | 35/64 |

按每轮先算差再取中位数，最大间隔 P95 缩短 34.65 ms（四轮缩短 31.65–36.77 ms）。首事件 P95 的差介于 −45.50 与 +50.81 ms，达标吞吐差介于 −0.080 与 +0.612 请求/秒。长输出请求的停顿改善较稳定，新增请求的首事件延迟变化方向不一致。该实验未验证服务容量提升。

- **更细的分块。** 同组启用上游自适应阈值 `adaptive` 时，最长间隔的 P95 还能降到 40.63 ms，但首事件 P95 升至 2,414.15 ms，达标吞吐为 4.135 请求/秒。
- **去掉记录器。** 单独启动原生服务 `base2long`，每秒 48 条时长回答最大间隔 P95 为 79.12 ms。这个窗口有 14 条流发生 SSE 事件合并。不同服务启动间只对照水平，不逐轮相减。
- **输出核对。** 加长组每秒 48 条，原调度与 `balanced` 的首 token 相同 256/256，完整输出相同 165/256。严格等价未通过，无法仅凭这些记录确定分叉原因。这里比较固定输入和输出长度下的延迟。

## AllReduce 通信余量对调度决策的影响

[调度器](../../native/latency_scheduler.py)记录活跃流已经等了多久。[预算计算](../../native/budget.py)按孤立请求的整步耗时选择能放入剩余时间的最大 token 档。整步时间已经包含通信。`balanced_comm` 只额外计入 AllReduce 在八轮微基准中 P75 高于中位数的部分，按 36 层各两个投影估算并限制上界。

在原始输入主对照的 512 token 档，估计成本由 47.24 增至 49.05 ms。固定每次决策时的解码数、等待时间和在途状态，切换是否加余量，七次双卡启动中的 **9,077 次混合决策均未改变上限**，两边都选择 512。这些结果无法证明动态估算优于直接固定 512。这里统计的是对同一批记录状态重做选择，不能模拟重新调度后整条队列的演化。

独立用 PyTorch Profiler 跟踪一条输入 128、生成 4 个 token 的请求。按两侧调用顺序对齐，每步有 73 次 AllReduce（嵌入层 1 次，36 层各 2 次）和 1 次 AllGather。两卡**分别执行同一批 292 次 AllReduce**。默认配置下内核开始时间绝对差的中位数为 217.102 µs，结束时间差为 0.162 µs。显式关闭自定义归约后分别为 192.854 和 0.296 µs。两组均观察到 NCCL，设备无直接 P2P 通路。

较早启动的一侧可能在等待另一侧。跟踪本身会影响提交节奏，未独立标定两卡时钟偏差，也不能将启动时差视作可消除的通信耗时。Profiler 窗口和服务回放分开采集。

## 无 GPU 复算

在仓库根目录用 Python 3.11 及以上运行，无需安装 vLLM。省略 `--rounds` 可只看汇总。

```bash
python -B experiments/tp2/verify.py --rounds
```

- [events.csv](events.csv) 保留上表、通信余量、自适应阈值、独立原生与显式禁用自定义归约的对照，共 80 个计分单元、5,120 次调用。每行记录相对该单元最早发出的起止时间、迟发量、相对本请求发出的事件毫秒数、首 token 和完整输出的 SHA-256 摘要。摘要对紧凑 JSON 整数数组计算。未保留原始内容。单元内迟发 P95 须 ≤10 ms，最大迟发 ≤50 ms。
- [prefills.csv](prefills.csv) 保留带调度记录器的各组中 8 条指定输入每步获得的 token 数，按 `/` 分隔。[mixed.csv](mixed.csv) 覆盖 7 次服务启动中的混合决策，含原始输入的额外轮换组和轻载组。该表与客户端表的覆盖范围不同。[calibration.json](calibration.json) 保存各次启动的整步毫秒数和共用 AllReduce 微秒数，复算时调用实际策略逐项核对现场预算与估时。
- [kernels.csv](kernels.csv) 保存两次独立跟踪的逐核相对时间。[monitor.csv](monitor.csv) 是原监控汇总，包含空闲基线、采样数和最长采样间隔。双卡服务启动前各有约 15 秒基线。默认 Profiler 探针短于采样间隔，只有前后采样。汇总不含进程身份，无法重审历史进程归属或排除采样间短任务。

## 在 GPU 上重测

下列命令从仓库根目录运行，需要 Linux、可见宿主机进程信息的两张空闲卡、[依赖](../../native/requirements.txt)及本地 Qwen3-4B 权重。先设好 `MODEL`，将卡号替换为实际获准使用的设备，所有输出目录都需为新路径。原窗口使用 Python 3.11.18、PyTorch 2.13.0、Transformers 5.19.0、aiohttp 3.14.5。下列命令复跑相同策略和负载，硬件、驱动与运行队列会影响具体延迟。

```bash
set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
mkdir -p runs
run_pair() {
  dest=$1
  shift
  python -B native/window.py --out "runs/$dest" --groups 0,1 --idle 15 --wait 600 --limit 3000 -- "$@"
}
run_pair nc02 python -Bu native/collectives.py '{out}'
python -B native/nccl_report.py runs/nc02
run_pair tp-main python -Bu native/slo_bench.py "$MODEL" '{out}' --tp 2 --route auto \
  --rates 48 8 --rounds 4 --communication runs/nc02 --arms native balanced balanced_comm
run_pair tp-long python -Bu native/slo_bench.py "$MODEL" '{out}' --tp 2 --route auto \
  --rates 48 8 --rounds 4 --inputs long-input --communication runs/nc02 \
  --arms native balanced balanced_comm fixed128 adaptive fixed1024 delay comm
python -B native/slo_report.py runs/tp-long
python -B native/nccl_report.py runs/tp-long --sensitivity
run_pair trace-auto python -Bu native/route_probe.py "$MODEL" '{out}' --route auto --profiler torch
python -B native/nccl_report.py runs/trace-auto --profile
```

完整矩阵的其余五个混合调度窗口均使用 `tp-long` 的八种策略。原始输入在 `--rates 48 8` 与 `--rates 2` 分别测 `--route auto` 和 `--route nccl`，加长输入补测 `--route nccl`。独立原生服务使用 `--inputs long-input --stock native` 并省略 `--arms`、`--communication`。显式禁用自定义归约的探针把 `--route auto` 改为 `--route nccl`。每次启动都要换输出目录。新的本机测量由 `native/` 下的分析程序读取，`verify.py` 仅复算随仓库发布的固定记录。
