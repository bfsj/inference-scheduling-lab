# 复测与核验

## CPU 复算

从仓库根目录运行，Python 3.11+ 标准库即可。无需下载模型，不需要 GPU。只复算时不需要设置服务器相关的环境变量。

```bash
python -B -X utf8 experiments/quantization/kvcache/analyze.py --dest /tmp/kv-tables
python -B -m unittest discover -s experiments/quantization/kvcache -v
```

复算读取本目录的 `evidence.jsonl.gz` 与同级的 `prompts.sha256`。后者仅用于核对上次每段原文的 token 摘要。压缩文件保留每段用于打分的 255 个位置的负对数似然、每个测速 token 的返回时刻、输出长度、形状、配置及后端。长文另记录未计分的前 3,840 个位置数。没有原文、模型、机器路径或设备序列号。绝对时间和监控记录单独保存在本地实验目录。表格字段如下。

| 表 | 内容 |
|---|---|
| summary.csv | 显存、三轮合计速度、三种 PPL 和相对 BF16 的变化。lo 与 hi 是配对重采样的变化百分比边界 |
| windows.csv | 每个窗口的 255 个目标词的负对数似然之和 |
| cells.csv | 每批的耗时、首 token、平均生成间隔、全员拿到首 token 时刻与之后的 token 数及耗时 |
| shapes.csv | 每个输入形状的合计吞吐、三轮范围和延迟均值 |
| rounds.csv | 每轮 4 批合计输出 3,200 token 的墙钟与速度 |

先检查归档再做统计。每组 12 批，顺序及输入依据原 workload.py 重建。原始日志中每个请求恰有 128 个输出 ID。公开版只保留长度与单调递增的时间戳。单轮速度按 3,200 除以当轮总秒数计算，全部速度按 9,600 除以三轮总秒数计算。没有取每批 token/s 的算术平均。每条流首 token 从提交整批之前开始算，平均生成间隔为首末 token 时间差除以 127。统计 all_ready 后的时间时保留尾部 CUDA 同步。

困惑度使用 32 段原文配对，每段各 255 个预测位置。先对齐 SHA-256，再合并所有负对数似然。每次从这 32 段有放回抽 32 段，两个方案用相同索引，10,000 次，随机种子 9347。报告相对变化的经验 2.5% 和 97.5% 分位点。这只描述所选文本窗口的敏感性，不包含更换模型、推理后端或其他语料产生的不确定性。

## GPU 重放

先按 [GPTQ 校准和转换流程](../gptq/README.md)准备同源 BF16、FP8、GPTQ 权重，以及 WikiText-2 raw。一次只在同一物理 GPU 上运行一组。以下命令从 `experiments/quantization` 执行。把示例路径替换成对应位置。原主机通过 conda 提供较新的 libstdc++，只在有此需求的环境设置 LD_PRELOAD。

```bash
export BASE=/path/to/shared-lock-dir-with-venv
export MODEL=/path/to/Qwen3-4B
export FP="$PWD/gptq/runs/fp8"
export GQ="$PWD/gptq/runs/new/gptq"
export GPU=0
# export LD_PRELOAD=/path/to/conda/envs/your-env/lib/libstdc++.so.6
# 从上一步取出评分所需的文件，或按实际目录调整来源。
mkdir -p gptq/data
cp -n gptq/runs/data/{data.json,test.ids.json,test.txt.gz} gptq/data/
bash kvcache/run.sh "$GPU" kvcache/runs/main bf16-int8 bf16-bf16 gptq-bf16 gptq-int8 bf16-fp8 fp8-bf16 bf16-int4
bash kvcache/run.sh "$GPU" kvcache/runs/long --long bf16-bf16 bf16-int8 bf16-fp8 bf16-int4 fp8-bf16 gptq-bf16 gptq-int8
python -B kvcache/analyze.py --runs kvcache/runs/main kvcache/runs/long \
    --archive kvcache/runs/replay.jsonl.gz --dest kvcache/runs/tables
```

- 驱动、模型与库版本见结果页。进程内同步 vLLM V1，TP=1，`TRITON_ATTN`，块长 16，最多 32 条流，最长 4,224，关闭前缀缓存、异步调度、文本编解码。令 KV 池容量恒为 73,728 个位置，按格式改变池的字节数。最大一档 16 × (4,096 + 128) = 67,584，四档都能一次驻留。每批完成后清空在途请求。
- `bench_kv.py` 先预热，再对单条 256 token 原文取 prompt 得分。逐步复核时并行送入 32 条序列各自的第一个 token，每次用 FP32 log-softmax 记录真实下一个词的负对数似然，再让采样器返回该词。首个预测来自首步，随后 254 个预测走 decode。逐请求核对全部 8,160 个喂回 ID。评分结束后关闭强制逻辑。
- 性能测试使用 4 种形状的固定伪随机 token ID，逐轮改变种子并在组间配对。每个 batch 档与每个测试形状各预热 8 步。每轮按原网格截取 4 种形状，贪心生成 128 步，忽略 EOS。每批提交前及最后一步后同步 CUDA。计时含调度、prefill、decode 和返回 ID，排除模型加载、预热、评分和 HTTP。解码采用 FULL_DECODE_ONLY Graph。PyTorch 峰值取测速批次 max_memory_allocated 的最大值，含预分配 KV 池，区别于进程总显存或磁盘文件大小。
- `long_text.py` 独立评分，避免把读大词表的时间算进吞吐。通过同一 tokenizer 对完整 test 文本编码，每个既有窗口向前扩展 3,840 个位置，保证原 256 个 token 原样位于尾部。每次一个 4,096-token 请求，按 1,024 分块，eager 模式。只拿最后 255 个位置与短文本对比，不对所有 4,095 个位置的混合难度做比较。长、短两种执行形状不同，解释时优先比较各自内部相对 BF16 的差异。
- 首窗 vLLM 在实际分配前可能调用 compute_logits，因此 `layers` 的空张量只用于检查层配置和线性实现。长文本窗在引擎就绪后读取 36 层 `bound` 张量，合计核对实际 KV 内容字节数。监控器每次启动前等待连续至少 15 秒空闲，再约每 250 ms 采一次 NVML；只会终止自身创建的进程组。无法排除更短的活动、图形负载或共享主机资源干扰。
- 同一精度三轮连跑，各组间没有完全交错。固定 token 容量的比较不包含把省下的显存用于更多并发请求的收益。该脚本不启动 HTTP 服务或 LMCache。
