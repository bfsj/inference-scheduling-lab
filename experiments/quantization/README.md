# Qwen3-4B 的权重和 KV Cache 如何取舍

压缩投影权重和压缩 KV 页都能省显存，速度与质量的变化却不同。这里把**四位权重的实现与误差**和**实际 vLLM 推理时的收益**拆开测。

## 固定缓存容量的推理对照

一张 RTX 4090，vLLM 0.32.0，BF16 激活，TRITON_ATTN，固定 73,728 个可缓存位置。每组包含 4 种输入形状，各跑 3 轮，每条输出 128 token。吞吐用所有输出 token 数除以各批累计墙钟时间，包含 prefill 与 decode，排除网络和模型加载。显存为 PyTorch 在 12 批记录的最高分配量，含 KV 池。

| 权重 / KV 格式 | 峰值 GiB | 输出 token/s | 相对全 BF16 | 短文逐步 PPL | 长文尾部 PPL |
|---|---:|---:|---:|---:|---:|
| BF16 / BF16 | 18.04 | 222.31 | 基准 | 26.042 | 12.773 |
| BF16 / INT8 | 13.14 | 211.64 | −4.80% | 25.936 | 12.800 |
| GPTQ INT4 / BF16 | 12.99 | 292.95 | +31.77% | 27.189 | 13.233 |
| GPTQ INT4 / INT8 | 8.08 | 273.74 | +23.13% | 27.226 | 13.248 |

只压权重时速度最高，叠加 INT8 KV 还能省约 4.90 GiB，但比只压权重少 6.56% 的吞吐。各组可用 token 数相同，这次没有把节省的显存再分配给更多请求。PPL 对比限定在同一批 WikiText-2 raw 留出文本，不能推断回答质量或下游准确率。

- [分组 GPTQ](gptq/README.md)实现逐列误差补偿、分块更新、INT4 打包及逐码校验。与相同网格下直接舍入的 RTN 比较，统一还原为 BF16 后按相同模型路径评估，32 个片段的合并 PPL 从 29.339 降至 27.201。这个数和上表的低精度运行时得分来自不同的计算路径。
- [七组推理对照](kvcache/README.md)使用 vLLM 自带的 Marlin 线性层和逐 token、逐头 KV 量化。检查实际计算后端、分配的 36 层 KV 张量和逐次生成时刻，比较不同权重与缓存组合。短文逐步评分与长文尾部评分对应相同的目标位置。

## 核验

在仓库根目录用 Python 3.11+ 标准库运行。只读取公开归档，无需模型或 GPU。

```bash
python -B experiments/quantization/gptq/verify.py
python -B -m unittest discover -s experiments/quantization/kvcache -v
python -B experiments/quantization/kvcache/analyze.py
```

安装 PyTorch 后还可单独运行 `python -B experiments/quantization/gptq/test_solver.py -v`，在 CPU 上核对分块求解、退化输入与打包格式。重做 GPU 实验时，先按 [GPTQ 校准与转换](gptq/README.md)准备同源检查点，再按[联合回放步骤](kvcache/REPLAY.md)生成独立归档。权重与原文均不随仓库分发。
