# Qwen3-4B 分组四位量化

一次舍入留下的误差，会带到这一层的输出。后面的输入列若与当前列相关，可以稍微调整后面几列的权重，抵掉其中一部分误差。这里把两种选择放在同一张四位网格上比较。RTN 直接取最近整数，GPTQ 从校准激活计算补偿方向，按列取整并更新余下的权重。模型、位数、分组、比例和评估前向都保持一致。

## 同为 2.483 GiB，GPTQ 的留出困惑度更低

单张 RTX 4090，Qwen3-4B 全部 36 层的 252 个投影矩阵。用 WikiText-2 raw 的 train 校准 64 个 256-token 片段。另取 test 的 32 个 256-token 片段，每个位置都给模型原文作为历史。首个 token 没有上文，每段剩 255 个预测位置，共 8,160 个。

| 权重 | safetensors 合计 GiB | NLL ↓ | 困惑度 ↓ | KL(BF16 ‖ 当前) ↓ | 与 BF16 首选相同 | 首选命中原文 |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 7.492 | 3.25898 | 26.023 | 0 | 8,160 | 3,646 |
| FP8，128×128 分块 | 4.110 | 3.25959 | 26.039 | 0.00966 | 7,797 | 3,648 |
| W4 RTN，每组 128 | 2.483 | 3.37892 | 29.339 | 0.23450 | 6,658 | 3,524 |
| W4 GPTQ，每组 128 | 2.483 | 3.30327 | 27.201 | 0.13245 | 7,064 | 3,579 |

**相同文件体积，GPTQ 相对 RTN 降低困惑度 7.29%。** 逐片段看，32 段中有 26 段 NLL 更低。按 GPTQ 减 RTN 算，中位差 −0.06423，范围 −0.25374 至 +0.12848。对照 BF16，GPTQ 权重文件缩小 66.86%，困惑度仍高 4.53%。首选相同仅统计给定历史后的单步选择。FP8 首选命中多两个位置，在这组小样本上不足以证明准确率提升。

表中将四种格式统一还原为 BF16 矩阵再前向，FP8 组也只改变权重。它回答的是权重量化的代价。不同推理内核、激活量化及自由生成另行测量。困惑度取所有留出位置平均 NLL 的指数，限于固定短片段，不能当成全量 WikiText 分数。

### 为什么有些权重偏得更远，预测却更接近

RTN 选离原权重最近的格点。GPTQ 把当前列的误差分摊给相关的其他列，优化的是校准输入乘上矩阵后的偏差。此处 3,633,315,840 个量化值中有 739,021,794 个改变，权重相对 L2 误差反而从 11.43% 升至 15.57%。

给每一层相同的 BF16 层输入，在留出集上 **36 层的独立输出误差都下降**，各层相对 L2 的中位数从 1.379% 降至 0.900%。从第一层沿用各自的量化输出时，只有 18 层的累计误差较低，最后一层为 41.07% 对 38.23%。这解释了为什么要同时看独立层误差、逐层累计误差和最终选词。见[逐层数据](evidence/layers.csv)及[逐片段记录](evidence/windows.csv)。

### 转换代价和监控

一次性生成 RTN 和 GPTQ 两套权重，含加载、逐层前向、量化和检查，共 54.52 秒，PyTorch 记录的转换峰值分配为 3.14 GiB。分项中，构造因子与分组比例 4.99 秒，RTN 取整 0.19 秒，GPTQ 逐列补偿编码 40.38 秒，打包与核验 3.08 秒。两者共用输入和中间数据，分项不能当作独立转换的耗时比。另计 RTN 与 GPTQ 保存耗时 2.45 秒和 9.67 秒，四组留出评估合计 18.81 秒。以上都是一次运行的墙钟记录。

开始前 31 个空载采样覆盖 15.015 秒。运行期间 407 个样本中未见其他计算进程，最大采样间隔 293 毫秒，更短的干扰仍可能遗漏。完整记录保留在本地，[监控摘要](evidence/monitor_summary.json)可随代码检出。

## 复算已有记录

在本目录用 Python 3.11 或更高版本运行，无需网络、GPU 或第三方库。

```bash
python verify.py
```

- `evidence/plan.json` 固定分词器、语料摘要、抽样位置、代码指纹与软件版本。`checkpoints.json` 记录四组实测权重文件的字节数和摘要。
- `conversion.json` 保留各层因子分解、编码、打包检查的分段用时和逐矩阵误差。`quality.json` 保留留出窗口的概率和选词统计、逐层输出误差。用未舍入的原始记录复算，核对 `windows.csv` 与 `layers.csv`。
- `monitor_summary.json` 是监控摘要。本地保留包含设备标识和进程信息的完整原始日志。重新运行后对原始目录用 `python verify.py runs/new --write` 生成本次派生文件并核对监控。该命令只写摘要及两份 CSV。

## 重新生成

测量环境使用 Linux、Python 3.11.16、PyTorch 2.13.0、Transformers 5.19.0、tokenizers 0.23.3 和 safetensors 0.8.0。监测脚本依赖 psutil 和 pynvml。下载并解析 Parquet 的第一步可在另一台联网的 CPU 主机上执行，本次用 Python 3.13.5 和 pyarrow 19.0.0，只需复制两份 `*.txt.gz`。原始语料、模型权重和临时文件不纳入版本库。

```bash
# 在 experiments/quantization/gptq 下执行，MODEL 指向原始 Qwen3-4B BF16
export MODEL=/path/to/Qwen3-4B
export LOCKS=/path/to/shared-lock-dir-with-venv
export GPU=0
source "$LOCKS/venv/bin/activate"
python data.py runs/data
python data.py runs/data --model "$MODEL"
python test_solver.py -v
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python toy.py

# 已有同源 FP8 权重及 conversion.json 时可跳过下一行
CUDA_VISIBLE_DEVICES="" python ../make_fp8.py "$MODEL" "$PWD/runs/fp8"

# LOCKS 指向与其他调度实验共用的锁目录，GPU 为 nvidia-smi 物理编号
bash run.sh "$GPU" runs/new "$MODEL" "$PWD/runs/fp8" "$PWD/runs/data"
python verify.py runs/new --write
```

两份导出分别在新目录中的 `rtn/` 与 `gptq/`。导出使用面向本次 vLLM 后端的 GPTQ v1 布局，GPTQ 和 RTN 两份检查点的格式相同。沿输入维每 8 项放进一个 int32，低位存最早一项。无激活重排，每 128 项共用一个 BF16 尺度，零点固定为 8，v1 文件写入 7。不同加载器对 `g_idx` 的要求可能不同，此处不存重排表。

## 从实现到核验

1. [数据与实验约定](PROTOCOL.md) 说明抽样和指标边界。先用 train 校准并保存两份检查点，再读 test 评分。
2. [求解器](solver.py) 构造阻尼矩阵并按 128 列分块更新。[单元测试](test_solver.py) 单独解一个逐步缩小的最小二乘问题，与分块算法逐码比较。还覆盖对角矩阵、退化列、整组零值和有符号位打包。
3. [模型流程](model.py) 每层按 QKV、O、gate/up、down 依次替换权重，用刚得到的量化激活校准下一组。对打包后的每个矩阵逐码回读，逐层核对分段执行与完整 Hugging Face Decoder 的输出。`toy.py` 用两层小模型在 CPU 跑完整流程，并用 Transformers 整模型的交叉熵核对评分入口。
4. [转换入口](quantize.py) 检查输入摘要，保存权重，重新加载四套权重评分。所有格式均还原为 BF16 后使用相同的 SDPA 与线性层。这里只比较权重变化。实际推理时的内核、激活精度、显存与吞吐见 [vLLM 联合对照](../kvcache/README.md)。
