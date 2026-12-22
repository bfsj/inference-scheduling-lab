# 运行 vLLM 调度实验

## 无 GPU 时

从仓库根目录运行 `python -B verify.py`。只验证已有记录和控制逻辑，无需安装模型依赖。测试夹具包括合成工单、模拟模型输出的原生调度轨迹，以及供功能测试用的 CPU 小样。CPU 小样中的执行文件与权重路径改为示例名，时延没有进入 GPU 对照。

## 复跑服务

以下命令面向 Linux、Python 3.11 和有权限独占的 RTX 4090。测量时用 vLLM 0.32.0、PyTorch 2.13.0、Transformers 5.19.0、aiohttp 3.14.5。需要本地 Qwen3-4B 权重、对应 tokenizer、受支持的驱动和 NVML。GPU 服务在本机回环地址监听。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r native/requirements.txt
export MODEL=/path/to/Qwen3-4B
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_NVML_BASED_CUDA_CHECK=1
mkdir -p runs
```

| 实验 | 使用的设备 | 运行步骤 |
| --- | --- | --- |
| 原生、动态、通信余量 | 双卡 TP=2 | [通信校准、探针和服务](../experiments/tp2/README.md) |
| 固定 512 与动态选档 | 双卡 TP=2 | [三臂六轮](../experiments/mixed512/README.md) |
| 只扩到刚好能完成队首输入 | 单卡 | [四臂四轮](../experiments/stepfit/README.md) |

[window.py](window.py) 接收物理卡号，按指定顺序设置可见设备。它检查空闲时段并用本地文件锁协调共享同一锁目录的进程，运行中采集 NVML 数据。采样不能排除间隙内的短时任务，文件锁也不能阻止不使用同一把锁的作业。每次指定全新输出目录，保留中断或未通过监控检查的记录。

[slo_bench.py](slo_bench.py) 记录模型配置、调度选项、预热、请求和每一步分配。给定冻结输入，使用 BF16、eager、开启前缀缓存和分块预填充，上下文上限 1,024、最多 16 条活动序列。每个对照单元独立设置缓存盐，固定 4 条预热。客户端使用非空 SSE 事件计时，不能把一个合并事件平均拆成多枚带独立时间戳的 token。

[latency_scheduler.py](latency_scheduler.py) 在原生 V1 调度前暂时设置预算，用 `finally` 恢复。在已运行的序列中优先保留 decode。预算只适用于当前非投机、文本、FCFS 配置。单机策略文件由基准在单元之间切换，外部请求不能通过提示文本指定策略。

## 复核自己的回放

```bash
python -B native/slo_report.py runs/mixed512
python -B native/campaign.py runs/mixed512
```

审计会核对输入摘要、各臂运行顺序、计划与实际分配、请求返回和设备监控。若中断，可在第一条命令末尾加 `--prefix` 检查已完成的单元。这个入口读取本机新采集的完整运行目录。仓库里经过筛选的公开数据由各实验目录的 `verify.py` 单独读取。
