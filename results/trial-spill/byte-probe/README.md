# 单页试留的字节审计

这个用例检查第一次访问 A 留下的前缀，是否能在 GPU 物理页被覆盖后，从 CPU 准确搬回。选用与单卡旧实验相同的种子 918 和输入。A 有 273 个 token，其中 256 个构成完整前缀页；独立的压力请求有 785 个 token，占满模型的 4 张 GPU 页。CPU 池容量为 32 页。两种路径均在同一 worker 上执行，分别从空的逻辑页表开始。

1. 用原有单卡入口运行 A→A，在 GPU 热命中的回访上记录 4 个贪心预测，以它们作为固定历史的共同输入。
2. 用试留策略运行 A→压力请求→A。预置、压力覆盖、恢复 RPC 写回前后，以及回访结束时，分别从 worker 读取物理页内容并计算 SHA-256。用 `page_hash / epoch / slot / generation` 对上试留写出、真实恢复及原槽晋升。
3. 检查两臂每一步的模型预测及试留臂结束时 4 个 GPU 页的引用计数。逐次 digest 会引入同步与拷贝，这个用例用来验证正确性。传输性能与达标吞吐请查看主实验。

## 实测结果

Qulab 物理卡 1 的 RTX 4090 完成 1 个固定输入用例，目标页在槽 0、代数 1 写出一次、换回一次。每次的 37,748,736 字节均由 worker 回执确认，覆盖 36 层、K/V 双侧、256 位置、8 KV 头、每头 128 个 BF16 元素。试留页在原槽晋升一次，四个物理页的引用最终均为 0。下表为摘要首尾各 8 位，完整值和每步记录见 [record.json](record.json)。

| 读取 worker 页内容的时点 | SHA-256 |
| --- | --- |
| A 预置后、热回访后 | `6beaf234…326b5c08` |
| 压力请求覆盖 A 原物理页后、H2D 写回前 | `6bf67271…b3876769` |
| 试留 H2D 回执后、四步回访后 | `6beaf234…326b5c08` |

热命中臂和试留恢复臂分别命中 1 个 GPU 页和 1 个 CPU 页。四步固定历史的真实模型 argmax 均为 `[198, 220, 16, 13]`。独立执行离线复核时 8 项检查全部通过。

门禁启动前基线覆盖 15.05 秒，302 个基线样本均为 0% GPU 利用率。全窗共 696 个样本，目标间隔 50 ms、最大实测间隔 266.49 ms。监控范围内未检测到组外计算活动；可见 Xorg 图形进程，活动记录中有非零利用率的均归属于测试 worker。卡处于 Default 模式，短于采样窗口或 NVML 未上报的活动仍可能遗漏。[原始采样](window/nvml.jsonl.gz) · [设备](window/device.txt) · [门禁与退出状态](window/monitor.json) · [运行日志](window/job.log)

## 复跑

独立临时目录内放置 KV Lab 的 `engine/`、`experiments/`、本目录的 `probe.py` 和 [既有单卡监控器](../../cpu-prefix-tier/monitor.py)。使用固定 nano-vLLM 上游提交 `bb823b3e06983d71485a8e1f23715ebd87d98ef8`、Qwen3-4B BF16 权重，以及项目的 Flash Attention 与 CUDA 依赖。监控器为子进程绑定目标 GPU 的 UUID，因此内部 worker 始终选逻辑卡 0。以下为 Qulab 工作目录和运行参数。复跑时使用新的监控目录和输出文件名。

```sh
cd /data/optics/JD/SN/trial-byte-8qbpwS05
export PYTHONPATH=".:pinned:/data/optics/JD/SN/kv-serving-NhlsnZ/.api-deps"
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
PY=/home/optics/miniforge3/envs/JD_Pro/bin/python
"$PY" -Bs monitor.py GPU-525e2e74-7f40-caf7-ad9f-bf067ed324b4 window -- \
  "$PY" -Bs probe.py --model /data/optics/JD/SN/models/Qwen3-4B --output record.json
```

仓库根目录可用标准库重新比对归档中的页摘要、传输身份、预测和回收情况。

```sh
python -B results/trial-spill/byte-probe/probe.py --verify results/trial-spill/byte-probe/record.json
```
