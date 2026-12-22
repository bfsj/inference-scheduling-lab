# TP=2 混合长短输出服务容量对照

在同一 vLLM 0.32.0 推理服务内，用同一组 64 条合成工单观察默认调度、原生自适应限长、固定 512 混合步预算与按需收尾（stepfit）的变化。输入到达率、达标请求/秒与全模型输出 token/s 单列。短轨迹只给实测档位，期间没有持续稳定性试验。

[实验设计及过渡档规则](PROTOCOL.md) · [实测报告](tables/REPORT.md) · [每轮结果](tables/cells.csv) · [同轮配对](tables/pairs.csv) · [策略自对照](tables/self.csv)

## 离线复核

在本目录执行，使用 Python 3.11 标准库，无需模型、GPU 或联网。

```bash
python -B capacity.py
python -B -m unittest test_capacity
```

复核脚本先检查文件摘要，再从 `replay.zip` 解出本次观测。它重新计算工单到达、完成与逐 token 账本，对照缓存和调度决策，核对双卡归属及每格有效性，最后按协议复算所有表格。运行 `python -B capacity.py --write` 还可在 `tables/` 生成 requests.csv、adaptive.csv 和 forks.csv。三者分别给出逐请求时间、原生自适应阈值与分配、两次输出首处分叉的 token 位置和 ID。导出时会重写生成表格。

公开包保留模型、引擎版本和源码摘要，逐轮工单、预热、校准、SSE 时刻、生成 token、每步分配与命中数、运行监控各自独立保存。设备 UUID、进程和线程标识采用稳定别名，移除了机器路径、端口与原始进程名。公开材料可复算监控与计分结果，不能从别名推断真实硬件序列号。该实验从获准使用的租机直接启动，未记录起跑前空闲基线。

## 重新采集

Linux 双卡环境，依赖见 requirements.txt。入口读取上级目录 venv 和上两级目录 models/Qwen3-4B，也可设置 VENV、MODEL、LOCKS。运行前请确认独占时段，本入口仅用同项目文件锁，不等 GPU 空闲。

```bash
bash run.sh new01 0,1
python -B capacity.py new01 --write
```

脚本先检验权重、tokenizer 及上游调度器源码摘要，运行时通过记录器调用原生 AsyncScheduler。每格使用独立缓存盐，结束后按实际触发核对限长。四策略使用同一套采集钩子，原生对照保留这些钩子的开销。新数据保存在 results/new01、logs 与 tables/new01，原有公开档案保持不变。来自不同服务实例的结果不能直接合并。
