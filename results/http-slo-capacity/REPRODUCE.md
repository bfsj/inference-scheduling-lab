# 复算与重跑

## 从归档重算

从 Inference Scheduling Lab 仓库根目录执行以下命令。两项检查只使用 Python 标准库，包含 SQLite。第一项从客户端逐事件时间戳独立重算达标率、尾延迟、配对差及有效容量档，并检查每臂的逻辑页池初态。C 组还要逐条核对数据库中可重读的事件。

```sh
python -Bm checks.check_http_slo results/http-slo-capacity
python -Bm checks.check_http_slo_monitor results/http-slo-capacity
```

每个正式测量格在 `rounds/r轮次-rate速率-方式/`，轻载门禁单列于 `pilot/`。如有迟发重测，第二次带 `-attempt2` 后缀。目录内保存客户端逐事件时间戳 `client.json`、服务配置与空页状态 `case.json`。C 组另含 `events.sqlite` 原始数据库与 `journal.json` 逻辑快照。`grid.json` 保存执行次序、完整配对和运行时判断。`model.sha256`、`nano-source.json` 记录权重、分词器和固定引擎源码；`environment.json` 还记录工作进程、库版本及实际加载树的代码指纹。

## 重跑 GPU 实验

原机运行根目录为 `/data/optics/JD/SN/http-capacity-iZU1EGcq`。下列 Linux 命令在**新的空目录**创建同样的源码树并执行整次扫描。`ARCHIVE` 填本地该窗归档的绝对路径。固定版 nano-vLLM 用干净 Git 对象导出；原运行逐个核验了 19 个 `nanovllm/**/*.py` 的字节内容。

```bash
mkdir src pinned
tar -xzf "$ARCHIVE/http-sources.tar.gz" -C src
git -C "$NANO_VLLM" archive bb823b3e06983d71485a8e1f23715ebd87d98ef8 | tar -xf - -C pinned
bash "$ARCHIVE/measured-launch.sh"
```

补充 1 请求/秒时，使用 `low-rate-followup/` 中的快照和启动脚本，同样在新的空目录展开两棵源码树，在执行启动脚本前设置 `export HTTP_SLO_PROTOCOL_DIR="$PWD/src/results/http-slo-capacity/low-rate-followup"`。两窗各自执行上面两条离线检查，目录参数指向相应归档。

启动脚本默认使用原卡 UUID、原模型目录与原环境中的固定版依赖，输出到新建的 `data/`。脚本依次采集设备与存储信息、计算模型 SHA-256、冻结 64 条输入、进入监控门禁，然后启动模型和真实 HTTP/SSE 扫描。在其他设备或模型目录重跑时，记录替换后的设备标识、路径、驱动、软件和存储位置；SLO 成本包含本地存储的同步落盘与主机负载，运行时间会随环境改变。

### 计时与监测

`monitor/device.txt` 保存 PCI 地址及 UUID，`monitor/nvml.jsonl.gz` 保留从空载、模型预热、所有探针和正式格直到结束的样本。`monitor/monitor.json` 保存实际启动参数、子进程、退出状态及门禁结果。`monitor-coverage.json` 按客户端首个计划到达、最后一条响应和实际客户端结束时间与原始采样对齐。NVML 利用率采用驱动自己的积分区间；50 ms 是查询目标间隔，同卡短暂内核、间隔内已结束的短命进程和主机侧存储争用可能未单独归因。

模型一直驻留并使用 eager。每一格都重建调度器、HTTP 服务、请求编号和逻辑页表。物理显存中的旧字节只有通过有效逻辑页映射才可读取；每格开始显式检查 16 个页号均可用且前缀索引为空。4 条统一预热文本与正式文本没有完整共享前缀页。模型初始化时后端 `warmup_model()` 沿用仓库的 4096-token 配置；真实 HTTP 服务调度的每步总量上限三臂均为 128，逐次调用前断言，并在 `case.json` 中保存实际峰值。

公开包 http-sources.tar.gz 按原字节保留该窗执行用到的 HTTP 客户端、引擎、监控和协议。http-source-manifest.json 列出成员和公开包、原始完整快照各自的 SHA-256。environment.json 保留采集时整棵源码树的指纹，离线核对覆盖公开包中的执行源码。重跑时令 NANO_VLLM 指向含所列提交的 nano-vLLM 克隆，MODEL 和 PYTHON 指向本机权重与兼容解释器。原窗使用的卡 UUID 写在协议和启动脚本里，换卡时须在新的实验副本中同步更新两处，并单独记录新环境。
