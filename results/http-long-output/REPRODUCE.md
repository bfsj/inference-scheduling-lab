# 复核与重跑

从仓库根目录执行以下命令可以从 HTTP/SSE 原始记录复算。第一项检查还会读取同级 `../http-slo-capacity/` 中历史全短输出对照档。逐请求的生成 token ID、到达、发出请求头、接收各 token、终止时间及 EOS 原因在 `rounds/<格>/client.json`。每格的 `case.json` 保存服务启动配置、缓存初态、步预算峰值和结束时的页池状态。

```bash
python -Bm checks.check_long_output results/http-long-output
python -Bm checks.check_http_slo_monitor results/http-long-output
```

原机运行根目录为 `/data/optics/JD/SN/http-long-output-4MbNZF9i`。在同一 RTX 4090 和 Qulab 环境重跑时，将 `ARCHIVE` 设为本归档的绝对路径，从新的空目录执行下列命令。

```bash
mkdir src pinned frozen
tar -xzf "$ARCHIVE/http-sources.tar.gz" -C src
git -C "$NANO_VLLM" archive bb823b3e06983d71485a8e1f23715ebd87d98ef8 | tar -xf - -C pinned
cp "$ARCHIVE"/{trace.json,protocol.json,PROTOCOL.md,nano-source.json,model.sha256} frozen/
cp "$ARCHIVE/http-sources.tar.gz" ./measured-sources.tar.gz
bash "$ARCHIVE/measured-launch.sh"
```

启动脚本用 SHA-256 复核实际模型分片、配置和分词器，再经过独立空载门禁。每格的真实 HTTP 客户端、`run_case`、服务与 worker 使用短输出容量实验归档内的同一份代码，独立入口只负责编排长短预算、配对和可观察重叠的补测条件。模型每次按实际输出运行，SSE 每发一个 token 都保留接收时刻。输入分布、请求率、输出上限和自然 EOS 共同决定结果的适用范围。

公开包 http-sources.tar.gz 按原字节保留该窗执行用到的 HTTP 客户端、引擎、监控和协议。http-source-manifest.json 列出成员和公开包、原始完整快照各自的 SHA-256。environment.json 保留采集时整棵源码树的指纹，离线核对覆盖公开包中的执行源码。重跑时令 NANO_VLLM 指向含所列提交的 nano-vLLM 克隆，MODEL 和 PYTHON 指向本机权重与兼容解释器。原窗使用的卡 UUID 写在协议和启动脚本里，换卡时须在新的实验副本中同步更新两处，并单独记录新环境。
