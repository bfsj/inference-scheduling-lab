# 容量感知路由、接纳与 HTTP 验证

同一个 769-token 输入在两个副本各有 1、3 个连续匹配页时，空载选后者，剩余 prefill 从 513 个 token 降至 1 个。单独增加长匹配副本的未完成工作，或者让它只剩 3 个可分配页，选择均翻转。[确定性样例与实际分配表](examples.json)

| 固定同一输入 | 副本 0 / 1 的空闲页 | 副本 1 的排队工作（等价输入 token） | 新路由结果 | 实际分配时复用的页数 |
|---|---|---:|---|---:|
| 两个副本空闲 | 6 / 6 | 0 | 副本 1 | 3 |
| 副本 1 增加两条未完成 decode | 6 / 4 | 738 | 副本 0 | 1 |
| 副本 1 固定占用三页 | 6 / 3 | 0 | 副本 0 | 1 |

表中三个场景使用真实的固定版本分配器，数据是 CPU 侧路由与分配行为，没有执行模型。第三行特意保留副本 1 的三页匹配缓存，另外固定三个空白页。三页匹配都处于零引用状态，接纳时要占用三个空闲位，剩余输入还要一页，因此不能立即接纳。

## 路由与等待

- 仍可选 `--router work`。它使用首个 256-token GPU 页及既有工作量估计。新选项 `--router capacity` 从完整输入构建链式哈希并逐页核对 token，在第一次不匹配时停止。末块始终由 worker 重新计算以产生 logits。
- 已被引用的匹配 GPU 页可直接共享，回收队列中的匹配页或从 CPU 恢复的页都要占可分配位。在途写入覆盖的页及搬运中的物理页不能作为 GPU 命中。队列中已分配到该卡但尚未取得页表的请求先占预算，并沿用运行中 decode 的跨页预留。
- 在能放下请求的副本中，按剩余 prefill 加排队工作的估计选择。沿用 `work` 的 decode 权重 16、估计上限 24 token。当前估算把 CPU 页视作可省下的计算；没有按每页搬运毫秒给 CPU 命中定价。
- 所有副本都暂时放不下时，请求留在入口 FIFO。取消或某个 worker 完成后重试队首，后来的小请求不会越过队首。HTTP 使用原活动数上限（默认 128，包含未分配请求），超限返回 429。逐步回放受固定轨迹长度和原 300 秒全程超时约束。FIFO 可能产生队首阻塞。
- 新旧路由和 CPU 缓存开关相互独立。审计时 worker 在成功执行后返回实际收到的 `num_cached_tokens` 和完整缓存页的物理编号；与调度器的 GPU/CPU 分配来源和 CPU 换入确认对账。回放 `rows[].route` 保存队首等待、选择时的可见信息，`admissions` 分开记录首次分配及抢占后再分配。CPU 关、旧策略、无审计的历史调用继续使用原 worker 消息格式。

## 真实模型 HTTP 冒烟

Qulab 单张 RTX 4090，物理卡 1，Qwen3-4B/BF16，固定 nano-vLLM `bb823b3`，GPU 池 4 页、CPU 池 8 页、每步预算 128 token。四条不同前缀的 HTTP 请求完成后再次提交第一条。路由器估算 GPU 0 页、CPU 1 页，worker 实际从 CPU 恢复 1 页、读取已缓存 256 个 token，剩余 prefill 为 1 个 token。随后在另一条 SSE 请求的首个 token 后断开，服务记录一次取消，后续请求成功。最终完成 6 条、取消 1 条、固定页 0、空闲页 4。[HTTP 事件、指标、路由估算与 worker 回执](http-capacity.json)

开测前连续观测至少 15 秒空闲；NVML 共 704 个采样点，最长间隔 167.15 ms，未检测到组外计算进程，监控器正常退出。采样不能排除采样间隙中的短活动。此冒烟检验端到端功能，不能用来估计双卡吞吐。[设备与监控原件](http-monitor/)

在仓库根目录，使用既有 Linux 模型环境并将固定版本的 nano-vLLM 加入 `PYTHONPATH` 后可复核。

```sh
python -m experiments.route_examples
python -m unittest discover -v
python results/capacity-tiered/routing/monitor.py "$GPU_UUID" http-monitor-new -- python -m experiments.http_capacity_smoke --model "$MODEL" --out http-new.json
```

已在无可见 GPU 的 Qulab 依赖环境执行 57 个仓库测试，全部通过。仓库测试中的双路由 CPU 换入对照使用真实 Pipe 和简化的 CPU KV 张量；上面的真实 CUDA 服务另作验证。[完整 CPU 回归日志](regression.log)

[执行源码 SHA-256](source.sha256) 保存远端实际读取的字节指纹。此次打包的 `experiments/replica_bench.py` 是 CRLF，其余八个文件为 LF。Git 检出时使用其他换行设置会改变字节指纹。
