# 换出条件及回归范围

旧工单的[页账本](../capacity-tiered/page-ledger.json)在 8 页、24 页压力下分别记录 1,329 和 1,115 次 D2H，未再读数分别为 984 和 772。总数 2,444 和 1,756 覆盖原实验中两套路由及多个轮次。该统计在观察期结束后计算，在线程序只读取过去已接纳的请求。

## 参数从哪里来

原 [128 条工单](../capacity-tiered/trace.jsonl)包含 64 个单次请求、16 个各出现四次的会话。按原始到达顺序，相邻两次会话访问之间相差的请求数中位数是 32，最小 10、最大 60，48 次回访中 25 次间距不超过 32。由此预设每副本保留最近 **32 个已接纳的不同逻辑请求**，同一链式页至少出现 **2 次**才有资格写入 CPU。这个尺度选自开发工单；路由后各副本的局部复用距离会改变，32 并非通过外部流量选出的最优值。短、长公共前缀共用一条判定。

## 在线决定

1. 每个副本分别维护请求窗口。成功分配页表后，记录该请求原始输入的前 `(input_length - 1) // 256` 个完整页。不要求这些页之前命中过。链式哈希来自固定上游 BlockManager，页内容与前驱共同决定身份。输入恰好整除时，也保留最后一页给模型重新计算。
2. 新请求进入窗口时移除最老请求的贡献。路由探测、容量检查、部分 prefill 不修改窗口，同一个已接纳的 Sequence 抢占后重新分配时也不刷新窗口。本次接纳为了腾出物理页而触发的换出，看到的是此前已经成功接纳的历史。窗口只服务准入；可选的事件审计不参与任何在线判断。
3. 即将回收的 GPU 页必须完整、无活动引用，并通过原有的重复和保护检查。CPU 满时仍按原 LRU 选择可替换项。选择性策略先查近期出现次数，再逐级检查祖先是否仍驻留在有效 GPU 页或 CPU 槽。判断计入这次即将被回收的 GPU 页、CPU 槽和在途页。通过后沿用原 D2H 路径和发布回执，恢复沿用旧 H2D、字节与 epoch/slot/generation 检查。
4. 祖先检查保证该次新写入的页可以从首块连续到达。后续其他请求仍可驱逐祖先并暂时遮住一个原本可达的后页。该后页继续按原 LRU 淘汰；读请求绝不会越过缺口直接复用。这一约束有单独的“先存子页、后驱逐祖先”用例。

`spill_audit=True` 时，回放还记录一个较窄的计数 `skipped_then_recomputed_tokens`。一个被跳写的哈希在后续成功计算并发布后计一次，成功写出则撤销相应待观察标记。它描述观察到的事件顺序；同一页若采用全写也可能在回访前被淘汰。归因需另对照同接纳顺序、同副本与容量的全写账本。该诊断所用的事件列表与集合单列，不属于选择性策略常驻的窗口空间。

`policy_ns` 累计高精度主机时钟测得的请求观察（含链式哈希）及逐页写入判定时间，不包含 PCIe、日志和归档；`history_mem_bytes` 用 CPython 对象大小估算窗口结束时可达的策略容器，去重共享对象，`peak_history_keys` 是整个窗口的峰值独立键数。内存值不能解释进程 RSS 或 Python 分配器高水位。

## 回归

Qulab 的固定版本 nano-vLLM 与 JD_Pro 环境，隐藏 GPU 后共 **28/28** 项通过。[完整日志](policy-regression.log) · [新增用例](../../tests/test_selective_spill.py)

真实环回 HTTP/SSE 测试给工作副本按顺序发送 5 条请求，使用固定 token 回调代替模型，真实创建 CPU 张量页并运行 HTTP 服务、调度和换出判定，检查一次 D2H、一次 H2D、全部 5 个请求结束、零取消。另一项测试使用分层 BF16 张量，逐值检查换回后两次使用的目标页。既有回归另外覆盖 slot/generation 重用、worker 回执丢失、共享页引用、断连和重复分配；旧模型测得的全层内容校验在[单卡归档](../cpu-prefix-tier/README.md)。这些 CPU 回归不提供 GPU 端到端性能。

从测试源码副本根目录运行，`NANO_REPO` 为固定 nano-vLLM 路径，`AIOHTTP_DEPS` 为现有服务依赖目录。

```sh
CUDA_VISIBLE_DEVICES=-1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 \
  PYTHONPATH=".:tests:$NANO_REPO:$AIOHTTP_DEPS" "$PY" -Bs -m unittest -v \
  test_selective_spill test_cpu_prefix_cache test_tiered_study test_stream test_capacity_routing
```

实际目录为 `/data/optics/JD/SN/spill-regression-OPnLwqoP`，解释器为 `/home/optics/miniforge3/envs/JD_Pro/bin/python`，依赖目录分别为 `/data/optics/JD/SN/nano-vllm` 与 `/data/optics/JD/SN/kv-serving-NhlsnZ/.api-deps`。准备过程中第一次缺少复核模块和服务依赖，第二次把不兼容的用户包整体加入导入路径；最终使用项目既有的独立 HTTP 依赖目录。上面 28 项均在修正环境后实际执行。
