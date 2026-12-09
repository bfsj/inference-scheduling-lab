# 首次访问的前缀试留

旧选择性策略要等第二条请求见过某个连续前缀，才允许把它从 GPU 写到 CPU。在访问顺序 A、B、A 中，如果 B 已把 A 的页挤出 GPU，第三条请求就可能重算 A。本实验让第一次访问也有很小的写入额度，检查花这部分带宽能否挽回首次回访。判断只使用本副本已经接纳的输入。[原策略与数据](../selective-spill/policy.md)

## 4 页如何借用原来的 32 个槽

每个副本仍有 32 个 CPU 槽。至多 4 个驻留页可以处于“试留、尚未恢复”状态，其余槽可以由成熟页占用。当没有试留页时，成熟页可以使用全部 32 个槽。候选分成以下两类。

- **试留候选**。在本副本最近 32 个成功接纳的不同请求中恰好见过一次。根页无祖先；后续页须在 CPU 中已有从根到前驱的完整链。尚有试留名额时优先用空槽，否则按现有 LRU 顺序寻找最早可淘汰的试留页。试留写入不能挤掉成熟页、CPU 换入已预留的页，或任何活跃试留页的祖先。无法满足时放弃这次写入。没有在观察窗口中见过的页仍然跳过。
- **成熟候选**。至少两个请求见过，继续检查替换后的祖先是否能在 GPU 或 CPU 连续命中。试留模式的 LRU 跳过本次在途保护项及活跃试留页所依赖的 CPU 祖先。真实 H2D 恢复得到 slot、generation、epoch、哈希和字节数吻合的回执后，试留页在原槽晋升为成熟页；第二次观察或仅在 GPU 命中不会晋升，也不会再复制一遍 KV。

两个副本分别计数。设 `n` 为当前成功观察的逻辑请求数，首次页在真正完成 D2H 后记录一次写入位置 `n`。满足 `n - 32 < 写入位置 <= n` 的条目最多 4 个，初始允许写 4 页。每个可运行 Qwen3-4B BF16 页为全层 36 MiB，因此**每副本任意连续 32 个接纳计数内，额外试留 D2H 最多 144 MiB**。同一计数位置的多次写入各占一份额度。额度由接纳推进，在高到达率下每秒写入可以更多。该上限只约束试留页，成熟页的 D2H 另计。路由探测、容量预判、同一 Sequence 的再次接纳均不增加额度。一次成功接纳过程中为了腾页产生的写入只看到前序请求的观察。[历史与额度实现](../../engine/trial_pages.py) · [分配、传输和晋升](../../engine/cpu_prefix_cache.py)

首次回访仍可能漏存。GPU 可能先回收子页、后回收其父页，此时子页缺少 CPU 祖先；也可能没有受保护项以外的试留叶子可淘汰，或四次写入额度已经用完。写入后的页也可能在回访前被淘汰。CPU 祖先链保护持续到该试留后代晋升或被淘汰，之后按成熟页规则管理。从其他副本来的回访无法访问这份 CPU 缓存。策略选择与试留计数均在真实 worker 接纳路径，离线汇总不参与在线决策。

## 计数边界

每个试留 generation 在完整测量窗内有三种结局：已真实恢复并晋升、未读便被淘汰、窗末仍未读。试留写入数等于三项之和。审计事件 `trial_store`、`trial_promote`、`trial_evict` 分别保留槽、代数、页哈希、当前请求及接纳计数。第一次恢复后同一 generation 还可能继续 H2D，多次读回只会晋升一次。第一次没能试留的页后来重新计算，沿用原来的 `computed_after_skip` 事件；该计数与同轮全批多算的 token、与反事实中能否得益是不同的量。

`policy_ns` 计入历史前缀哈希与观察、试留受害页和祖先检查，以及成熟候选的第二次连通性检查。写入后更新状态、真实搬运、记录审计事件、调度和等待均不包含在这项局部计时内，端到端回放会计入这些实际动作。`history_mem_bytes` 统计旧历史窗口的 Python 对象大小，未覆盖试留祖先元组、最多四个写入计数位置或诊断日志，不能据此声称总内存开销相同。试留链扫描的最坏工作量随该前缀的页深度增加，候选替换时最多扫描 32 个槽。

## 回归与复跑

在 Qulab 禁用 CUDA 的固定 nano-vLLM 与 JD_Pro 环境中进行了 33 个回归，全部通过。新试留测试用 BF16 的真实 CPU 张量复核 H2D 成功后各层内容、原槽同代晋升、同一逻辑请求重新接纳、取消后页引用清零、丢失恢复回执后禁用旧 epoch、试留写入限额与淘汰代数。端到端 HTTP/SSE 回归在原选择性策略上走同一个分配器入口。上述测试的数值结果与 GPU 性能测量分别归档。[测试日志](cpu-regression.log) · [新增测试](../../tests/test_trial_pages.py)

从仓库根目录执行以下命令。环境 `PY` 指向 JD_Pro 的 Python，`NANO_REPO` 为固定上游检出 `bb823b3e06983d71485a8e1f23715ebd87d98ef8`，`AIOHTTP_DEPS` 指向可用的服务依赖目录。

```sh
CUDA_VISIBLE_DEVICES=-1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 \
  PYTHONPATH=".:tests:$NANO_REPO:$AIOHTTP_DEPS" "$PY" -Bs -m unittest -v \
  test_trial_pages test_selective_spill test_cpu_prefix_cache test_tiered_study test_stream test_capacity_routing
```

本次运行目录为 `/data/optics/JD/SN/trial-cpu-lgmVzoc5`，解释器为 `/home/optics/miniforge3/envs/JD_Pro/bin/python`，两个依赖目录实际为 `/data/optics/JD/SN/nano-vllm` 与 `/data/optics/JD/SN/kv-serving-NhlsnZ/.api-deps`。对照远端 SHA-256 清单，GPU 打包的 5 个核心策略/服务源文件与 CPU 回归逐字节相同；6 个测试源文件和原始测试日志也已核对。在一个空临时目录运行下列命令可重查这 12 个摘要，`EVIDENCE` 设为本文件所在目录的绝对路径。[CPU 源码清单](cpu-source.sha256) · [实测 GPU 代码包](gpu/measured-sources.tar.gz) · [实测 CPU 用例](cpu-tests.zip)

```sh
tar -xzf "$EVIDENCE/gpu/measured-sources.tar.gz"
unzip -o "$EVIDENCE/cpu-tests.zip"
cp "$EVIDENCE/cpu-regression.log" trial-policy.log
sha256sum -c "$EVIDENCE/cpu-source.sha256"
```
