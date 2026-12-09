# 试留页恢复后的 HTTP 断连与回收

从真实环回 HTTP 接口发起 5 次请求。第 3 次请求从 CPU 试留槽恢复了 256 token 前缀，收到第一个 SSE token 后断开 TCP 连接。在途 decode 返回前，两张逻辑设备页各保留 1 个引用；返回后两页均可再次分配。后续两个请求全部收到 `token` 和 `done`。最终为 4 次完成、1 次取消、0 次活跃。[用例](../../../tests/test_trial_http.py) · [原始记录](run-pinned.log)

| 请求 ID | 输入和动作 | 核对的结果 |
| --- | --- | --- |
| 0、1 | 先发 A，再发 B。两者各含 257 个相同的 token，输出上限各 1。 | B 占用物理页时将 A 的首个整页放入试留槽 0，代数 1。host 张量与 A 的期望字节逐项相等。 |
| 2 | 再发 A，输出上限 8。收到首 token，等后续 decode 进入受控等待，再关闭客户端连接。 | 分配器报告从 CPU 恢复 1 页，计入 256 个已缓存 token。恢复后整页摘要与 A 相符，试留页晋升 1 次。服务记下取消时引用仍为 `[1, 1]`。让在途工作返回后引用为 `[0, 0]`，等待与运行队列均为空。 |
| 3、4 | 依次发 C、A，输出上限各 1。 | 两次 SSE 正常结束。请求 4 从原 CPU 槽和代数再次恢复 A。全程 A 写出 1 次，读取 2 次。两次目标物理页在恢复前的内容均与 A 不同，两次恢复后的摘要均与 A 相同。 |

覆盖范围为 HTTP/SSE 连接、真实调度/引用计数、试留与晋升、同进程 `WorkerPageStore.handle` 的完整张量复制。每个张量页为 16,384 字节，含 K/V、2 层、256 位置、2 个 KV 头、每头维度 2，元素为 int32。测试在 CPU 内存中放置确定性的 KV 内容，用可控的推理回调复现“收到断连时工作仍在途”。日志的 D2H/H2D 是协议方向。Qwen 模型、CUDA/PCIe 传输、多进程 IPC 与硬件异步时序须另由相应的 GPU 场景覆盖。

## 复测

在 KV Lab 仓库根目录运行。使用 Python 3.11.16、aiohttp 3.13.5、PyTorch 2.11.0+cu128、tokenizers 0.22.2、transformers 4.57.6。将 `NANO_REPO` 指向 nano-vLLM 干净检出 `bb823b3e06983d71485a8e1f23715ebd87d98ef8`，`AIOHTTP_DEPS` 指向附加依赖目录（已安装到环境时可省略该路径），`PY` 指向解释器。应看到 1 个用例的 `ok` 和完整传输 JSON；仅出现 `skipped` 表示缺少依赖。

```sh
CUDA_VISIBLE_DEVICES=-1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 \
  PYTHONPATH=".:tests:$NANO_REPO:$AIOHTTP_DEPS" "$PY" -Bs -m unittest -v test_trial_http
sha256sum -c results/trial-spill/http-cpu/source.sha256
```

实测目录为 Qulab 的 `/data/optics/JD/SN/trial-http-YX0yxAPr`，解释器为 `/home/optics/miniforge3/envs/JD_Pro/bin/python`，附加依赖为 `/data/optics/JD/SN/kv-serving-NhlsnZ/.api-deps`。先在既有 nano-vLLM 工作树运行一次，再用相同命令指向由该 commit 的 `git archive` 导出的 `pinned/` 运行一次。两次均通过，整页摘要一致。日志中的 epoch 是启动时生成的随机标识。[既有工作树日志](run.log) · [干净上游日志](run-pinned.log) · [实测 KV Lab 源码摘要](source.sha256)
