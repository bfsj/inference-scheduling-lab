# FAST’25 匿名轨迹与 GPU 回放窗口

使用 Mooncake FAST’25 的 conversation、toolagent 两份 JSONL。上游记录到达毫秒、输入和输出长度、按 512 token 划分的匿名前缀块 ID。这里保存冻结窗口、派生账本和完整原件的 SHA-256。全量回放从固定提交取得两份 JSONL，先核对原始字节再重建账本。两个数据集分别从空状态回放，ID 空间相互隔离。[上游固定提交与字段说明](https://github.com/kvcache-ai/Mooncake/blob/8cdb4290380e2854cbb73b49fa0fccfcde93d497/FAST25-release/README.md) · [文件摘要、长度和完整覆盖率](manifest.json)

| 指标 | Conversation | Toolagent |
|---|---:|---:|
| 全量请求数 | 12,031 | 23,608 |
| 全量输入 / 输出 token | 144,793,823 / 4,122,048 | 202,940,084 / 4,299,817 |
| 源文件有效时间区间（ms） | 0–3,536,999 | 0–3,536,999 |
| 不同完整 512-token 前缀块路径 | 170,899 | 159,983 |
| 一一对应的有序 256-token 子页身份数 | 341,798 | 319,966 |

## 匿名数据能支持哪些比较

每个源文件内，同一完整 512-token 块身份固定映到两页不同的 256-token 伪输入。每半页的头部显式编码数据集、类型、上下半页和原 ID，因此两个不同源块无法偶然共享上半页。其余位置使用 SHAKE256 生成固定 ID。真实引擎按前面所有页及当前页的 token 内容计算链式哈希。离线账本使用单独的 128 位链式标识，逐边对照原始前缀树，核实全部完整源块及其两页之间的一一映射。在 GPU 原始窗口上另外直接从实际合成 token 字节重建前缀树，逐页与符号标识核对。

原输入末尾不满 512 的匿名块按本行独有内容处理，保留原始长度，即使其中有 256 个完整 token，也不会因两个匿名尾块外观相同而凭空推断半块共享。这是一种保守约定，可能漏掉原文中实际存在的半块共享。末尾完整的 256-token 页在本次读取时按引擎规则重算以产生 logits；计算完仍可供下一条更长的输入命中。输出使用每个请求专属的固定 token，数量等于原输出长度，取值范围与输入分离。它保留输入、输出的长度和确定的公共前缀关系，无法重建原模型的语义或回答质量。[映射实现](../../../experiments/mooncake_trace.py) · [七项边界与手算测试](../../../tests/test_mooncake_trace.py)

完整到达顺序还保留在每份 `*-reuse.jsonl.gz` 中。每行为 `[源行号, 原始到达毫秒, 以前出现过的最长连续前缀页数, 距该前缀上次出现的毫秒数]`。覆盖只统计可以从完整 512-token 块证明的复用，并排除本次必须重算的末页。初次访问间隔为 null，同一时间戳的较早行也可作为历史，间隔为 0。这里观察的是先前到达过的请求；真实 worker 的命中需要此前 KV 已计算完成且仍可取用。两者分别统计。

## GPU 子集的覆盖和偏差

在查看策略命中或耗时前选定每份原件最早 32 条，并保留第 32 条同一毫秒的全部请求。两份都不跳过或补选后面的时间段。窗口按源行号工作，首条到达归零，不缩放时间。硬件配置为每副本 160 个 GPU 页，CPU 启用臂每副本 32 页，有效 `input+output` 不超过 40,960。可执行请求保留全部输入与输出，超限行保留原 ID 与到达时间并计入容量拒绝。[选窗协议](window-rule.md) · [两套 GPU 入口消费的窗口记录](conversation-window.jsonl) · [Toolagent 窗口](toolagent-window.jsonl)

| 窗口 | Conversation | Toolagent |
|---|---:|---:|
| 时间区间（ms） | 0–9,000 | 0–3,000 |
| 原始 / 可执行请求数 | 38 / 36 | 37 / 35 |
| 原始 / 可执行输入 token | 500,614 / 367,523 | 454,386 / 321,295 |
| 原始 / 可执行输出 token | 13,883 / 13,216 | 10,489 / 9,822 |
| 已证实的前缀复用 token（原 / 可执行） | 18,944 / 17,920 | 61,440 / 60,416 |
| 受硬件容量限制的原行号 | 12、26 | 17、37 |

原始时间窗分别仅占两份完整轨迹请求数的 0.32% 和 0.16%。窗口内保留的请求数约 95%，但输入 token 只保留 73.4% 和 70.7%，因为被拒的两行很长。按所有早到行测得的已知复用和仅按可执行历史得到的已知复用分类，各自保存在窗口中。Conversation 可执行请求中 35/36 已见过至少一个可证明的公共页，Toolagent 为 32/35，冷请求 P95 的样本尤其少。

## 独立核对页账本

在 CPU 上运行固定版 nano-vLLM 的实际页分配器、旧 work 路由与两级缓存管理器，用小型 CPU K/V 张量执行原始搬运函数。让每条请求完成后再处理下一条，与同样串行的离线账本在每个请求结束时核对副本去向、命中层级、空闲页号的 FIFO 顺序、D2H/H2D 页数、未读写入与 CPU 驻留量。两个窗口每个可执行请求、每种策略均相符。运行时把 CUDA 设备隐藏，数据只检验页生命周期。

另用三个 GPU 槽、两个 CPU 槽做五条可手算的请求。五条均为 513 输入、1 输出，前 512 token 的块依次为 A、A、B、C、A。旧路由让两个 A 首先落在副本 1，B 进副本 1 驱逐 A 的两页，C 进副本 0，最后一条 A 回副本 1 恢复。全存有 4 次换出、2 次换入，选择性有 2 次换出、2 次换入，CPU 关闭时均为零。真实分配器和模拟器对每一步的结果相符。[实跑日志](serial-cpu.log) · [实跑源码](serial-sources.zip) · [指纹](serial-source.sha256)

从仓库根目录执行以下命令。第一条下载固定版本的完整原件，在临时目录重算访问间隔和选窗关系。已有两份 JSONL 时可加 `--cache DIR` 离线执行。

```sh
python -B -m checks.replay_mooncake_sources
python -B -m unittest tests.test_mooncake_trace -v
```

若需重新从上游获取并生成轨迹，指定一个新输出目录，运行 `python -B experiments/mooncake_trace.py --out /tmp/mooncake-rebuild`。也可通过 `--cache` 指向已下载的两份原始 JSONL。CPU 分配器回归的实测工作目录为 `/data/optics/JD/SN/moon-serial-47TONM6d`，nano-vLLM 提交为 `bb823b3e06983d71485a8e1f23715ebd87d98ef8`。实际命令如下。

```sh
CUDA_VISIBLE_DEVICES='' PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 PYTHONPATH=/data/optics/JD/SN/nano-vllm /home/optics/miniforge3/envs/JD_Pro/bin/python -Bs -m checks.check_mooncake_serial results/selective-spill/trace
```
