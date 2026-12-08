% Prefill ITPS Loss

## sglang 0.5.23

### GLM 5.2/5.3

**L1 only**

```
CTX            0     0.5     0.6     0.8     0.9    0.95
64         89919  168396  204434  363837  587014  903056
Results saved to cache_hit_test.csv

CTX    EXPECTED     TOTAL     HOST   DEVICE
64     0                0        0        0
64     0.5            0.5        0      0.5
64     0.6         0.5977        0   0.5977
64     0.8         0.7969        0   0.7969
64     0.9         0.8984        0   0.8984
64     0.95        0.9492        0   0.9492
```

**L2 layer first + kernel**

```
CTX            0     0.5     0.6     0.8     0.9    0.95
64         90112  167059  204127  353379  564755  733643
Results saved to cache_hit_test.csv

CTX    EXPECTED     TOTAL     HOST   DEVICE
64     0                0        0        0
64     0.5            0.5      0.5        0
64     0.6         0.5977   0.5977        0
64     0.8         0.7969   0.7969        0
64     0.9         0.8984   0.8984        0
64     0.95        0.9492   0.9492        0
```

**L2 page first + kernel**

```
CTX            0     0.5     0.6     0.8     0.9    0.95
64         90173  168067  204623  352297  568457  807737
Results saved to cache_hit_test.csv

CTX    EXPECTED     TOTAL     HOST   DEVICE
64     0                0        0        0
64     0.5            0.5      0.5        0
64     0.6         0.5977   0.5977        0
64     0.8         0.7969   0.7969        0
64     0.9         0.8984   0.8984        0
64     0.95        0.9492   0.9492        0
```

## 损耗分析

本次分析比较 **64K prompt、64K 新 token chunk、L2 page_first + kernel、KV cache sharding** 下的无命中与约 90% 命中。结论不是“缓存命中没有收益”，而是：**跳过历史 token 的重算后，历史 KV 重建、indexer 和请求级缓存管理仍然要做，且调度工作大量暴露在两次 forward 之间。** 主 MoE GEMM / dispatch / combine 不是这两份 trace 中明显退化的主项。

命中时，每个请求只计算约 6K 新 token，一个 chunk 可容纳约十个请求。新 token 总数基本不变，但完整上下文和请求数增加；这同时影响通信、indexer 输入以及 CPU 管理，而不是只增加一次 H2D。

两次 `run_batch` 之间各项操作的功能、请求/地址/KV 内容的区别，以及 checkpoint、release、ownership 和逐层提交的完整流程，见 [Prefill Batch 控制流程](./prefill_batch_control_flow.md)。本页保留测量与损耗归因，不重复展开概念。

#### 先区分总 ITPS、uncached ITPS 和理想基准

上面的原始表取自 benchmark 的 `input_throughput`，按**完整 prompt token**计吞吐，不能直接视为本批实际计算的新 token 吞吐。用实际命中率 `h` 可近似换算：

```text
uncached ITPS ≈ total ITPS × (1 − h)
理想 total ITPS ≈ 无命中 total ITPS / (1 − h)
```

后一个公式只是一条“单位新 token 成本不变、没有新增管理/读取成本”的线性基准，不是高命中率负载必然能达到的硬件上限。使用表中四位小数的实际命中率 `h = 0.8984`：

| 模式 | 无命中 ITPS | 90% 档 total ITPS | 换算 uncached ITPS | 相对线性基准的损失 |
|---|---:|---:|---:|---:|
| L1 only | 89,919 | 587,014 | 约 59,641 | 约 33.7% |
| L2 layer_first + kernel | 90,112 | 564,755 | 约 57,379 | 约 36.3% |
| L2 page_first + kernel | 90,173 | 568,457 | 约 57,755 | 约 35.9% |

L2 page_first 的线性基准约为 **887,530 total token/s**，实测为 568,457。另一方面，其吞吐仅比同表的 L1 only 低约 **3.16%**。**不能把整体约 35.9% 的线性基准损失全部归因于 L2 load：L1 命中也有显著损失。** 这 3.16% 也不是纯 H2D 成本的隔离测量，需要固定 batch 和缓存驻留状态做进一步 A/B。

以下 profile 是独立的小样本测量，不能把其中的 kernel 时间比例直接当作这张 benchmark 表的损失百分比分解。

#### 总体：forward 约慢 115 ms，整批周期约慢 262 ms

| 指标 | 无命中 | 90% 命中 | 差值 |
|---|---:|---:|---:|
| CPU `scheduler.run_batch` 范围，平均 | 779.70 ms | 894.75 ms | +115.05 ms |
| Forward GPU span，平均 | 782.25 ms | 897.07 ms | **+114.82 ms** |
| Forward 归属工作 GPU busy，平均 | 699.91 ms | 801.73 ms | +101.82 ms |
| 相邻 forward 的 GPU gap | 27.10 ms | 164.50 ms | **+137.40 ms** |
| Run 开始到下次 run 开始，中位数 | 809.19 ms | 1071.20 ms | **+262.01 ms** |

GPU span 是本批归属操作首尾的时间范围，busy 是操作区间并集，包含该批发起的通信；不是纯模型算术时间。CPU phase、GPU span、busy 有重叠，不能相加。只比较 `new_tokens=65536` 的批次，命中第一批 GPU span 为 **906.64 ms**，比无命中均值约慢 124 ms。

### 损耗一：新增历史 prefix AllGather，不是新 token gather 变大十倍

当前 CP 计算会 gather 新 token 的 KV；同时 KV sharding 把历史 KV 存在各卡分片中，attention 读取前还要把历史 prefix 重建到 scratch。两条路径必须分开：

| 路径，kernel duration 求和 / batch | 无命中 | 90% 命中 |
|---|---:|---:|
| 新 token / hidden-state AllGather | 23.56 ms | 21.57 ms |
| **历史 prefix AllGather** | **0 ms** | **86.29 ms** |
| 两路合计 | 23.56 ms | 107.86 ms |

对于 65536 新 token，latent KV 的新 token gather 都是每卡输入 `[8192, 576] Byte`、输出 `[65536, 576] Byte`，即贡献 4.5 MiB、每卡输出 36 MiB。命中第二批新 token 更少，这一路还略小。

新增的是 `page_interleave_pool.py` 的 `_prefetch_layer()` → `pynccl.all_gather()`，在独立 gather stream 上重建历史缓存。命中第一批的历史 gather 规模为：

| 缓存 | 每卡贡献 | 每卡 gather 输出 | 每批次数 |
|---|---:|---:|---:|
| Latent KV | 44.86 MiB | **358.88 MiB** | 78 |
| Indexer K + scale | 10.28 MiB | **82.24 MiB** | 21 |

它对应约 **653312 个历史 prefix token**，所有层每卡逻辑输出累计约 **29.02 GiB**；这是 gather 输出规模，不是实测 NVLink 字节数。命中第一批还包含一个跨 chunk 请求的历史部分，因此不能简单用“十个请求 × 单请求 cache-hit 长度”代替实际 batch prefix。

历史 gather 的 kernel 时间平均为 86.29 ms，其中约 14.45 ms 没有被其他 GPU 工作覆盖，约 83% 与其他工作重叠。**86.29 ms 不能全部算成额外 wall time；14.45 ms 也不是消除 gather 后可保证回收的延迟。** 重叠部分仍可能竞争 SM、HBM 和 NVLink 资源。

### 损耗二：Indexer 的上下文和 logits 分块明显增加

按全部 batch 汇总：

| Kernel duration 求和 / batch | 无命中 | 90% 命中 | 差值 |
|---|---:|---:|---:|
| `mqa_logits` | 19.14 ms | 46.81 ms | **+27.66 ms** |
| `topk_transform` | 23.43 ms | 44.52 ms | **+21.08 ms** |
| Sparse MLA | 122.13 ms | 128.99 ms | +6.86 ms |
| Routed expert W13 + W2 GEMM | 127.38 ms | 130.41 ms | +3.03 ms |
| DeepEP dispatch | 52.11 ms | 51.34 ms | 基本不变 |
| DeepEP combine | 87.48 ms | 87.42 ms | 基本不变 |

这些是 kernel 时长求和，有多流重叠，**不能直接相加解释 115 ms 的 forward 增量**。它们表明 indexer 是明确增加的工作，而 MoE 主计算/通信的总体退化没有单层异常看起来那么大。

调用参数显示：

```text
无命中：Q=[8192, 32, 128]，K=[65536, 128]
命中①：某个 logits 分块 Q=[2863, 32, 128]，K=[718848, 128]
```

`dsa_indexer.py` 的 `_get_topk_ragged()` 根据 logits 内存预算决定是否分块。本次每个有 indexer 的层从 **1 次** `mqa_logits + topk` 变为 **3 次**；命中两批均如此。合计 kernel 时间从约 **42.6 ms/batch** 增至 **91.3 ms/batch**。

K 包含 batch 的历史上下文与新 token；矩阵列数更大不代表所有有效计算都按列数线性放大，仍有请求范围和因果约束。实际观测是更多 logits 分块及更高累计耗时。Sparse MLA 使用稀疏选中的 KV，本次增长明显小于 indexer。

### 损耗三：L2 load 与 forward 重叠，但既有依赖也有竞争

这里的 L2 指 **HiCache host-memory 层**，不是 GPU L2 cache。执行依赖是：

```text
Host L2 → 本卡分片 KV
          ↓ 等待该层 load 完成
历史 prefix AllGather → scratch
                         ↓ 等待 scratch ready
                       Attention
```

实现对应 `mem_cache/l2_transfer.py` 的逐层 H2D，以及 `mem_cache/page_interleave_pool.py` 中 gather 等 layer-transfer counter、计算流等 scratch ready 的过程。`--disable-overlap-schedule` 不会关闭这条独立 stream 上的逐层 load/gather overlap。

| L2 load 的 GPU 活动 | 命中① | 命中② |
|---|---:|---:|
| Load span | 200.31 ms | 150.61 ms |
| Load busy，区间并集 | 145.11 ms | 126.67 ms |
| 与 forward busy 重叠 | 101.48 ms | 92.21 ms |
| 未与 forward busy 重叠 | 43.63 ms | 34.46 ms |
| 重叠比例 | 69.9% | 72.8% |
| Load 开始，相对 forward GPU 起点 | −64.25 ms | −34.81 ms |
| Load 结束，相对 forward GPU 起点 | +136.07 ms | +115.80 ms |

“未重叠”包含 forward 开始前的加载和 span 内没有 forward 归属工作运行的空档，**不是 L2 给 `run_batch` 增加的独立延迟**。约 70% 重叠也不能证明 load 免费：kernel IO 的传输会使用设备资源，且 load 未就绪会挡住 gather，进而挡住 attention。

加载主要表现为 `hicache_tma_transfer_kernel` 和 `transfer_kernel_impl`，不是普通 `Memcpy HtoD`。只读 memcpy 聚合表会漏掉主要 KV 搬运成本。要隔离纯 L2 影响，需要固定 batch、prefix 和 sharding，比较 L1 resident 与 L2 reload；当前两份 trace 同时改变了请求数、历史上下文和加载状态，不能单独给出 L2 的损失毫秒数。

### 损耗四：batch 间 gap 主要增加在 CPU 调度和缓存管理

Forward gap 不是纯 GPU idle：其中可以有上一批写回和下一批 L2 load。将相邻 forward 之间的区间裁剪出来，再对**所有 stream**求活动并集：

| Gap 内的活动 | 无命中，两个 gap 平均 | 90% 命中，唯一一个 gap | 差值 |
|---|---:|---:|---:|
| Gap 总长度 | 27.10 ms | **164.50 ms** | +137.40 ms |
| GPU 有工作，区间并集 | 9.41 ms | 29.45 ms | 约 +20.05 ms |
| **全 GPU idle** | **17.69 ms** | **135.04 ms** | **约 +117.35 ms** |

命中 gap 中约 **19.86 ms** 的 GPU busy 属于下一批 L2 load，其余主要是上一批写回。也就是说，多出来的 gap 不是“GPU 搬 KV 搬了 137 ms”：增加的部分主要是约 117 ms 全 GPU idle，另外约 20 ms 是 gap 内新增的 GPU 活动。

![90% 命中时，forward gap 的增量主要来自全 GPU idle](../docs/WikiImage/prefill_loss_hr90_gap.svg)

CPU phase 平均值：

| Phase，平均 ms/call | 无命中 | 90% 命中 |
|---|---:|---:|
| `get_next_batch_to_run` | 6.24 | **82.46** |
| `process_batch_result` | 13.08 | **39.27** |
| `process_queue` | 4.07 | **18.27** |
| `recv_requests` | 1.78 | **12.04** |

这些是各 phase 的平均调用范围，不能直接相加得到 gap。进一步裁剪到命中的唯一 gap，约 37.5 ms 落在结果处理、48.6 ms 落在几次队列处理、65.8 ms 落在下一批构造、11.2 ms 落在接收请求；它们表示时间线覆盖，不是互相独立的优化收益。

最大的一段全 GPU idle 为 **41.46 ms**，结束它的操作从 `unified_radix_cache.py` 的 `checkpoint → checkpoint_into_tree` 提交，launch 比空档起点晚约 **41.44 ms**。其他明显空档落在 `alloc_cyclic → alloc_extend` 和 `hybrid_cache_controller.prepare → owned_rows`。这是 CPU 尚未提交下一项工作的证据；调用栈只能定位结束空档的提交位置，不能把空档每一微秒都记为该单个函数的纯 CPU 运算。

高命中时，一个 chunk 的约十个完整请求仍需要维护 token/radix 路径、缓存锁、页映射和传输索引，而非只维护约 64K 新 token。当前关闭 overlap schedule，很多工作暴露在 forward 之间；CPU `run_batch` 约 895 ms 与 GPU span 约 897 ms 又很接近，eager 的主机提交路径也限制了可利用的尾部 overlap 窗口。

#### 当前结论、下一步与分析口径

**已确认的现象：** 新增历史 prefix gather；indexer 的 logits/topk 更重且触发分块；batch 间约 135 ms 全 GPU idle；结果处理、队列与下一批缓存/分配准备明显变长。**尚未隔离的因果量：** L2 对 `run_batch` 的独立增量、load/gather 对其他 kernel 的资源竞争损失，以及各项优化可实际回收多少延迟。

优先验证：

1. 固定负载与缓存命中状态，先去掉 `--disable-overlap-schedule`，对照已有普通 overlap 的吞吐与全 GPU idle；这次记录尚未给出该 A/B 的收益。
2. 若 eager launch 仍让 admission 暴露，再评估 [Forward-thread / AHEAD](./prefill_forward_thread_overlap.md)；其通用设计和正确性边界见 [Zero-overhead Scheduler](./zero_overhead_scheduler.md)。不要直接打开限定 V4/TP1/CP1 的 metadata 或控制面快路来测试 GLM CP8。
3. 单独优化 radix checkpoint、page-interleave 页分配、HiCache 索引构造的批量化/复用，区分不能越过下一批读依赖的收尾。
4. 对历史 KV gather 的数据量与调度、indexer 分块做进一步 profile；调度流水线不会删除这些真实工作。
5. 用固定 batch 的 L1 resident / L2 reload 测试隔离 load，且补充更多稳态 batch、各 rank 与未开启 profiler 的 benchmark。

**分析提醒：** 命中 trace 的两批 kernel 序列步数不同，逐层表可能只选一种序列，多流插入也会影响按 GPU 顺序的标签。不能只凭单层 combine 异常就认定 DeepEP 总体退化。理论形状又从两份目录名解析成 `bs=1, q_len=64K`，没有完整表达命中 batch 的多请求 ragged 上下文，故不直接用表内 MFU/MBU 判定本次损失。

本次记录的核心是：**约 90% 命中带来了很大的 total ITPS 收益，但不可能只按少算了多少 token 推断线性加速。当前残余成本同时存在于 forward 内和 batch 之间；既不能把全部损耗归给 L2，也不能把全部问题归给 CPU 调度。**
