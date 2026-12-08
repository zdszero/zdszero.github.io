% Prefill Batch 控制流程：两次 run_batch 之间到底在做什么

### 问题：历史 token 不再重算，为什么 CPU 仍然忙？

推理服务不是只有模型 forward。一个请求从到达到结束，还要回答：输入是什么、命中了哪些前缀、KV 放在哪里、哪些页正在被使用、结果应交给谁、什么时候可以释放资源。

高命中率只省掉历史 token 的重复计算，没有省掉这些问题。一个 64K 新 token 的 chunk，无命中时可以只装一个 64K 请求；约 90% 命中时则能装入约十个完整请求，每个只计算约 6K 新 token。**新 token 总量接近，完整请求数和历史 KV 管理量却增加了。** 因此两次 forward 之间的工作，既不是“又算了一遍模型”，也不能都理解成“PCIe 正在搬数据”。

本文从整体交接流程展开到地址和资源细节，重点解释这些工作的功能。具体性能数字见 [Prefill ITPS Loss](./prefill_loss.md)，跨批隐藏这些工作的设计见 [Zero-overhead Scheduler](./zero_overhead_scheduler.md)。这里以普通 PD Prefill、HiCache Host L2、page-interleave KV sharding 为背景，不把其他模型和后端的流程视为完全相同。

### 核心抽象：请求、地址、内容是三种不同的数据

理解控制流程，先区分三本“账”：

| 数据 | 表示什么 | 示例 | 谁需要它 |
|---|---|---|---|
| 请求语义 | 用户要推理的内容、参数和进度 | Token IDs、请求 ID、采样参数、prefix/extend 长度 | CPU 调度、缓存匹配；新输入也会交给模型 |
| 地址与所有权 | 某个请求位置对应哪个 KV slot，谁能用、谁负责释放 | 请求行、host/device indices、页 owner、缓存保护 | CPU 管理与设备寻址；其中不少索引实际是 GPU tensor |
| KV 内容 | 各层真正的 K/V、indexer cache 等数值 | HBM / Host KV pool 中的 payload | 模型计算、KV 加载/写回、PD 传输 |

例如，“第 100 个输入 token 是 314”是请求语义；“它的历史 KV 在 host slot 800，恢复到 device slot 1200”是寻址；这两个 slot 中实际存储的多层向量才是内容。

**缓存命中不等于设备可读，地址准备不等于内容搬运，函数返回不等于资源可释放。** 整条控制流程都在维护这三个区别。

### 总体流程：交回上一批，交出下一批

以关闭 overlap schedule 的 PD Prefill 循环为参照，两次主机侧 `run_batch` 调用之间大致是：

```text
run_batch(N) 返回
    → 处理 N 的结果，登记缓存、安排备份与 KV 发送
    → 轮询传输完成，完成的请求释放自己的资源
    → 接收/广播新请求，处理请求状态
    → 检查 bootstrap，把可调度请求放入等待队列
    → 推进旧 chunk，选择下一批，匹配缓存并预留资源
    → 为 host 命中分配恢复目标，合并/筛选搬运清单
    → 提交逐层加载，构造新 token 的执行映射
    → run_batch(N+1)
```

![两次 run_batch 之间的控制交接和异步 KV 数据通路](../docs/WikiImage/prefill_batch_control_flow_overview.svg)

这是一个循环，不是每一步都必须处理新请求，也不是每次传输都立即完成。传输未完成的请求继续留在 inflight 队列；只有已就绪的请求才进一步提交或释放。开启 overlap 后，结果处理和下一批准备可以被铺到设备计算期间，**职责没有消失，只是执行顺序和重叠位置改变了。**

这里还有两个不同的时间范围：

- **主机调用间隔**：CPU 从本次 `run_batch()` 返回到下次调用之间做了什么。
- **设备 forward gap**：前一批归属设备操作结束，到下一批归属操作开始。它可以包含缓存加载/写回，不等于所有 GPU stream 都空闲。

### 第一段：收到完整请求，并让参与计算的 ranks 一致

#### 接收的是什么？不是重新 tokenization

进入 scheduler 的通常是已经分词的请求：完整 prompt token IDs、请求身份、采样参数，以及可选的 logprob、grammar、多模态或 PD 信息。分词在上游完成；这里重点是进程间接收和把输入转为引擎自己的请求状态。

即使历史 90% 命中，当前协议仍然发送完整输入。完整序列用于缓存匹配、后续 chunk 的输入、缓存 key 和结束时的 checkpoint。若只发新 token，系统还必须增加稳定的前缀标识、版本与生命周期协议，不能因为命中就直接删去历史输入。

接收可简化为：

```text
Tokenizer / API 处理进程
    → 编码后的请求消息
    → scheduler leader 接收并解码
    → 参与该请求组的其他 ranks 获得同一份请求描述
```

#### Pickle 和广播解决跨进程共享，不是 KV 传输

Python 请求对象不能直接跨进程使用，pickle 将它编码成字节流。当前广播路径先传播长度，再传播序列化的数据；其他 ranks 按长度分配缓冲、接收并恢复对象。

对于 CP8，共同处理同一批的 ranks 必须知道相同的请求顺序、长度和控制消息。否则一个 rank 把请求 A 放入第一行、另一个放入第二行，后续 collective 和地址映射就可能不一致。这条 CPU 广播传的是**请求描述**，不是 KV payload，也不是 CP 的设备 AllGather。

CPU group 的 broadcast / all-reduce 有时还会等其他 rank 到达。小消息的长耗时不自动表示带宽不足，可能是 rank 间前序工作量、调度或 native 通信等待不同。

#### Bootstrap 与 admission 不是同一件事

PD Prefill 的 bootstrap 用来确认后续 Decode 对端和传输准备状态。Bootstrap 就绪不意味着请求一定立即执行，还要满足 token、请求槽位、KV 容量和缓存准备等准入条件。部分配置允许对端还未完全准备好就 optimistic prefill，但这属于有专门回退/收尾规则的分支，不能推广为所有请求都无条件提前执行。

阶段上可区分：

```text
收到请求 → 对端/传输状态允许进入候选 → 资源准入 → 本批执行
```

### 第二段：结果处理为什么需要缓存 checkpoint？

#### CPU 先取得可消费的结果

设备返回的结果通常包括采样 token，以及按需的 logprob、hidden states 等。CPU 在使用之前，需要等待相应结果就绪；某些路径已经将结果异步 D2H 到 pinned buffer，某些路径则在 `.tolist()` 等消费位置触发小结果读取。

随后按请求处理：追加输出、推进 grammar/结束状态、处理失败或中止、决定是否还有下一块 Prefill。**结果对象返回和请求生命周期完成不是同一个时刻。** PD 场景中，本批 Prefill 完成后，还可能要等 KV 发给 Decode。

#### Radix checkpoint 是缓存提交，不是保存模型权重

可以把前缀树理解成一张压缩的“内容 → KV 地址”索引。一个节点覆盖某段前缀，记录它的缓存状态和 KV 地址；树上的共享前缀让多个请求复用同一份内容。

Checkpoint 把请求已经提交到某个边界的前缀交给缓存系统：

1. 用前缀 token 和缓存相关标识构造 key。
2. 找到与树上内容重叠的部分，必要时拆分或插入节点。
3. 登记新 KV 地址，处理重复数据及请求映射。
4. 调整请求保护范围和锁；根据写策略安排 Host 备份。

KV 索引 tensor 的复制不是 KV 内容的复制。Tree insert 本身也不等于所有内容已完成 D2H；内容写回是随后由缓存控制器安排的数据通路。

![Checkpoint 把请求计算结果交给缓存；去重和释放需要分别管理](../docs/WikiImage/prefill_batch_control_flow_cache_ownership.svg)

图中的去重是简化情形：当请求自己的 KV 与已有缓存内容重叠且允许采用 canonical 页时，可以释放重复页并调整请求映射。真实的 KV sharding 还要满足 rotation / owner 等约束，不能安全采用时会保留请求自己的页。**去重不是不加条件地把所有相同 token 的页立即释放。**

#### 缓存保护与内存释放各管什么？

缓存保护主要回答“这段 prefix 正在被谁使用，能否被驱逐”。它不同于保护 Python 临界区的 mutex。请求开始使用一个可复用前缀时，需要保护相应路径；请求不再使用时再解除保护。

释放则回答“哪些资源不再有使用者”。请求可能持有：

- 请求到 token 映射的一行；
- 本次执行预留的新 KV 页；
- 已有 prefix 的缓存保护；
- PD metadata / sender 状态；
- 仍被备份、加载或发送借用的地址与内容。

请求完成后，不是把所有 KV 都清空。**该由缓存树保留的部分留下，请求自己多余或未转交的部分释放，借给在途传输的部分等最后一次使用完成。**

### 第三段：传输完成队列不是单纯“检查 done”

一次发送可以很快提交，但真正的完成在之后。因此引擎维护 inflight 队列，周期性检查 sender 状态：

- 未完成：继续保留请求和相关资源。
- 成功：推进请求完成状态、释放资源、解除缓存保护并返回响应。
- 失败：执行中止/失败清理，不能假定数据已经到达 Decode。

成功 release 在当前路径中可以先做一次 `checkpoint=True`，把仍可保留的缓存提交后再归还请求行。它还会更新完整 token 序列、调用缓存生命周期回调，并清理 metadata。因而结果阶段和传输完成阶段都可能出现 checkpoint；是否可减少重复操作，需要区分两次提交的边界和状态，不能直接删除第二次调用。

Trace 里的 `process_queue` 也不是唯一函数：bootstrap queue 与 transfer-completion queue 使用相同阶段名。前者主要检查对端状态，后者可能处理多个请求的 checkpoint/release。分析平均值时必须继续看真实调用栈。

Fake PD backend 虽不搬真实网络 KV，仍会走部分发送元数据、poll 和请求收尾路径。因此 fake 模式可以观察管理开销，但不能用其中 sender 的 CPU 耗时代表实际 RDMA 性能。

### 第四段：缓存命中后，先分配地址，再让数据落地

L1 命中可以复用现有设备地址；Host L2 命中只有 host KV，还要为恢复分配 device 目标。下一批准备因而同时涉及两种空间：

| 分配对象 | 用途 | 为什么需要 |
|---|---|---|
| 请求行 | 保存本请求逻辑位置对应的 KV 地址 | 模型与后续结果处理都要能找到本请求的内容 |
| 历史 KV 的 device 页 | Host prefix 恢复目的地 | Host 命中不意味着 HBM 已有可读内容 |
| 新 token 的 device 页 | 接收这次 forward 写出的 KV | 新 token 仍需要产生新 KV |
| Host 备份页 | 保存将来的可复用缓存 | Write-through 等策略需要写回目的地 |

容量不足时可能驱逐可回收缓存，或者让请求暂不进入本批；没有可用目标页时不能直接把加载提交出去。

当前 page-interleave 分配器还要保证物理页 owner 按请求的 rotation 顺序循环。它先根据 CPU 长度和 rotation base 计算各 owner 类别需要多少页，再从各类空闲页中取页，按请求位置交错排列，最后展开成 token slot 映射。这样每个 rank 能根据同一逻辑地址推导 owner 和本地位置。

这里的“CPU 算预算/页数”与“GPU tensor 上生成地址”可以同时存在。`arange` 生成位置，整除/取模生成页内偏移，`index_put` 填页号，`cat` 拼接请求映射。它们不是 attention，却可能产生许多小 tensor 操作和 launch。正常 sync-free 路径依赖已有 CPU 长度，不应该为了判断页数把整个 GPU tensor 读回来；debug 检查等分支则可能另有同步。

### 第五段：Host token-index 向量是一张搬运清单

#### 一个 token 的 KV 需要两个地址

恢复时需要一组源/目标对应关系：

```text
host_indices   = [h0, h1, h2, ...]
device_indices = [d0, d1, d2, ...]

第 i 项：Host KV[h_i] → Device KV[d_i]
```

这两个向量不是 token IDs，也不是 K/V 数值；第 i 项表示同一份 token KV 的源和目标地址，`h_i` 和 `d_i` 不必相等。对于多层缓存，同一个 slot 还结合 layer、pool 和存储布局确定实际字节位置。

如果十个请求各恢复 58880 个 token，逻辑索引清单长约 588800。一个 int64 向量就约 4.7 MB；host、device 以及额外 pool 的索引可能各有自己的表示。这远小于真实多层 KV 内容，但反复拼接、筛选和扫描也会消耗主机时间。

#### 合并：把多请求的小清单交给一个批量传输

每个候选请求先形成自己的恢复操作。真正开始加载时，把多请求的 host/device 清单按相同顺序拼接，按 pool 汇总，再交给传输引擎。

合并本意是减少“每请求 × 每层”分别提交的开销，但它本身会分配和复制索引。KV 与 indexer 等相关 pool 可以共享语义相同的寻址关系，实际是否共享对象、是否需要重新合并，必须按实现检查。

#### Ownership 筛选：只搬本 rank 的页

下面使用 **2 个 rank、page size=2** 的小例子。两个请求的 host 源地址与 device 目标地址都遵循相同的 owner 相位，但地址数值不同：

```text
请求 A：H=[0,1,2,3]，  D=[8,9,10,11]
请求 B：H=[4,5,6,7]，  D=[12,13,14,15]
```

Owner 按页交错，rank 0 选中第 0、1、4、5 项：

```text
逻辑源地址：H=[0,1,4,5]    → 本地 H=[0,1,2,3]
逻辑目的地：D=[8,9,12,13]  → 本地 D=[4,5,6,7]
实际清单：  HostPool[0]→DevicePool[4]，HostPool[1]→DevicePool[5]，...
```

![多请求清单合并、按 owner 筛选并转成本地源目标地址](../docs/WikiImage/prefill_batch_control_flow_indices.svg)

注意筛选的是**对应关系的同一组位置**。不能独立排序 H 和 D，否则可能把一个请求的源 KV 写到另一个请求的目标页。

当前 page-interleave 的逻辑 token slot 可写成：

```text
loc = Q × (N × ps) + r × ps + o
owner(loc) = (loc % (N × ps)) // ps
local(loc) = (loc // (N × ps)) × ps + loc % ps
```

其中 `N` 是 shard 数、`ps` 是 page size、`r` 是 owner、`o` 是页内偏移。这是**地址编码规则**，不是“token ID 对 N 取模”。

Host 路径先从 CPU host indices 算 ownership，得到选中的位置；这些位置下传后用来 gather 对应 device indices，再将两边转成本地地址。这避免为判断 owner 先做 device→host 同步，但仍存在索引 H2D 和小设备操作。它与真正 KV payload 的 H2D 是不同的工作。

#### 统计：清单已经筛过，为什么还会再扫描？

引擎还要记录本卡搬运 token 数、字节数、各 pool 流量和完成信息。在 sharded 模式中，全局请求 token 数不等于本卡 token 数，需要得到本地数量，再乘以相应 pool 的存储字节定义。

本次 profile 对应的实现中，转换索引时已经求过 owner mask，而 `_transfer_num_bytes()` 会再次用 `local_mask(...).sum()` 统计数量；同一语义的索引可能因不同 pool 的对象不同又被扫描。**统计不是新的 KV copy，却可能重复处理大地址向量。** 优化可以考虑保留本地计数、复用筛选结果或按页表达清单，但要保持准确的 pool/ownership 语义，不能拿全局长度代替本卡流量。

### 第六段：逐层提交、完成事件与真正的数据搬运

地址准备好之后，控制器才提交内容搬运：

```text
合并操作 → owner-local 索引 → 准备 transfer 参数
    → 第 0 层 load → record layer_done[0]
    → 第 1 层 load → record layer_done[1]
    → ...
```

逐层循环是 CPU 的组织/提交工作；每层 payload 拷贝是设备执行工作。当前 `kernel + page_first` 路径以传输 kernel 为主，不能只从 `Memcpy HtoD` 事件识别全部加载。

本批保存对应的 consumer generation，读取第 i 层缓存的执行流等待该 generation 的第 i 层事件。CP8 KV sharding 中，历史 gather 也需要等本卡该层加载，然后 attention 等 scratch ready：

```text
load(layer i) → 历史 KV gather(layer i) → attention(layer i)
```

`record(event)` 是排入一个完成标记，`stream.wait_event(event)` 是插入设备依赖；两者不等于 CPU 立即阻塞等待整个 load。后续层的 load 可以与前面层计算重叠。若数据尚未及时到达，设备依赖仍然会暴露等待。

必须区分三个完成条件：

| 条件 | 能证明什么 | 不能证明什么 |
|---|---|---|
| 索引/页映射 ready | 源和目标地址可被读取 | KV payload 已经写完 |
| 本层 load ready | 本层恢复目标内容可被依赖消费者读取 | 所有层、其他 pool 或 PD send 全部结束 |
| 最后一次使用完成 | 对应资源可以进入回收判定 | 只凭主机函数返回就可复用 |

例如 tree dedup 改了请求行，发送侧要等新映射 ready；加载写入 device 页，attention 要等内容 ready；请求结束但传输还借用页，回收仍要等传输。只保护其中一项会留下竞态。

### 结合实现：每个抽象对应哪里

本页核对 `/workspace/aiak_sglang` HEAD `7b049b3190bd13679c2d3b4e6f70c514ca43922a` 及当时工作区；`cache_controller.py`、`unified_radix_cache.py` 有本地改动。下表路径均相对 `python/sglang/srt/`，用于定位当前实现，不把旧 HiCache 文档中的类名和行号直接套过来。

| 抽象/阶段 | 关键位置 | 值得注意的实现 |
|---|---|---|
| 普通 PD Prefill 循环 | `disaggregation/prefill.py`：`event_loop_normal_disagg_prefill()` | 本批 run/result/inflight 后再进入下一轮 intake/admission |
| 接收并转为引擎请求 | `managers/scheduler.py`：`ingest_requests()` | 接收广播后调用 `process_input_requests()`，不是接收即执行 |
| Leader 接收、组内广播 | `managers/scheduler_components/request_receiver.py`；`utils/common.py`：`broadcast_pyobj()` | 当前 CPU 路径包含 pickle 和长度/字节广播 |
| Bootstrap / transfer 完成轮询 | `disaggregation/prefill.py`：`pop_bootstrapped()`、`process_disagg_prefill_inflight_queue()` | 都标记为 `process_queue`；后者成功时会 release/checkpoint |
| 组下一批与 Host load | `managers/scheduler.py`：`_get_new_batch_prefill_raw()` | 选择请求、绑定 HiCache consumer，再 `prepare_for_extend()` |
| 命中内容恢复、缓存提交 | `mem_cache/unified_radix_cache.py`：`load_back()`、`_load_back_transfers()`、`checkpoint_into_tree()` | 先锁/预留，再组织 transfer；checkpoint 处理 key、地址、去重和保护 |
| 结果与备份提交 | `disaggregation/prefill.py`：`process_batch_result_disagg_prefill()`；`managers/scheduler.py`：`process_batch_result()` | 按请求处理后，flush 本批 queued host backups |
| 请求行和 KV 生命周期释放 | `mem_cache/common.py`：`release_kv_cache()` | 可先 refresh/checkpoint，再 free/unlock/on_release |
| 合并加载清单 | `managers/cache_controller.py`：`CacheOperation.merge_ops()`、`start_loading()` | 合并多请求/pool，准备索引，提交传输并登记 ACK |
| 分片地址编码 | `mem_cache/page_interleave.py`：`PageInterleavePlacement` | owner 和 local address 可由逻辑 slot 算出 |
| 本卡筛选与索引下传 | `mem_cache/pool_host/page_interleave.py`：`owned_rows()`；`mem_cache/hybrid_cache/hybrid_cache_controller.py`：`_move_kv_shard_indices()` | 以 CPU host ownership 选中对应 source/destination positions |
| 页分配与映射展开 | `mem_cache/allocator/page_interleave.py`：`alloc_extend()`、`alloc_cyclic()` | 各 owner class 预算/取页，生成 position-ordered slot 向量 |
| 逐层加载与读依赖 | `mem_cache/l2_transfer.py`：`submit_host_to_device()`；`mem_cache/page_interleave_pool.py`：`_prefetch_layer()` | 每层完成回调记录事件；历史 gather 等 load，计算等 scratch |

### 将 CPU phase 翻译成真正的工作

这次 GLM CP8 小样本的 phase 名称和功能可以这样对应：

| Phase | 主要职责 | 不应直接解读为 |
|---|---|---|
| `recv_requests` | 接收、反序列化、CPU 请求对象广播 | 模型 tokenization 或 GPU KV H2D |
| `process_queue` | Bootstrap consensus，或 transfer 完成后的 release/checkpoint | 一个固定函数每次都花同样时间 |
| `get_next_batch_to_run` | 缓存/准入、目标页分配、索引合并、ownership、load 提交、batch 准备 | 一直在等 PCIe 把全部 KV 搬完 |
| `process_batch_result` | 结果消费、请求状态、checkpoint、发送清单、Host 备份准备 | 全部时间都是结果或 KV D2H |

再把内存动作拆开：

- **CPU→CPU**：pickle、数组维护、host index 合并与 owner 算术。它们可能是真实数据拷贝，但不是 PCIe。
- **地址/元数据的 H2D/D2H**：筛选位置、长度、小结果、页信息等，常见成本是分配、launch 和同步边界。
- **KV payload 的搬运**：真正的大块/多层内容，可以是 kernel、copy engine 或其他后端，需按实际路径识别。
- **跨 rank 控制面等待**：Gloo 状态同步和广播；即使输入很小，也可能等慢 rank。

例如本次进一步拆分中，`get_next_batch_to_run` 的约 82.46 ms 内，`start_loading` 主机路径累计约 40.50 ms，所有 CUDA API 主机调用时间约 4.80 ms；`recv_requests` 没有 CUDA API，主要是接收与 pickle/Gloo。数字来自 3 批无命中和 2 批命中，不能把偶发长 CPU cat 或 Gloo wait 外推为稳定成本，也不能把父子调用时间相加。完整耗时和 trace 条件仍以 [损耗记录](./prefill_loss.md) 为准。

### 哪些工作可以减少，哪些只能提前或延后？

功能上必要不代表当前执行次数必要。优化可以分三类：

1. **减少重复表示/扫描**：复用 host/device 寻址关系、本卡筛选与计数，避免同一批在合并、搬运准备、统计中反复扫描；评估页粒度表示而非全 token 向量。
2. **批量化与减少主机小调用**：合并分配、映射和传输准备，减少逐请求/逐 pool 的重复管理；请求协议可以评估共享内存、紧凑编码等替代，但要保留跨 rank 一致性。
3. **形成流水线**：把仍然需要的 intake、admission、旧结果处理提前/延后，与 forward 重叠，而不擅自跨过去重重指向、在途读取和回收边界。

哪些 checkpoint 是重复提交，哪些是生命周期不同边界，需要按请求状态确认。哪些 owner mask 可以共享，需要确认它们是否真的是同一索引关系。哪些收尾可以放到下一批 submit 后，需要证明它不改写下一批读到的页和映射。不能只按函数名“看起来重复”就删除。

### 小结

两次 `run_batch` 之间的工作，本质是**把上一批的计算结果转为稳定的请求/缓存状态，再把下一批的请求语义转为有资源、有地址、有数据依赖的执行计划**。接收广播解决请求一致性，checkpoint/release 解决内容归属和生命周期，索引清单与 ownership 解决跨介质/分片寻址，页分配和逐层 event 解决落地与安全读取。高命中省掉历史重算，却不省这些职责；正确的优化是减少重复管理和寻址，再让必要工作退出 GPU 关键路径，而不是把所有间隙都归因于 KV 拷贝。
