% Zero-overhead Scheduler：把 CPU 管理移出 GPU 关键路径

### 问题：算得快，不代表下一批接得上

推理服务不是把模型反复调用就结束了。每批计算前，要接收请求、选择请求、分配 KV 页、组织输入；计算后，要读取采样结果、判断请求是否结束、更新缓存、发送响应并回收资源。GPU 做模型计算，CPU 做这些管理工作。

朴素流程是：**准备本批 → 计算和采样 → 等结果 → 处理结果 → 准备下一批**。其中很多工作并不依赖下一批计算，却被排在两次计算之间。即使 GPU kernel 很快、显存带宽很高，GPU 也可能在等 CPU 把下一批准备好。

高命中率 Prefill 会放大这类问题。假设每批最多计算 64K 个新 token：无命中时，一个 64K 请求就能填满；约 90% 命中时，可以装入约十个请求，每个只计算约 6K 新 token。新 token 的总量接近，但 CPU 要处理的请求数、完整上下文、缓存映射和资源生命周期更多。**命中省掉的是历史 token 的重复计算，不是所有请求管理工作。** 这不意味着命中一定更慢，而是剩下的管理成本更值得关注。

Zero-overhead scheduler 要解决的不是“让 CPU 不再调度”，而是：

> **把不必挡住下一批计算的 CPU 工作提前或延后，让 GPU 尽量不因管理工作断粮。**

### 核心抽象：把一次迭代拆成可流水的阶段

先区分四件事：

| 阶段 | 做什么 | 真正依赖什么 |
|---|---|---|
| Schedule | 选择请求、做资源预留、准备下一批 | 调度账本和可用资源；部分信息可以提前记账 |
| Forward | 读取输入和 KV，计算模型输出 | 本批输入与缓存准备就绪 |
| Sample | 从模型输出选择新 token | 本批 forward 输出；约束采样还可能依赖更新后的请求状态 |
| Post-process | 处理结果、更新状态、发响应、回收资源 | 对应批次的结果已经可供 CPU 读取 |

关键观察是：**处理第 N 批结果，不一定要先于第 N+1 批 forward。** 对不依赖该结果的准备工作，也不必等第 N 批结果被 CPU 消费后才开始。

把阶段拆开后，可以采用下面的调度顺序：

```text
提交第 N 批计算和采样
    → 准备第 N+1 批
    → 提交第 N+1 批 forward
    → 等待并处理第 N 批结果
    → 提交第 N+1 批 sample
```

这里的“提交”不是“执行完成”。设备工作入队后，GPU 可以继续执行，CPU 则进入其他阶段。**不是并行跑两个任意的模型调用，而是让不同 batch 的不同阶段重叠。** 下一批 sample 放在上一批 post-process 之后，也为需要更新采样状态的路径保留了排序边界。

![同步执行与跨 batch 流水线：让上一批后处理藏在下一批 forward 中](../docs/WikiImage/zero_overhead_scheduler_pipeline.svg)

同步没有凭空消失：CPU 读取第 N 批结果之前，仍要等它的采样和结果拷贝完成。改变的是等待的位置——先把第 N+1 批 forward 提交，再等待旧结果。此时 GPU 有机会继续计算，而不是陪 CPU 一起等待。

“Zero overhead”描述的是**稳态下调度开销尽量不暴露在设备关键路径上**，不是 CPU 耗时为零，也不是完全没有 event、同步或资源预留。第一批需要启动流水线，最后一批需要排空；负载不足、准备太慢或依赖太强时，仍会出现空档。

### 为什么可以提前调度：分开已提交、已完成、已确认

如果 CPU 必须知道每一次计算的最终结果才能做下一步决定，就无法提前调度。需要先把“进度”拆成不同事实：

- **已提交**：工作已经入队，相关资源已预留；不代表 KV 内容已经可读。
- **设备已完成**：由 stream/event 确认，数据可以交给满足依赖的设备消费者。
- **CPU 已确认**：结果已被主机消费，请求状态、输出和回收账本已更新。

例如，一个请求已确认完成前 8K token，又提交了 8K 的 Prefill chunk。调度器可以知道后续 chunk 的逻辑起点是 16K，并提前预留后续资源；但不能因此宣称 `[8K, 16K)` 的 KV 已经写好，更不能在设备完成前把这些页回收给别的请求。

**调度账本可以领先，数据依赖不能越过。** 这就是异步调度的核心契约。

![在途 batch 的三个时刻与资源生命周期](../docs/WikiImage/zero_overhead_scheduler_ownership.svg)

把契约落实到工程中，至少要回答三个问题。

#### 下一步输入尚未回 CPU，怎么办？

Decode 的下一步输入是上一批采样出的 token。若坚持“采样 → D2H → CPU 再构造输入 → H2D”，就把 CPU 硬塞回关键路径。

更合适的抽象是**设备上的结果接力**：调度器先提交请求身份和输入位置，设备端在依赖满足后直接读取上一批采样结果。CPU 可以晚一轮消费结果，而下一次 forward 不必等待 token 绕一趟主机。

Prefill 续块的输入通常来自原始 prompt，但同样需要把在途 chunk 计入调度进度和 KV 预留；最后一个 Prefill chunk 接到 Decode 时，仍然需要设备 token 接力。Speculative Decoding 更复杂：实际接受长度可能尚未回 CPU，需要专门的设备修正与保守预算，不能直接套用普通 Decode 的长度推进规则。

#### 下一批会修改共享对象，怎么办？

下一轮调度可能过滤请求、改变长度、重绑定输入 tensor，而上一批执行器仍在读取旧状态。因此每次提交都需要一个**本批拥有的执行视图**：请求顺序、长度、输入映射及结果归属不能随着下一次 admission 任意变化。

这不要求深拷贝所有数据。可以保留真实请求身份，隔离容易变化的 batch 字段，持有输入 tensor 的引用，并通过版本或签名验证它们属于哪一批。真正要保证的是“旧消费者看到旧视图”，而不是复制整份 KV。

#### 提交返回后，资源能否立刻释放？

不能。至少要区分：

- GPU 是否还在读写某个 buffer 或 KV 页；
- CPU 是否还需要旧 batch 的 metadata、采样结果和请求归属；
- 缓存写回或 PD 传输是否仍借用这些页。

释放应受**最后一次使用的完成条件**约束，而不是受某个 Python 函数返回约束。共享映射需要“旧读取完成后才能覆盖”的读后写屏障；跨 stream 的新消费者也必须等待对应生产者。Abort、flush、请求结束和离线 drain 都需要处理在途批次，避免泄漏或提前复用。

### 三层 overlap：不一定要从加线程开始

相同目标可以有不同实现强度，不能把所有“异步调度”都等同于独立线程。

| 层次 | 解决什么 | 仍可能暴露的开销 |
|---|---|---|
| CUDA 异步 + 延后一批结果处理 | 下一批先入队，旧批后处理与 GPU 执行重叠 | 同一 CPU 线程必须先走完当前 forward 的提交路径 |
| Forward worker + admit-ahead | 当前 forward 主机调用尚未返回时，主线程也能准备下一批 | Python GIL 竞争、封批边界、共享映射依赖 |
| 输入 / metadata / 缓存流水线 | 进一步提前 H2D、位置与页表准备、缓存加载和索引构造 | I/O 延迟、资源竞争、不能提前的状态依赖 |

第一层已经是 zero-overhead scheduling 的基本思想，不需要额外线程。若模型执行由 CUDA graph 快速提交，CPU 很快就有时间调度；若 eager forward 长时间逐层 launch，主线程一直被 forward 主机路径占住，第二层才更有价值。

第三层是配套优化，不是前两层自动带来的效果。例如缓存加载与 forward 时间上重叠，仍可能竞争 SM、HBM 或互连；提前准备 metadata 也必须隔离正在使用的 backend 状态。**时间线重叠不等于资源开销免费。**

Continuous admission 又是另一个维度：下一批不立即封住，而是在当前计算期间继续接纳新到或刚 READY 的请求。它改善填充率和额外等待一轮的问题，但必须在确定边界封批，不能一边执行本批一边无限修改本批输入。

### Forward-thread 扩展：让下一批准备与本批主机调用并发

普通 overlap 有一个容易忽略的限制：GPU 工作可以异步执行，但 scheduler 仍要在主线程上走完当前 `run_batch()` 的主机路径。Eager forward 包含逐层 dispatch、tensor 操作和 kernel launch；若它持续很久，CPU 很晚才有机会准备下一批。

Forward-thread 扩展改变的是**主机侧的执行所有权**：一个 worker 专门执行本批 forward，scheduler 主线程同时管理请求和下一批 admission。它不是让两个 forward 任意并发，也不是把整个 scheduler 搬到线程池。

**版本边界：** aiak_sglang 的 `c833093f7c3797eab3f9e98f1a3187ccfb997f04` 引入 gated forward-thread/AHEAD，初版提交分析见 [Prefill batch overlap](./prefill_forward_thread_overlap.md)。下文的 deferred finalize、producer fence、metadata-ahead 等细节以 `feda19101120c4254af624c86874130237f4c048` 的代码为准；基础 forward-thread 和 continuous admission 在它的父版本里已经存在，不能把全部能力算成这一次提交新增。

#### 一条 worker、两个有界队列：并行的是调度与提交

`python/sglang/srt/disaggregation/prefill.py` 的 `_ensure_prefill_fwd_thread()` 懒创建一个名为 `prefill_fwd` 的 daemon 线程，以及容量均为 1 的输入、输出队列。

| 执行者 | 主要负责 | 不应随意交给它的工作 |
|---|---|---|
| Scheduler 主线程 | 请求队列、admission、allocator/tree 管理、真实请求状态、KV sender 调用、延迟采样 | 不能提前释放在途 forward 使用的页 |
| Forward worker | 本批 `run_batch()`、forward/backend 使用、设备工作提交、完成事件和结果快照 | 不能同时修改调度树、live batch 或在同一 sender 上乱序发 KV |

这里的“worker”仍是同一进程内的线程，不是独立 GPU 进程。模型 forward 会写 KV 内容；代码所依赖的只读假设是它不随意修改 **allocator/tree 的管理状态和请求到 token 的映射**，不是说 forward 不写显存。移植到新 backend 时必须重新审查这个假设。

`_fwd_submit()` 不等待该批计算结果；但底层使用普通 `Queue.put()`，队列满时仍会阻塞，并非无条件的非阻塞 API。循环先 collect 上一批主机调用，再 submit 下一批，只有一个 worker 执行 forward；容量限制提供背压，不是无限提交的任务池。

只开启线程、不开启 AHEAD 时，主线程 submit 后立即 collect，**没有新增的 admission 并发**。这个模式的价值是验证 off-thread 执行正确，并作为性能对照。AHEAD 才让主线程利用 worker 执行期间准备下一批。

#### AHEAD 的关键顺序：prepare → collect → sample → submit → process

稳定运行时，在 worker 执行第 N 批主机调用期间，scheduler 先处理第 N−1 批结果，接收请求、组第 N+1 批。之后才 collect 第 N 批，做必要的采样和串行收尾，再 submit 第 N+1 批；第 N 批结果处理则放到新 forward 已提交之后。

![Forward worker 与 scheduler 的并发、交接及串行安全边界](../docs/WikiImage/zero_overhead_scheduler_forward_thread.svg)

第 N+1 批的准备可以概括为：

```text
worker 执行 N 时：组 N+1，记录不能立即执行的 finalize / release
    → 可用时提前构造 N+1 metadata
    → collect N 的主机调用结果
    → 在 worker 空闲时 launch 延迟 sample(N)
    → 执行会改写下一批所读映射的串行 finalize
    → snapshot / submit N+1
    → 执行已证明安全的 finalize，并 process(N)
```

**Collect 不等于 GPU 完成。** Worker 在 `run_batch()` 返回后安排事件与 WAR 屏障，生成 `batch.copy()`，把 `(result, batch_copy, error)` 放入输出队列；`_fwd_collect()` 取得这些对象并传播错误。它不无条件等待整个 GPU forward 完成。结果 D2H、KV 写就绪以及后续读取各有自己的 event，消费者仍需按用途等待。

因此，“先 collect 再释放”本身还不够：必须依靠 worker 在返回前建立的设备依赖，以及结果处理、缓存和传输路径自己的完成条件。

#### 提交视图要隔离，但真实请求不能深拷贝

`_snapshot_batch_for_forward()` 的策略是“足够独立的执行视图”，而不是复制所有对象：

| 对象或信息 | 处理方式 | 要防止的错误 |
|---|---|---|
| `ScheduleBatch` | 浅拷贝，保留旧字段引用 | 下一轮 filter / 字段重绑定污染旧批 |
| `sampling_info` | `copy_for_forward()` | filter 原地修改采样状态，worker 读到变化后的对象 |
| `spec_info` | 存在时浅拷贝 | 隔离对象字段变化；不意味着内部 tensor 可任意改写 |
| 列表中的 `Req` | 保留真实请求对象身份 | 结果处理递减计数、推进生命周期必须落到真实请求 |
| 每请求 extend 长度 | submit 前按需捕获 | logprob / hidden-state 处理误读下一轮的 `extend_range` |
| 执行后的 batch | worker 在返回前再 `batch.copy()` | 结果处理拿到本次执行的状态，而不是下一轮 live batch |

最典型的陷阱是深拷贝 chunked request：admission 在真实请求上增加 `inflight_middle_chunks`，process 却在临时副本上递减。真实计数永远不归零，请求就可能一直被认为是 middle chunk，req_to_token 槽位和 KV 无法释放。

反过来，保留真实请求身份不等于允许 worker 随时读它的可变字段。`_snapshot_extend_input_lens()` 在提交前捕获必要的长度；后续 finalize 即使临时调整真实请求的 range，也不能改变 worker 本批需要的参数。`copy_for_forward()` 还支持重复调用，因为提交隔离后，`run_batch()` 内部仍可能再次隔离采样视图。

#### Sampling 留在串行交接点：worker 空闲不代表 GPU 空闲

`launch_batch_sample_if_needed()` 仅在有 `delay_sample_func` 时真正工作。它使用 `forward_stream` 和 `future_map`，与 worker 的 forward 路径共享这些结构，所以顺序必须是：

```text
collect N → launch 延迟 sample(N) → submit N+1
```

这里限制的是两个主机执行者不能同时操作共享状态，并不是要求 sample 前 GPU 必须整体 idle。采样仍通过 stream 依赖排队，结果 D2H 在独立 copy stream 上等待采样后执行，可以与后续 forward 重叠。

该版本还会在延迟采样提交后清掉 closure 和不再需要的 logits 引用，否则结构化输出的 mask、logits 等大 tensor 可能被旧结果队列继续持有。**线程隔离正确，并不自动保证 tensor 生命周期短。**

#### WAR 屏障：后来的管理写入必须等旧读取

主线程在 `schedule_stream` 上准备输入和映射，worker 在 `forward_stream` 上执行 forward。需要两种方向的依赖：

- **本批准备 → 本批 forward**：forward 等待 schedule stream，保证输入和映射已准备好。
- **旧批共享读取 → 后续映射覆盖 / 复用**：schedule stream 等待旧 forward 的共享读取完成，避免新写入覆盖仍在使用的数据。

第二种是 WAR（write-after-read）屏障。`scheduler.py` 的 `_apply_war_barrier()` 优先等待 `shared_read_done_event`；没有细粒度事件或强制 coarse 模式时，退回等待当时已提交的 forward stream 工作。它使用设备依赖，不等于 CPU 调用 `cudaDeviceSynchronize()`。

Worker 必须在把结果交回主线程**之前**建立这条屏障。否则主线程收到“forward 返回”就开始复用页，而 GPU 可能仍在读取旧映射。还要确认 schedule stream 没有与 forward stream 混成同一实际 stream，否则大量本可并发的准备工作会被串行化。

#### Chunk finalize 不能全部隐藏：去重可能把下一批脚下的页换掉

这是 `feda191` 版本最值得注意的边界。提前 admission 时，上一批 worker 可能还在 launch，WAR 尚未建立；原本在调度开头执行的 chunk finalize 包含 SWA staging、tree insert、写回与释放，不能照旧马上执行。

`process_prefill_chunk()` 先把旧请求和旧 `chunk_range` 记入 deferred list，从请求自己的行构造下一块需要的 prefix 视图。Collect 后，`_run_serial_deferred_finalize()` 再分类处理：

| 旧 chunk 的收尾 | 放在哪里 | 原因 |
|---|---|---|
| Tree insert 可能去重、释放重复 KV 并重指向 `req_to_token` 行 | **submit 下一批之前** | 下一批会读这行，不能提交后再换页 |
| 已证明不会改写这行或释放下一批读到的页 | 可在 submit 后执行 | 才能与下一批 forward 重叠 |
| Chunk abort 的 KV release | defer 到 collect 后的串行区 | 避免 admission 把仍在使用的页分给别的请求 |

`_chunk_finalize_keeps_row()` 采用保守判断，例如在 unified radix tree 中检查是否有超过已保护前缀的 insert overlap；不能证明安全就串行。Bigram/session 等未镜像的语义也不直接走乐观路径。**不是“所有 checkpoint 都免费隐藏”，而是“只隐藏证明不会破坏下一批读集的收尾”。**

发生去重重指向后，还要重新记录 `prep_done_event`，让页索引 gather / KV send 等待新的映射，而不是读刚被释放的旧页。只保护 KV 内容生产完成、不保护最新地址映射完成，也会出错。

延迟 finalize 还有一个进度细节：此时 live `req.extend_range` 已经走到下一块。`_finalize_prefill_chunk()` 临时恢复到捕获的旧 range，完成旧块 staging/cache 操作，再在 `finally` 中恢复 live range，避免把下一块当作已完成内容写回。

#### KV sender 留在主线程，producer fence 要截在正确位置

若 worker 中的 `run_batch()` 发送 cached prefix，而主线程同时为同一个 continuing request 发送上一个 chunk，就会并发操作同一 sender 的范围游标和发送状态。

所以线程循环将 sender 的主机调用留给 scheduler，向 worker 传 `early_send_prefix=False`。初版通常在 submit 前 early-send；`feda191` 的特定 workspace/CP1 路径则先捕获 prefix 的 producer event，submit 新 forward 后再发送。

后一种顺序的关键不是“发得更晚”，而是 **producer fence 在 submit 之前捕获**。若等新 forward 入队后才记录，旧 prefix 的发送可能被迫等待整个新 forward，白白丢失传输重叠。页映射的 ready 与 KV 内容的 ready 也必须分开，不能拿一个索引快照完成事件充当 KV 写完的证明。

#### Continuous admission：主机结果轮询也要跨 rank 一致

AHEAD 很早封住下一批时，稍后才 READY 的请求可能再等一轮。Continuous 循环让下一批保持开放，在当前 worker 执行期间推进 intake、bootstrap 和 load-back；容量用尽时通常提前封批，以便封批和 metadata 准备仍能与旧 forward 重叠。

`prefill_continuous.py` 的 `ContinuousPrefillController` 由 leader 决定 forward 是否返回，并通过 attention CPU groups 同步决策。这里轮询的是 worker 输出队列，不是直接宣称 GPU 已完成。其他 rank 不能各按自己的 future 完成时间跳出，否则控制面 collective 顺序可能不一致。

轮询取走的结果会 stash，后续 collect 复用，避免结果丢失或重复消费。开放 admission 的请求 ID 也被显式保留，让 Abort/flush 能看见它们。`SGLANG_PREFILL_SERVICE_CLOSED_ADMISSION` 可以在 batch 已满时继续服务入口，但会牺牲一部分提前封批/准备的窗口；该版本限定 PP1、attention TP1/CP1。

#### Metadata-ahead：提早建私有视图，不覆盖正在跑的 backend

`feda191` 在 collect 旧 forward 前调用 `_prepare_prefill_metadata_ahead()`，由 `python/sglang/srt/model_executor/prefill_metadata.py` 的独立 stream 准备下一批 positions、输入和 attention metadata。

这里有三道保护：

1. 在独立 backend 视图上构建，不直接覆盖正在被 worker 使用的 `forward_metadata`；克隆共享索引，保留本批 owners 和签名。
2. 提前捕获 schedule producer event，准备流在第一次读取共享索引前等待它；消费方再等 bundle 的 ready event。不能随意扩大等待范围，把后来的工作也并入本批准备依赖。
3. 安装时验证 batch/backend 身份、长度与输入归属；bundle 一直保留到**消费它的 forward GPU completion**，不是 ready 或 worker 主机返回就释放。

该分支明确限定 **DeepSeek V4 backend、attention TP1/CP1、chunk cache**，并对 replay、特殊输入等路径回退。GLM DSA CP8 不直接适用；通用 forward-thread 的入口和 V4 专用 metadata 快路是两层不同限制。

#### 线程环境、异常和最终排空也属于设计

新线程不会自动继承主线程的所有执行环境。Worker 显式绑定 GPU，并使用 `@torch.no_grad()`；可选 inference-mode 也在 worker 内进入。梯度模式是 thread-local，不能因为 scheduler 在 no-grad 下就认为 worker 也是。启动还预热 paged allocator kernel，但这不保证新模型或 CP8 特殊分配路径都已完成首次编译。

Worker 把执行异常放进输出队列，collect 在 scheduler 上重新抛出。移植时还应覆盖线程启动失败、队列背压、暂停和退出：**daemon 与 `None` 哨兵只是线程机制，不是完整的 graceful drain 协议。** 不能以“没有下一批”为由丢掉旧批 result、在途 PD send 或缓存写回；队列空、worker 返回、GPU 完成与请求可释放是四件不同的事。

Python 线程也不保证两段 Python 逻辑同时使用两个核心。Queue 等待和部分 native 调用会释放 GIL，纯 Python admission 与 launch 包装仍可能争抢 GIL。应测整批周期、CPU 调用栈和 GPU idle，而不是只看多了一条 worker 线程。

#### 开启与移植检查：先证明边界，再比较吞吐

```bash
# 要求 disagg PREFILL、PP=1，并保持 overlap scheduler 开启
export SGLANG_ENABLE_PREFILL_FWD_THREAD=1
export SGLANG_PREFILL_FWD_THREAD_AHEAD=1
```

两个开关默认关闭。只开前者是 off-thread 验证模式；开启 AHEAD 才新增 admission 并发。保留 `--disable-overlap-schedule` 会落到普通循环，这两个变量不会改变入口。

移植到 GLM DSA CP8 等新路径时，至少检查：

- Forward/backend 是否修改了 scheduler 所假设只读的管理状态；临时全局 context、KV 分片 plan、layer-transfer counter 是否跨线程共享。
- Schedule/forward/gather/load/copy 各流的读写集和 event 是否完整，去重重指向和页回收是否有保护。
- Snapshot 是否覆盖所有原地变化的字段；logprob、hidden states、grammar、chunk 续块和 Abort 是否仍正确。
- Attention/EP collective 与控制面 collective 是否分离，各 rank 的 admission 和停止决策是否一致。
- 不要直接启用限定 TP1/CP1 的 closed-admission、forward-time transfer polling 或 V4 metadata 快路。
- Trace 的 launch 已移到 worker：GPU kernel 仍应按 correlation 归属；CPU scheduler phase 和 HiCache load 可能在另一线程，不能再按“同一线程上的前一个 load”机械配对。

A/B 建议分为旧普通 overlap、thread-only、thread+AHEAD，再单独加模型允许的 metadata/cache 快路。负载、命中率、chunk 和并行配置保持一致，同时验证资源不泄漏和输出正确，才能把线程收益与其他融合、缓存及组批策略的收益分开。

### 怎样判断是否真的实现了“零暴露开销”

首先区分两个量：

- **Forward gap**：上一批 forward 最后一个设备操作结束，到下一批第一个设备操作开始。里面可能有缓存读写或其他 GPU 工作。
- **全 GPU idle**：所有 stream 都没有 kernel、copy 等工作。它更直接反映设备没有被喂到工作，但仍需检查 CPU 提交时间和设备依赖才能归因。

CPU phase 很长不自动等于 GPU 很空闲；CPU 等待也可能已被 GPU 计算隐藏。反过来，某个 gap 结束时的 launch 调用栈，只表示“下一项工作从哪里提交”，不能把整段空档全部记在那个函数头上。

可用一个理想化模型理解收益：每批设备工作为 `G`，原本暴露的 CPU 工作为 `C`，串行周期约为 `G + C`；若所有相关依赖都能跨批流水，资源供给充足，且 `C` 已包含对应主机工作，稳态周期才可能接近 `max(G, C)`。真实系统还包含不可重叠的边界、通信、I/O 和不同批次的抖动，不能把这个理想式当作收益保证。

验证时应在相同负载、命中率、chunk 和并行配置下，同时观察：

1. 有效 token 吞吐、TTFT/TBT，而非仅 CPU 函数耗时。
2. 全 stream 的 GPU idle、CPU launch 时刻和跨批重叠。
3. batch 填充、在途请求数和资源预留是否改变。
4. KV 页是否泄漏，Abort/flush/drain 是否正确，输出是否符合精度要求。

若等待实际来自历史 KV AllGather、indexer 工作量或缓存 I/O，调度流水线不会删除这些工作。它能做的是让已有工作更早准备、更好衔接，并减少原本可避免的设备空档。

### 小结

Zero-overhead scheduler 的核心不是“多一个线程”，而是**把提交、设备完成与 CPU 确认拆开，用在途账本、设备结果接力和受完成条件约束的资源生命周期，允许不同 batch 的阶段形成流水线**。先提交下一批 forward，再消费上一批结果，是最基本的执行顺序；forward worker、continuous admission、metadata 与缓存准备流水线是在不同瓶颈下的进一步实现。衡量它是否成功，要看 CPU 管理开销是否真正退出 GPU 关键路径，同时保留正确的数据依赖和回收边界。

相关概念：[Batch](./batch_design.md)、[Chunked Prefill](./chunked_prefill.md)、[HiCache](./hicache.md)、[CUDA Execution](./torch_cuda_execution.md)、[CUDA Stream](./cuda_stream.md)。
