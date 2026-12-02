% HiCache

Prefix Cache（Radix Tree）的价值在于：多轮对话、共享 system prompt、Agent 反复读同一段上下文时，已经算过的 KV 不必重算。但它只能缓存放得进显存的那部分。显存要先装权重和激活，留给 KV 的通常只有几十 GB；一旦并发上来，Radix Tree 只能不停驱逐，被驱逐的前缀下次再来就得重新 prefill。

问题在于，被驱逐的 KV 并不是没用了，只是暂时放不下。同一台机器上往往还有上 TB 的 Host DRAM，集群里还有分布式存储，它们比显存慢，但比重算便宜得多：从 Host 拷回一段 KV 的时间，通常远小于把这段前缀重新 prefill 一遍的时间。

于是问题变成：**能不能让 Prefix Cache 跨越多种存储介质，把显存当作最热的一层缓存，而不是唯一的一层？** 这件事有三个难点：

1. **寻址**：同一段前缀的 KV 可能在显存、内存或远端存储，调度器要能一眼看出「它在哪」。
2. **搬运不能拖慢前向**：从慢层拉回数据的延迟必须藏起来，不能让 GPU 空等。
3. **两种搬运粒度互相冲突**：显存 ↔ 内存希望「按层」搬（为了和逐层前向重叠），内存 ↔ 存储希望「按页」搬（存储的 key 是页），同一份内存数据很难同时对两者友好。

SGLang 的 HiCache（`--enable-hierarchical-cache`）就是对这三个问题的回答。

### 核心抽象：一棵树，三层存储

HiCache 没有为每一层各建一套缓存，而是**扩展了同一棵 Radix Tree 的节点**：一个节点代表一段前缀，它在哪一层，就看节点上哪些字段非空。

- **L1 · GPU HBM**：`node.value` 存设备 KV Pool 的槽位索引，attention 直接读。
- **L2 · Host Pinned DRAM**：`node.host_value` 存 Host KV Pool 的槽位索引。容量由 `--hicache-ratio`（相对设备池的倍数，默认 2.0）或 `--hicache-size`（GB，优先）决定。
- **L3 · 外部存储**：不占树上的槽位，只按每页的内容哈希（`node.hash_value`）寻址，由 `--hicache-storage-backend` 指定（`file`、`mooncake`、`hf3fs`、`nixl`、`aibrix` 等，也可以通过 `dynamic` 动态加载自定义类）。

![HiCache 三层架构与节点状态](../docs/WikiImage/hicache_tiers.svg)

这个设计的关键在于：**层级归属就是节点状态，驱逐就是把字段置空。**

- `value` 和 `host_value` 都非空：热数据，在 L1 直接复用。
- `value` 为空（`evicted`）、`host_value` 非空（`backuped`）：只在 L2，命中后要 `load_back` 拉回 L1。
- 树上没有节点、但 L3 查得到哈希：只在 L3，要先 prefetch 回 L2，再作为 host 节点插回树上。

数据只在**相邻两层**之间流动：L1 ↔ L2 是 PCIe 上的 D2H / H2D，L2 ↔ L3 是存储 I/O。L3 后端注册的始终是 Host 内存，从不直接接触显存，所以「SSD → GPU」一定分两段走（硬件层面的原因见 [Host Device Interconnect](./host_device_interconnect.md)）。

L3 只认哈希、不认树，这带来了一个额外的好处：它不需要知道树的形状，因此可以在多个实例之间、跨进程重启共享。L1 / L2 是单实例私有的缓存，L3 才是集群级的 KV 仓库。

围绕这个抽象，有三个关键的设计决策，各对应一个启动参数：

| 决策 | 参数 | 默认值 |
| --- | --- | --- |
| L1 的 KV **什么时候**写到 L2 | `--hicache-write-policy` | `write_through` |
| L2 里的 KV **怎么摆** | `--hicache-mem-layout` | `page_first` |
| L1 ↔ L2 **由谁来搬** | `--hicache-io-backend` | `kernel` |

### 写策略：什么时候把 L1 写到 L2

写到 L2 的时机是一个经典的缓存取舍：**越早写，PCIe 写流量越大，但驱逐几乎免费；越晚写，流量越省，但写的成本被推到驱逐这条关键路径上。** `--hicache-write-policy` 提供三档：

![三种写策略对比](../docs/WikiImage/hicache_write_policy.svg)

- **`write_through`（默认）**：节点插入树时就异步写 L2（命中阈值为 1）。驱逐 L1 时节点已经有备份，只需释放显存槽位、把节点降级为 host-only，不需要等任何拷贝。代价是每段新算出的 KV 都要走一次 D2H，哪怕它以后再也不会被用到。
- **`write_through_selective`**：节点被命中第 2 次才写 L2（阈值为 2）。只备份确实被复用过的前缀，省掉一次性请求的写流量；代价是只被用过一次的节点在驱逐时没有备份，直接删掉，下次只能重算。
- **`write_back`**：平时完全不写，驱逐时才把未备份的节点写到 L2，并**同步等待**写完才释放显存；L2 也满了就整棵子树丢弃。写流量最少，但把 D2H 延迟放进了驱逐路径，代码注释里标明这条路径将来会废弃。

开启 L3 时，写策略同样决定了 L3 里有什么：只有 L2 写入确认（ack）之后，节点才会继续被 backup 到 L3。

### 内存布局：同一份 KV，两种搬运粒度

Host Pool 里 KV 的摆放顺序看起来是个实现细节，实际上它决定了两条数据通路各自是否「连续」：

- **L2 → L1 按层加载**：为了和逐层前向重叠，一次拷一整层的若干 token，希望**同一层的 token 连续**。
- **L2 ↔ L3 按页存取**：L3 的 key 是页哈希，一次存取一整页的所有层，希望**同一页的所有层连续**。

两个愿望在内存里是互相冲突的。`--hicache-mem-layout` 就是在这两者之间选一个折中点：

![Host Pool 的几种内存布局](../docs/WikiImage/hicache_mem_layout.svg)

- **`layer_first`**：`[layer, token, head, dim]`，和设备池同构。按层加载只有一段，最省事；但一页数据被拆成每层一小块，写 L3 时要传 `2 × layer_num` 个指针。Mooncake 不接受这种布局，启动时会被自动改掉。
- **`page_first`（默认）**：`[token, layer, head, dim]`，一个 token 的所有层挨在一起，一页就是一段连续内存，写 L3 只需要 K、V 两个指针，最适合零拷贝。代价是按层加载时，每个 token 的一层只是一小段，必须由 GPU kernel 按步长 gather。
- **`page_first_direct`**：`[page, layer, page_size, head, dim]`，页内再按层排。一页仍然整体连续（对 L3 友好），按层加载时每页每层也有 `page_size` 个 token 连续（对 memcpy 友好），两边都退化到「页」粒度。
- **`page_head`**：`[page, head, page_size, layer, dim]`，每个 head 在页内连续。用于不同 TP 规模的实例共享 L3：配置 `tp_lcm_size` 后，页可以按 head 切分存取。
- **`page_first_kv_split`**：昇腾 MLA 专用，latent 与 rope 部分各占一块 buffer，与 NPU 设备池的布局对齐。

布局对 L3 的影响是实打实的：存储后端的零拷贝路径要求一页是一段地址连续的内存（NIXL 走 O_DIRECT 时还要求页步长按 4KB 对齐），所以 NIXL 只在 `page_first` / `page_first_direct` 下自动开启零拷贝（其他布局退回经过中间缓冲的拷贝），UMBP 只接受 `page_first`、`page_first_direct`、`page_head`，3FS 也会根据布局计算每页字节数。

### IO 后端：L1 ↔ L2 由谁来搬

确定了布局，下一个问题是谁来执行 L1 ↔ L2 的拷贝。GPU 上有两种搬运者，`--hicache-io-backend` 在它们之间选择：

![kernel 与 direct 两种 IO 后端](../docs/WikiImage/hicache_io_backend.svg)

- **`kernel`（默认）**：GPU 的 SM 自己搬。Host Pool 经过 `cudaHostRegister` 映射进 GPU 地址空间后，kernel 可以直接拿 Host 指针做 load/store，每个 warp 用 8 字节非临时访存搬一个 item。索引列表放在 GPU 上，任意步长、任意离散的页都能在一次 launch 里完成，这正是 `page_first` 能用的前提。代价是占用 SM，和前向计算争抢资源。
- **`direct`**：Copy Engine 搬。CPU 拿到索引后，把源、目标都连续的 token 合并成段，每段发一次异步 copy（CUDA 12.8+ 的 `page_first_direct` 路径可以合并成一次 `cudaMemcpyBatchAsync`）。不占 SM，但段越碎调用越多，所以只和「能切出大段」的布局搭配：`layer_first` 或 `page_first_direct`。
- **`kernel_ascend`**：昇腾 NPU 专用，NPU 上开启 HiCache 时会被强制设置。

布局与后端是绑在一起选的。`ServerArgs._handle_hicache` 会在启动时按固定顺序修正不兼容的组合：

1. **布局 ↔ 后端**：`page_first + direct` 自动改为 `page_first_direct`；`page_first_direct + kernel` 自动改用 `direct`。
2. **存储 ↔ 布局**：`mooncake + layer_first` 按 IO 后端改为 `page_first` 或 `page_first_direct`，不改 IO 后端。

所以实践中常见的组合只有两个：默认的 `kernel + page_first`（SM 搬、L3 零拷贝），以及 `direct + page_first_direct`（不占 SM，适合计算很紧的场景）。

### 读路径：把延迟藏起来

有了写策略、布局和搬运者，再看一个请求是怎样把前缀从慢层拉回来的。HiCache 的思路是：**每一层的延迟都藏在一个本来就存在的等待里。**

![请求读路径与按层流水](../docs/WikiImage/hicache_read_path.svg)

1. **入队时 match_prefix**：沿树走一遍，得到 L1 命中的设备索引和继续往下只在 L2 的长度。剩下的 token 按页哈希去 L3 查询。
2. **排队期 L3 → L2**：后台 prefetch 线程先查 L3 命中多少页，再按命中数分配 Host 槽位，把数据拉回 L2，完成后作为 host 节点插回树上。这段时间请求本来就在等调度，L3 的延迟藏在排队里。不足 256 token（`prefetch_threshold`）的前缀不值得预取。
3. **调度时 L2 → L1**：`init_load_back` 一次性为这段前缀申请显存槽位（不够就先驱逐），要么全拉、要么不拉；太短（少于 10 token）的直接重算更划算。
4. **前向时逐层等待**：`load_stream` 每拷完一层就记一个 CUDA event，设备 KV Pool 在取第 i 层 KV 前只等第 i 层的 event。第 0 层算的时候第 1 层正在拷，L2 的延迟藏在逐层前向里。

排队期结束时如果预取还没完成，由 `--hicache-storage-prefetch-policy` 决定怎么办：`best_effort` 不等，有多少用多少；`wait_complete` 一直等到完成；`timeout`（默认）按 `2s + 0.1s × token数/1024` 计算超时，上限 30s，这三个参数都可以在 `--hicache-storage-backend-extra-config` 里调整。多个 TP rank 之间会做一次 all-reduce，取所有 rank 都完成的最小页数，保证各 rank 的树一致。

执行链路如下：

```text
  get_next_batch_to_run
    └─ tree_cache.ready_to_load_host_cache()
         └─ cache_controller.start_loading()
              └─ 在 host_to_device_stream 上提交逐层 L2 → L1 搬运
              └─ 每完成一层，record 对应 CUDA event
    └─ new_batch.hicache_consumer_index = producer_index

  run_batch
    └─ tp_worker.set_hicache_consumer(batch.hicache_consumer_index)
    └─ model forward 访问第 i 层 KV buffer
         └─ layer_transfer_counter.wait_until(i)
              └─ current_stream().wait_event(load_events[i])
```

#### 1. Scheduler 把本次 load 的 event generation 绑定到 batch

构造 prefill batch 时，scheduler 会触发 HiCache load，并把返回的 producer index 保存到 batch：

```python
  new_batch.hicache_consumer_index = (
      self.tree_cache.ready_to_load_host_cache()
  )
```

batch 构造与 consumer index

start_loading() 内部会轮换一个 LayerLoadingEvent，然后在 host_to_device_stream 上提交所有层的 load。每层完成后调用：

```python
  on_layer_done(layer_id)
```

对应的 LayerLoadingEvent.complete(layer_id) 会记录该层的 CUDA event。逐层提交 · event 记录

#### 2. run_batch 设置当前 batch 要等待的 event 集合

进入 forward 前，TP worker 执行：

```python
  self.set_hicache_consumer(batch.hicache_consumer_index)
```

这只是设置 LayerDoneCounter.consumer_index，本身不会阻塞 CPU。worker 设置 consumer

#### 3. 第 i 层访问 KV 时插入第 i 层 wait event

以普通 KV pool 为例：

```python
  def get_key_buffer(self, layer_id):
      if self.layer_transfer_counter is not None:
          self.layer_transfer_counter.wait_until(layer_id - self.start_layer)
      return self._get_key_buffer(layer_id)
```

get_value_buffer() 也有相同逻辑。KV buffer 读取

wait_until() 最终执行：

```python
  self.events[self.consumer_index].wait(threshold)
```

而 LayerLoadingEvent.wait() 执行：

```python
  device_module.current_stream().wait_event(
      self.load_events[layer_index]
  )
```

因此插入的是当前 forward stream 对 HiCache load stream 的 CUDA event 依赖。等待实现

#### 4. 实际依赖关系

对第 i 层：

```text
  L2 → L1 load(layer i)
            │
            └─ record load_done[i]
                           │
  forward stream ─ wait_event(load_done[i])
                           │
                           └─ attention(layer i) 读取 KV
```

因此：

```text
  load(layer 0) → attention(layer 0)
  load(layer 1) → attention(layer 1)
  load(layer 2) → attention(layer 2)
  ...
```

第 i+1 层的 load 可以和第 i 层的 forward 同时执行：

```text
  H2D stream     load(0) → load(1) → load(2) → load(3) ...
                           │
  Forward stream          wait(0) → layer0 → wait(1) → layer1 ...
```

如果 load(i) 已经完成，wait_event(i) 基本不会造成额外等待。如果 forward 走到第 i 层时搬运还没完成，forward stream 会在该位置等待。

#### 5. 是否需要显式同步

需要，但同步粒度是每层 CUDA event：

- 需要 load(i) 和 forward(i) 之间的依赖，否则 forward 可能读取尚未完成的 L1 KV。
- 不需要 CPU synchronize()。
- 不需要等待全部层 load 完成。
- 不需要在 get_next_batch_to_run 和 run_batch 之间做全局 barrier。

需要注意，代码中的依赖是由 KV pool 的 get_key_buffer()、get_value_buffer() 等访问入口建立的。模型 attention backend 必须通过这些接口获取 KV buffer。代码也明确说明
这些接口带有 layer-wise KV loading synchronization，内部直接访问 _get_key_buffer() 会绕过这个保护。KV pool 注释与实现

对于 DSA indexer、SWA、Mamba 等 cache pool，也有同样的 wait_until(layer_id) 入口。具体等待点可能是 index-K buffer、full KV buffer、SWA buffer 或 Mamba state，取决
于该层使用的 cache 类型。DSA cache 等待 · Mamba cache 等待

当前 profile 里看到 hicache.start_loading 与 scheduler.run_batch overlap，正是这套逐层 CUDA event 依赖工作的结果。

### 结合实现

代码集中在 `python/sglang/srt/` 下的几个文件，各自对应上面的一个抽象：

| 抽象 | 位置 |
| --- | --- |
| 三层状态的树：`HiRadixCache`（写策略、驱逐、`load_back`、prefetch 的树侧逻辑） | `mem_cache/hiradix_cache.py` |
| 数据平面：`HiCacheController`（`write_stream` / `load_stream`、`LayerDoneCounter`、prefetch / backup 线程） | `managers/cache_controller.py` |
| L2：`HostKVCache` 基类与 `MHATokenToKVPoolHost` / `MLATokenToKVPoolHost`（布局 × 后端分发） | `mem_cache/pool_host/` |
| L3：`HiCacheStorage` 接口与各后端 | `mem_cache/hicache_storage.py`、`mem_cache/storage/` |
| 参数定义与自动修正 | `server_args.py`（`_handle_hicache`） |
| 传输 kernel | `sgl-kernel/csrc/kvcacheio/transfer.cu` |

几个值得知道的工程细节：

- **写策略只是一个阈值**。`HiRadixCache` 里 `write_through_threshold = 1 if write_through else 2`，节点每被插入或命中一次，`_inc_hit_count` 就加一，到阈值就调用 `write_backup`；`write_back` 直接跳过计数。写策略还可以在 attach 存储后端时动态修改。
- **备份必须是从根开始的连续前缀**。`write_backup` 在父节点尚未备份时直接跳过，这保证了 `match_prefix` 往上找 `last_host_node` 时不会遇到「中间断开」的情况，L3 的前缀哈希链也因此成立。
- **布局只改步长，不复制数据**。`page_first` 下 Host Pool 的 shape 是 `[2, token, layer, head, dim]`，初始化时用 `transpose(0, 1)` 得到每层的跨步视图并预先算好每层的指针表，按层加载的 kernel 直接吃这些视图，自己处理不同的 src / dst 步长。
- **`page_first` 的写回经过显存中转**。D2H 写入 `page_first` 时目标是跨步的，直接写很零碎；JIT 可用时会先在显存里按 `page_first` 顺序拼好（每次最多 64 页的 staging buffer），再整块写回 Host。
- **按层同步是三缓冲的**。`LayerDoneCounter` 维护 3 组 per-layer event，供 overlap 调度下「上一批还在用、下一批已经开始加载」的场景轮换使用。

### 小结

HiCache 的核心是把「KV 在哪一层」变成 Radix Tree 节点上的状态：`value` 表示在显存，`host_value` 表示在内存，L3 只认页哈希。这样调度器仍然只面对一棵树，驱逐就是把字段置空，命中就是把字段补上。围绕这个抽象，三个参数各自回答一个问题：`--hicache-write-policy` 决定写 L2 的时机，在写流量和驱逐成本之间取舍；`--hicache-mem-layout` 决定 Host 里 KV 的摆放顺序，在「按层加载」和「按页存取」之间取舍；`--hicache-io-backend` 决定由 SM 还是 Copy Engine 来搬，它能不能用、划不划算取决于布局切出了多少连续段。三层的延迟则分别藏在排队、逐层前向和后台线程里，不让 GPU 空等。
