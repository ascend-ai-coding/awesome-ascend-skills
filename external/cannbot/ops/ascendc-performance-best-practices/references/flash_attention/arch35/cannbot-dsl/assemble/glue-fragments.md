# FA 胶水：关键代码片段（拼接件，按易错等级排序）

本篇是第 5 层**胶水**的代码片段，与[惯用法](glue-idioms.md)配套：惯用法讲规则，本篇给可直接拼装的代码与拼接点。

> 定位：把已验证（逐位一致）的实现拆成**可拼接的片段**。每段给出：拼接点（接在哪、前置依赖）、代码、易错点（含三轮盲测实测翻车模式）。
> 使用方法：baseline 保留其数值路径（softmax/gather 内核），按 F1→F6→F4→F5→F7→F2/F3 顺序拼接结构骨架；每拼一段跑一次逐位门禁 + Task Duration。
> 完整参考实现仍在 [整类投放件 M0-M4](index.md)（逐模块独立文件，出处行号见各模块标注）；表达层规则见 [实施惯用法](glue-idioms.md)。

**易错等级总表**（★ 越多越易错，来自三轮盲测）：

| 片段 | 内容 | 易错度 | 典型翻车 |
|---|---|---|---|
| F1 | 缓冲/通道声明区 | ★★★ | L0 无显式视图→拆块拷贝布局被推导改写（数值错） |
| F2 | AIC 主循环（tick 编排+handle 传递） | ★★★★★ | 消费序错→死锁/错配；handle 少 carry 一 tick→PV 读错代 |
| F3 | AIV 主循环（I/G/S/U 延迟线） | ★★★★★ | 延迟拍数错→读写竞速；gather 分半夹 softmax 的位置错 |
| F4 | compute_qk（L0B 双半装配） | ★★★★ | NZ offset 换算错→静默错位 |
| F5 | compute_pv（分区 fixpipe 落 acc/pv 半区） | ★★★★+ | 重绑视图后 partition→静默误译（行0对/其余偏） |
| F6 | store_score / store_p（跨核交接） | ★★ | unit_flag 链尾忘发 3 |
| F7 | output_half / finish_half（O 原地三态） | ★★★★ | 所有权 ack 缺失→下 tick 阻塞；版本链断裂 |

---

## F1 缓冲/通道声明区（★★★）

拼接点：`_SparseMatmul.__init__` 与 attention 主类的 `__init__`。前置：常量块（TILE_M/TILE_S2/MM_FEATURE_CHUNK/GATHER_CHUNK_ROWS/PIPELINE_SLOT_COUNT=3/SOFTMAX_STATE_SLOTS=2/PIPELINE_STAGE_COUNT=4/PIPELINE_DRAIN_TICKS=3）。

```python
# ---- _SparseMatmul.__init__：L1 双环 + Q 双代 + L0 显式视图 ----
# Two 64-row KV rings, each depth 3. Vector writes a future tile
# while Cube reads the current one. Cube selects each read slot once,
# then carries the same handle from QK to the following PV.
self.right_lower = RingBuffer(MemLoc.L1, dtype_16, make_layout((TILE_S2 // 2, DIM_NOPE)),
                           depth=PIPELINE_SLOT_COUNT)
self.right_upper = RingBuffer(MemLoc.L1, dtype_16, make_layout((TILE_S2 // 2, DIM_NOPE)),
                           depth=PIPELINE_SLOT_COUNT)
self.q_lower = [Buffer(MemLoc.L1, dtype_16, make_layout((group_size // 2, width)),
                       data_format="nz") for width in (384, 384, 128)]
self.q_upper = [Buffer(MemLoc.L1, dtype_16, make_layout((group_size // 2, width)),
                       data_format="nz") for width in (384, 384, 128)]
# Four operand slots; independent QK and per-feature PV accumulators.
# NZ 顺序为 (N1, M1, M0, N0)，无额外间距时 N1 步长为整帧行数 × 16。
self.l0a = RingBuffer(
    MemLoc.L0A, dtype_16, make_layout((TILE_M, TILE_S2)), depth=4,
    data_format="nz", physical_layout=_nz_layout(TILE_M, TILE_S2),
)
self.l0b = RingBuffer(
    MemLoc.L0B, dtype_16, make_layout((TILE_S2, MM_FEATURE_CHUNK)), depth=4,
    data_format="nz", physical_layout=_nz_layout(TILE_S2, MM_FEATURE_CHUNK),
)
self.qk_l0c = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((TILE_M, TILE_S2)), depth=1)
self.pv_l0c = [Buffer(MemLoc.L0C, dtypes.float32, make_layout((TILE_M, MM_FEATURE_CHUNK)))
               for _ in range(DIM_NOPE // MM_FEATURE_CHUNK)]
```

```python
# ---- 主类 __init__：跨核接力棒 + AIV 侧暂存 ----
self.qk_ub = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((self.vec_m, TILE_S2)),
                     depth=2)
self.pv_halves = [RingBuffer(MemLoc.UB, dtypes.float32, make_layout((self.vec_m * 2, 256)),
                          depth=1) for _ in range(2)]
# Both AIV partitions form one P tile for the AIC.
self.p_channel = RingBuffer(MemLoc.L1, dtype_16, make_layout((group_size, TILE_S2)),
                         depth=1)
# Ping-pong sparse loads on Vec0: depth=2 lets the gather DMA (mte2) of
# the next chunk overlap the nd2nz (vec) of the current chunk.
self.stage0 = [Buffer(MemLoc.UB, dtype_16, make_layout((GATHER_CHUNK_ROWS, self.qk_dim)))
               for _ in range(2)]
self.nz_staging = [Buffer(MemLoc.UB, dtype_16, make_layout((GATHER_CHUNK_ROWS, DIM_NOPE)),
                          data_format="nz",
                          physical_layout=_nz_layout(
                              GATHER_CHUNK_ROWS, DIM_NOPE, NZ_BLOCK_BYTES // BYTES_PER_16BIT_ELEMENT,
                          ))
                   for _ in range(2)]
# Load indices one Vector tick ahead, so gather does not wait for
# the preceding softmax/update before issuing its GM reads.
self.idx_buf = [Buffer(MemLoc.UB, dtypes.int32, make_layout((1, TILE_S2))) for _ in range(2)]
```

易错点：

1. L0A 和 L0B 显式指定 `physical_layout`。使用 M0 的 `_nz_layout`，按 `(N1, M1, M0, N0)` 排列并保留整帧行距。
2. **显式 pitch ⇔ matmul extent 必须全静态**：声明显式视图后，`'cannir.matmul' op explicit L0 physical pitch must be statically compatible with the matmul M/N extent`——所以 F4/F5 里 `valid_n = TILE_S2`（保距）不是优化选择而是**硬前置**；PV 的 N 也必须静态（per-chunk L0C buffer）。
3. 同核 Q 双代使用普通 Buffer 列表，跨核 KV 交接使用 RingBuffer。见惯用法 §3。
4. `pv_halves` 形状是 `(vec_m*2, 256)`=64 行：rows 0-31 留作 acc 区、rows 32-63 是进料区——**声明时就决定**，不是使用时临时切。
5. L1 台账自检：双环 384KB + Q 112KB + p_channel 16KB = 512KB 贴顶；多声明任何一个槽即超限（表现为分配期错误）。

## F6 store_score / store_p（★★，先拼，被 F4/F5/F7 依赖）

```python
def store_score(self, qk_ub, valid_n):
    """Split L0C score rows across AIVs while preserving TILE_S2 pitch."""
    score = _bounded_local(
        self.qk_l0c.next_read(), (self.group_size, TILE_S2), (self.group_size, TILE_S2),
    )
    mem_copy(qk_ub.next_write(), score.partition(dim=0), options=copy_options(unit_flag=3))

def store_p(self, p_l1_ch):
    """p_ub -> the explicit per-AIV M tile of the shared L1 slot."""
    mem_copy(
        p_l1_ch.partition(dim=0, part_id=self.subblock_idx),
        self.p_ub.next_read(),
    )
```

易错点：score fixpipe 是链尾 → `unit_flag=3`；`partition(dim=0)` 直接施加在 L0C/L1 通道张量上（硬件按行劈给两个 AIV / 按 subblock 取半），**原版中先重绑窗口再 partition 曾出现静默误译**。

## F4 compute_qk（★★★★）

拼接点：`_SparseMatmul`。前置：F1 声明、`load_q_wide/load_q_tail`（普通 Buffer 数组写法）。

```python
@jit
def compute_qk(self, right_lower, right_upper, valid_n, q_slot):
    """Accumulate eight 64-feature slices into one score tile."""
    valid_n = TILE_S2
    m = self.group_size
    score = _bounded_local(
        self.qk_l0c.next_write(), (m, valid_n), (m, TILE_S2)
    )
    set_mmad_direction("m")
    # L1 retains the TILE_S2 pitch when valid_n is smaller.
    for feature in range_constexpr(0, DIM_NOPE, MM_FEATURE_CHUNK):
        width = MM_FEATURE_CHUNK
        a = from_tensor(self.l0a.next_write(), layout=make_layout((m, width)))
        b = _bounded_local(self.l0b.next_write(), (valid_n, width), (TILE_S2, width))
        for h in range_constexpr(2):
            q_slots = self.q_lower if h == 0 else self.q_upper
            if const_expr(feature < 384):
                q = tile_slice(q_slots[:2][q_slot], (m // 2, width), (0, feature // width))
            else:
                q = tile_slice(q_slots[2], (m // 2, width), (0, (feature - 384) // width))
            qa = tile_slice(a, (m // 2, width), (h, 0))
            mem_copy(qa, q)
        for half in range_constexpr(2):
            source = right_lower if half == 0 else right_upper
            k = tile_slice(source, (TILE_S2 // 2, width), (0, feature // width))
            dst = tile_slice(b, (TILE_S2 // 2, width), (half, 0))
            mem_copy(dst, k)
        matmul(score, a, b, init=(feature == 0), unit_flag=3 if feature + MM_FEATURE_CHUNK == DIM_NOPE else 2)
    if const_expr(self.has_rope):
        q = from_tensor(self.q_rope_l1, layout=make_layout((m, DIM_ROPE)))
        k_root = from_tensor(self.k_rope_l1, layout=make_layout((TILE_S2, DIM_ROPE)))
        k = _bounded_local(
            k_root, (valid_n, DIM_ROPE), (TILE_S2, DIM_ROPE)
        )
        a = from_tensor(self.l0a.next_write(), layout=make_layout((m, DIM_ROPE)))
        b = _bounded_local(
            self.l0b.next_write(), (valid_n, DIM_ROPE),
            (TILE_S2, DIM_ROPE)
        )
        mem_copy(a, q)
        mem_copy(b, k)
        matmul(score, a, b, init=False)
```

易错点：

1. QK 通过 `tile_slice(b, (TILE_S2 // 2, width), (half, 0))` 选取上半帧或下半帧，N1 步长始终以整帧为准。
2. `init=(feature == 0)` 只清零首 chunk；链中 `unit_flag=2`、链尾 `3`（惯用法 §6）。
3. 宽/尾 Q 段分派：`feature < 384` 走双代宽段（`q_slot`），否则走尾段（固定下标 2）。
4. `valid_n` 固定为 TILE_S2（L1 保距），有效行由 V 侧清零+mask 兜底。

## F5 compute_pv（★★★★+，静默误译最高发）

```python
@jit
def compute_pv(self, right_lower, right_upper, p_l1, valid_n, result_lo, result_hi, first):
    """[G,valid_n] @ [valid_n,512], retaining static NZ storage pitch."""
    valid_n = TILE_S2
    set_mmad_direction("n")
    m = self.group_size
    p = _bounded_local(p_l1, (m, valid_n), (m, TILE_S2))
    a = _bounded_local(
        self.l0a.next_write(), (m, valid_n), (m, TILE_S2)
    )
    mem_copy(a, p)
    for feature in range_constexpr(0, DIM_NOPE, MM_FEATURE_CHUNK):
        b = from_tensor(
            self.l0b.next_write(), layout=make_layout((MM_FEATURE_CHUNK, TILE_S2)),
            data_format="nz",
        )
        for half in range_constexpr(2):
            source = right_lower if half == 0 else right_upper
            v = tile_slice(source, (TILE_S2 // 2, MM_FEATURE_CHUNK), (0, feature // MM_FEATURE_CHUNK))
            dst_b = tile_slice(b, (MM_FEATURE_CHUNK, TILE_S2 // 2), (0, half))
            mem_copy(dst_b, v.permute(1, 0))
        dst = self.pv_l0c[feature // MM_FEATURE_CHUNK]
        matmul(dst, a, b, init=True)
        root = result_lo if feature < DIM_NOPE // 2 else result_hi
        if first != 0:
            target = tile_slice(root, (m // 2, DIM_NOPE // 2), (0, 0))
            mem_copy(tile_slice(target, (m // 2, MM_FEATURE_CHUNK),
                                (0, (feature // MM_FEATURE_CHUNK) % 4)),
                     dst.partition(dim=0))
        else:
            target = tile_slice(root, (m // 2, DIM_NOPE // 2), (1, 0))
            mem_copy(tile_slice(target, (m // 2, MM_FEATURE_CHUNK),
                                (0, (feature // MM_FEATURE_CHUNK) % 4)),
                     dst.partition(dim=0))
```

易错点（**全部来自实测翻车**）：

1. **分区 fixpipe 骨架**：`dst.partition(dim=0)` 直接施加在 L0C buffer 上；目的侧用 `tile_slice(root, ...)` 在通道根张量上选半区——`(0,0)`=acc 区（首 tile 直写累加器）、`(1,0)`=进料区。**先对 L0C 重绑窗口再 partition → 静默误译：每 AIV 行 0 正确、行 1-31 同量级小偏差**（盲测第 2 轮 G1）。
2. 列位置：`(feature // MM_FEATURE_CHUNK) % 4`——256 宽半区内第 chunk%4 个 64 列块。
3. V 是**转置**进 B（`v.permute(1, 0)`，mmad direction n）。
4. 每个 D-chunk 的 L0C `init=True`（独立清零，不是跨 chunk 累加）。

## F7 output_half / finish_half（★★★★）

拼接点：softmax 向量类。前置：F5 的 pv_halves 双半区约定。

```python
@jit
def output_half(self, result, sm_sum_buf, sm_exp_buf, first, last, half,
                output_heads, output_head):
    width = self.tile_d // 2
    acc = tile_slice(result, (self.tile_vec_m, width), (0, 0))
    pv = tile_slice(result, (self.tile_vec_m, width), (1, 0))
    if first != 0:
        # First PV lands directly in the persistent accumulator; this access
        # acknowledges ownership without copying the entire tile in VECTOR.
        with vf(mode="simd"):
            lane, _ = rr.update_mask(1, elem_bits=32)
            value = rr.vload(acc, 0)
            rr.vstore(acc, 0, value, lane)
        if last != 0:
            self.finish_half(acc, acc, pv, sm_sum_buf, None, half, output_heads, output_head)
    elif last != 0:
        self.finish_half(pv, acc, pv, sm_sum_buf, sm_exp_buf, half, output_heads, output_head)
    else:
        with vf(mode="simd"):
            full, _ = rr.update_mask(64, elem_bits=32)
            for row in range(self.tile_vec_m):
                exp_b = rr.vload_broadcast(sm_exp_buf, row)
                for col in range_constexpr(0, width, 64):
                    off = row * width + col
                    pre = rr.vload(acc, off)
                    cur = rr.vload(pv, off)
                    val = rr.vmadd(pre, exp_b, cur, mask=full)
                    rr.vstore(acc, off, val, full)

@jit
def finish_half(self, cur_buf, acc, out_buf, sm_sum_buf, sm_exp_buf, half,
                output_heads, output_head):
    width = self.tile_d // 2
    out = from_tensor(out_buf, self.dtype_16, make_layout((self.tile_vec_m, width * 2)))
    with vf(mode="simd"):
        full, _ = rr.update_mask(64, elem_bits=32)
        zero = rr.vdups(0.0, dtypes.float32, mask=full)
        one = rr.vdups(1.0, dtypes.float32, mask=full)
        for row in range(self.tile_vec_m):
            sum_b = rr.vload_broadcast(sm_sum_buf, row)
            is_zero = rr.veqs(sum_b, 0.0, mask=full)
            safe_sum = rr.vselect(one, sum_b, cond_mask=is_zero)
            if const_expr(sm_exp_buf is not None):
                exp_b = rr.vload_broadcast(sm_exp_buf, row)
            for col in range_constexpr(0, width, 64):
                off = row * width + col
                cur = rr.vload(cur_buf, off)
                if const_expr(sm_exp_buf is not None):
                    pre = rr.vload(acc, off)
                    cur = rr.vmadd(pre, exp_b, cur, mask=full)
                val = rr.vdiv(cur, safe_sum, mask=full)
                val = rr.vselect(zero, val, cond_mask=is_zero)
                packed = rr.vcast(val, self.dtype_16, mask=full)
                rr.vstore_pack(out, row * width * 2 + col,
                               packed, full, pack_mode="b32_to_b16")
    rows = min(self.tile_vec_m, max(0, output_heads.shape[0] - output_head
                                   - self.subblock_idx * self.tile_vec_m))
    row_start = output_head + self.subblock_idx * self.tile_vec_m
    if rows > 0:
        mem_copy(output_heads[row_start:row_start + rows, half * width:(half + 1) * width],
                 out[0:rows, 0:width])
```

易错点：
1. **首 tile 只做 1-lane 读写**（`update_mask(1)`）确认所有权——写整 tile 会触发跨核版本校验；不 ack 则 producer 下 tick 阻塞。
2. 三态分支次序：`first` 优先组织（编译器控制路径校验要求）；首 tile 落 acc 区是 **AIC fixpipe 直写**的（F5），AIV 不搬运。
3. 中间 tile：`acc = acc·sm_exp + cur`（vmadd，原地写 rows 0-31）；cur 读 rows 32-63。
4. 末 tile 归一化在 **pv 区原地**：`(acc·se + cur)/l`，sum=0 安全除 1，`vstore_pack` b32→b16，再 mem_copy 本 AIV 的 32 行到 GM 的 `half*width` 列偏移处。
5. sm_exp_buf=None 的分支（首 tile 即末 tile）不能读 exp——`const_expr` 编译期剪枝。

## F2 AIC 主循环（★★★★★）

拼接点：主类 `_cube_program`。前置：F1/F4/F5/F6、`_prepare_sparse_query`/`_find_valid_end`/`_query_tile`（baseline 已有）。常量：`PIPELINE_STAGE_COUNT=4`、`PIPELINE_DRAIN_TICKS=3`、`EMPTY_QUERY_ID=-1`。

```python
@jit
def _cube_program(
    self,
    output: Tensor,
    query: Tensor,
    key: Tensor,
    indices: Tensor,
    query_rope: Tensor,
    key_rope: Tensor,
    sinks: Tensor,
    maxima: Tensor,
    sums: Tensor,
    workspace: Tensor,
    table: Tensor,
    cu_q: Tensor,
    cu_kv: Tensor,
    used_q: Tensor,
    used_kv: Tensor,
    scale: float,
):
    # Map this core to a query group and a head tile.
    core_group = self.block_idx // self.head_chunks
    head_offset = self.block_idx % self.head_chunks * TILE_M

    # Determine the query range assigned to this core.
    first_query = core_group * self.queries_per_group
    query_end = min(first_query + self.queries_per_group, self.total_queries)
    current_query = first_query
    query_count = query_end - first_query

    # Initialize sparse-block traversal and sequence-boundary state.
    sparse_idx = dtypes.int64(0)
    is_first_block = dtypes.int64(1)
    batch = dtypes.int64(0)
    sparse_end = dtypes.int64(0)
    is_query_active = dtypes.int64(0)

    # Keep each task descriptor until the last consumer has read it.
    depth = PIPELINE_STAGE_COUNT
    task_query_id = Array(dtypes.int64, depth)
    task_valid_kv_count = Array(dtypes.int64, depth)
    task_is_first_block = Array(dtypes.int64, depth)
    # Each tick gathers a new KV tile while older tiles move through
    # the following stages. Keep the drain ticks for delayed consumers.
    max_gather_tasks = query_count * (
        (self.sparse_count + TILE_S2 - 1) // TILE_S2
    )
    # CrossCore KV handoff: the AIV gather produces one L1 slot per tile and
    # the cube side consumes it once. QK reads the freshly consumed handle
    # and then advances to the next; PV reuses the handle QK read one tick
    # earlier (pv_lo, pv_hi), so both stages read the same slot.
    if query_count > 0:
        self.matmul.load_q_wide(self._query_tile(query, first_query, head_offset), first_query % 2)
    kv_lo = self.matmul.right_lower.next_read()
    kv_hi = self.matmul.right_upper.next_read()
    pv_lo, pv_hi = kv_lo, kv_hi
    for tick in range(max_gather_tasks + PIPELINE_DRAIN_TICKS):
        next_lo, next_hi = pv_lo, pv_hi
        write_slot = tick % depth
        # Stage 0: gather a KV tile and register its task.
        if current_query < query_end:
            # A new Query needs its batch and valid sparse range.
            if is_first_block != 0:
                sparse_idx = 0
                is_query_active = 0
                sparse_end = 0
                (
                    batch,
                    unused_kv_length,
                    unused_kv_end,
                    planned_sparse_end,
                    is_query_active,
                ) = self._prepare_sparse_query(
                    query, key, table, cu_q, cu_kv,
                    used_q, used_kv, current_query,
                )
                sparse_end = self._find_valid_end(
                    indices, current_query, planned_sparse_end,
                )

            # Gather at most one TILE_S2-sized block.
            valid_kv_count = dtypes.int64(0)
            if sparse_idx < sparse_end:
                valid_kv_count = min(TILE_S2, sparse_end - sparse_idx)
                sparse_idx += valid_kv_count

            # The last block lets the gather stage move to the next Query.
            is_last_block = 1 if sparse_idx >= sparse_end else 0
            task_query_id[write_slot] = current_query
            task_valid_kv_count[write_slot] = valid_kv_count
            task_is_first_block[write_slot] = is_first_block
            is_first_block = 0
            if is_last_block != 0:
                current_query += 1
                is_first_block = 1
        else:
            # Fill unused ticks so older tasks can finish the pipeline.
            task_query_id[write_slot] = EMPTY_QUERY_ID
            task_valid_kv_count[write_slot] = 0
            task_is_first_block[write_slot] = 0

        # Stage 1: compute QK for the tile gathered one tick ago.
        if tick >= 1:
            qk_slot = (tick - 1) % depth
            qk_query_id = task_query_id[qk_slot]
            qk_valid_kv_count = task_valid_kv_count[qk_slot]
            qk_is_first_block = task_is_first_block[qk_slot]
            if qk_query_id >= 0 and qk_valid_kv_count > 0:
                if qk_is_first_block != 0:
                    self.matmul.load_q_tail(self._query_tile(query, qk_query_id, head_offset))
                self._stage_qk(kv_lo, kv_hi, qk_valid_kv_count, qk_query_id % 2)
                next_lo, next_hi = kv_lo, kv_hi
                kv_lo = self.matmul.right_lower.next_read()
                kv_hi = self.matmul.right_upper.next_read()
            # Empty queries still prefetch the next generation, but submit
            # neither QK nor tail. A following nonempty query therefore
            # never relies on a skipped producer.
            if qk_query_id >= 0 and qk_is_first_block != 0:
                if qk_query_id + 1 < query_end:
                    self.matmul.load_q_wide(self._query_tile(query, qk_query_id + 1, head_offset), (qk_query_id + 1) % 2)

        # Stage 2: compute PV for the task registered two AIC ticks ago.
        if tick >= 2:
            compute_slot = (tick - 2) % depth
            compute_query_id = task_query_id[compute_slot]
            compute_valid_kv_count = task_valid_kv_count[compute_slot]
            compute_is_first_block = task_is_first_block[compute_slot]
            if compute_query_id >= 0:
                if compute_valid_kv_count > 0:
                    self._stage_pv(pv_lo, pv_hi, compute_valid_kv_count, compute_is_first_block)

        # Carry the QK handles one tick so PV reads the same published slot.
        pv_lo, pv_hi = next_lo, next_hi
```

易错点（★★★★★，盲测从未独立写对）：

1. QK 读取当前 KV 句柄，保留给下一拍的 PV，随后选择下一读槽。PV 不再推进读游标。
2. 有效 query 的 KV 为空时，仍为下一条 query 预取 Q。排空气泡单独写入 `EMPTY_QUERY_ID` 和零计数。
3. 每个字段用深度 4 的 `Array` 保存。写槽为 `tick % depth`，QK、PV 分别读取 1 拍和 2 拍前的槽。
4. `load_q_tail` 只在 `is_first_block` 且任务非空时发（每 query 一次）。
5. 只对实际传递的 KV 块推进数据环，生产端和消费端须一一配对。任务描述符环每拍推进，包含排空气泡。

## F3 AIV 主循环（★★★★★）

拼接点：主类 `_vector_program`。关键差异 vs AIC：延迟线深度 **+1**（5），gather 分两半夹住 softmax。

```python
@jit
def _vector_program(
    self,
    output: Tensor,
    query: Tensor,
    key: Tensor,
    indices: Tensor,
    query_rope: Tensor,
    key_rope: Tensor,
    sinks: Tensor,
    maxima: Tensor,
    sums: Tensor,
    workspace: Tensor,
    table: Tensor,
    cu_q: Tensor,
    cu_kv: Tensor,
    used_q: Tensor,
    used_kv: Tensor,
    scale: float,
):
    # Map this core to a query group and a head tile.
    core_group = self.block_idx // self.head_chunks
    head_offset = self.block_idx % self.head_chunks * TILE_M

    # Determine the query range assigned to this core.
    first_query = core_group * self.queries_per_group
    query_end = min(first_query + self.queries_per_group, self.total_queries)
    current_query = first_query
    query_count = query_end - first_query

    # Initialize sparse-block traversal and sequence-boundary state.
    sparse_idx = dtypes.int64(0)
    is_first_block = dtypes.int64(1)
    batch = dtypes.int64(0)
    sparse_end = dtypes.int64(0)
    is_query_active = dtypes.int64(0)

    # Keep each task descriptor until the last consumer has read it.
    depth = PIPELINE_STAGE_COUNT + 1
    task_query_id = Array(dtypes.int64, depth)
    task_valid_kv_count = Array(dtypes.int64, depth)
    task_is_first_block = Array(dtypes.int64, depth)
    task_is_last_block = Array(dtypes.int64, depth)
    task_is_query_active = Array(dtypes.int64, depth)
    # Each tick gathers a new KV tile while older tiles move through
    # the following stages. Keep the drain ticks for delayed consumers.
    max_gather_tasks = query_count * (
        (self.sparse_count + TILE_S2 - 1) // TILE_S2
    )
    # CrossCore KV handoff: each AIV pushes its 64-row half into one of the
    # two CrossCore L1 rings; the cube consumes each slot once per tile and
    # carries the same handles from QK to the following PV.
    kv_lo = self.matmul.right_lower.next_write()
    kv_hi = self.matmul.right_upper.next_write()
    for tick in range(max_gather_tasks + PIPELINE_DRAIN_TICKS + 1):
        gather_n = dtypes.int64(0)
        gather_query = current_query
        gather_idx = sparse_idx
        write_slot = tick % depth
        # Stage 0: gather a KV tile and register its task.
        if current_query < query_end:
            # A new Query needs its batch and valid sparse range.
            if is_first_block != 0:
                sparse_idx = 0
                is_query_active = 0
                sparse_end = 0
                (
                    batch,
                    unused_kv_length,
                    unused_kv_end,
                    planned_sparse_end,
                    is_query_active,
                ) = self._prepare_sparse_query(
                    query, key, table, cu_q, cu_kv,
                    used_q, used_kv, current_query,
                )
                sparse_end = self._find_valid_end(
                    indices, current_query, planned_sparse_end,
                )

            # Gather at most one TILE_S2-sized block.
            valid_kv_count = dtypes.int64(0)
            if sparse_idx < sparse_end:
                valid_kv_count = min(TILE_S2, sparse_end - sparse_idx)
                gather_n = valid_kv_count
                gather_query = current_query
                gather_idx = sparse_idx
                sparse_idx += valid_kv_count

            # The last block lets the gather stage move to the next Query.
            is_last_block = 1 if sparse_idx >= sparse_end else 0
            task_query_id[write_slot] = current_query
            task_valid_kv_count[write_slot] = valid_kv_count
            task_is_first_block[write_slot] = is_first_block
            task_is_last_block[write_slot] = is_last_block
            task_is_query_active[write_slot] = is_query_active
            is_first_block = 0
            if is_last_block != 0:
                current_query += 1
                is_first_block = 1
        else:
            # Fill unused ticks so older tasks can finish the pipeline.
            task_query_id[write_slot] = EMPTY_QUERY_ID
            task_valid_kv_count[write_slot] = 0
            task_is_first_block[write_slot] = 0
            task_is_last_block[write_slot] = 0
            task_is_query_active[write_slot] = 0

        # I(t) is independent of A(t-1). The latter reads a descriptor
        # whose VF producer was issued before the preceding tick's E.
        if gather_n > 0:
            self._gather_setup(tick % 2, gather_query, gather_idx, gather_n, indices)
        gather_n = dtypes.int64(0)
        if tick >= 1:
            gather_slot = (tick - 1) % depth
            gather_query_id = task_query_id[gather_slot]
            gather_valid_kv_count = task_valid_kv_count[gather_slot]
            if gather_query_id >= 0:
                gather_n = gather_valid_kv_count

        if gather_n > 0:
            self._gather_chunks(kv_lo, kv_hi, key.view(-1), 0, 2, (tick - 1) % 2, gather_n)

        # Consume the score for the task registered three ticks ago.
        if tick >= 3:
            compute_slot = (tick - 3) % depth
            compute_query_id = task_query_id[compute_slot]
            compute_valid_kv_count = task_valid_kv_count[compute_slot]
            compute_is_first_block = task_is_first_block[compute_slot]
            compute_is_query_active = task_is_query_active[compute_slot]
            if compute_query_id >= 0:
                state_slot = compute_query_id % SOFTMAX_STATE_SLOTS
                if compute_is_first_block != 0:
                    self._init_query_state(
                        sinks,
                        head_offset,
                        (
                            compute_valid_kv_count
                            if compute_is_query_active != 0
                            else -1
                        ),
                        state_slot,
                    )
                if compute_valid_kv_count > 0:
                    self._stage_softmax(
                        compute_is_first_block,
                        compute_valid_kv_count,
                        (tick - 3) % SOFTMAX_STATE_SLOTS,
                        state_slot,
                        scale,
                    )

        if gather_n > 0:
            self._gather_chunks(kv_lo, kv_hi, key.view(-1), 2, 4, (tick - 1) % 2, gather_n)
            kv_lo = self.matmul.right_lower.next_write()
            kv_hi = self.matmul.right_upper.next_write()

        # Stage 3: accumulate or finalize the tile gathered three ticks ago.
        if tick >= 4:
            output_slot = (tick - 4) % depth
            output_query_id = task_query_id[output_slot]
            output_valid_kv_count = task_valid_kv_count[output_slot]
            output_is_first_block = task_is_first_block[output_slot]
            output_is_last_block = task_is_last_block[output_slot]
            if output_query_id >= 0:
                self._stage_output(
                    output_is_first_block,
                    output_is_last_block,
                    output_valid_kv_count,
                    (tick - 4) % SOFTMAX_STATE_SLOTS,
                    output_query_id,
                    head_offset,
                    output,
                    maxima,
                    sums,
                )
```

易错点（★★★★★）：

1. **gather 分半夹 softmax**：`_gather_chunks(0,2)` 发出前半 DMA → softmax（吃满向量单元）→ `_gather_chunks(2,4)` 发后半 + `next_write()` 下一槽。前半/后半拆在哪决定 MTE2 能否与 VF 重叠——顺序错则 AIV 串行化。
2. 后半 gather 完成后用 `next_write()` 选择下一写槽。选槽与实际写入分开核对。
3. G、S、U 分别读取 1、3、4 拍前的描述符。AIV 数组深度为 5，避免本拍写入覆盖 U 尚未消费的槽。
4. idx 槽选择：`_gather_setup(tick % 2, ...)`（本 tick 装载）、`_gather_chunks(..., (tick - 1) % 2, ...)`（上一 tick 装载的槽）——错位一格就是读旧索引。
5. 排空：`+PIPELINE_DRAIN_TICKS + 1`（AIC 是 `+PIPELINE_DRAIN_TICKS`，AIV 多 1 拍）。
6. `_stage_softmax`/`_stage_output` 内部的 qk_ub.next_read()/pv_halves[i].next_read() 与 AIC 侧 next_write() 必须一一配对（同 tick 交接的锁相点，见流水篇 §2）。

## F9 gather/nd2nz 细节（★★★，"每 AIV 写自己半环"的可验证形态）

盲测第 4 轮 A 段实证：`subblock_idx==0 推 kv_lo 否则 kv_hi` 一句话在完整 kernel 上下文会被同步校验器拒绝（`cross-core access has no provable ownership boundary` / `cross-core empty handoff is not a completed local rendezvous`），但同样模式在孤立微核中通过。**可验证的合法结构 = 以下三点同时成立**：

1. `kv_lo/kv_hi` 由外层循环传入。在 `_gather_chunks` 恢复 L1 整帧的 NZ 布局，使 UB→L1 的 N1 步长可静态验证为 32 B 对齐。
2. 条件推入是**语句级 if/else**（`if self.subblock_idx == 0: ... else: ...`），不是 `with vf` 内的写、也不是两个句柄的 tensor_select；
3. 每次推入都是无条件完成的 mem_copy（16 行 chunk 粒度、tile_slice 定位），DMA 前置批与 VF/推入分两段循环。

完整骨架（与 F3 的调用点配合）：

```python
@jit
def _gather_chunks(self, kv_lo, kv_hi, key_flat, chunk_start, chunk_end, desc_slot, tile_rows):
    """Constexpr gather of chunk range [chunk_start, chunk_end) of this
    AIV's complete 64-row half. Splitting the range lets the caller fire
    the front half, run softmax, then fire the back half so the gather
    MTE2 loads overlap the vector-heavy softmax."""
    chunks = (TILE_S2 // AIV_COUNT) // GATHER_CHUNK_ROWS
    pairs = GATHER_CHUNK_ROWS // SPARSE_INDEX_PAIR_SIZE
    local_rows = min(TILE_S2 // AIV_COUNT, max(0,
        tile_rows - self.subblock_idx * (TILE_S2 // AIV_COUNT)))
    for chunk in range_constexpr(chunk_start, chunk_end):
        stage = self.stage0[chunk % 2]
        if local_rows >= (chunk + 1) * GATHER_CHUNK_ROWS:
            self._gather_chunk_rows(stage, key_flat, desc_slot, chunk, local_rows, True)
        else:
            with vf(mode="simd"):
                mask = rr.create_mask(elem_bits=16)
                zero = rr.vdups(0.0, self.dtype_16, mask=mask)
                for elem in range(GATHER_CHUNK_ROWS * DIM_NOPE // 128):
                    rr.vstore(stage, elem * 128, zero, mask)
            self._gather_chunk_rows(stage, key_flat, desc_slot, chunk, local_rows, False)
    # Restore static NZ pitches on the two loop-carried L1 handles.
    logical = make_layout((TILE_S2 // 2, DIM_NOPE))
    physical = _nz_layout(TILE_S2 // 2, DIM_NOPE)
    kv_lo = from_tensor(kv_lo, layout=logical, physical_layout=physical)
    kv_hi = from_tensor(kv_hi, layout=logical, physical_layout=physical)
    # Both 16-row DMA batches are in flight before VECTOR consumes either.
    for chunk in range_constexpr(chunk_start, chunk_end):
        ready = self.stage0[chunk % 2]
        nz_slot = self.nz_staging[chunk % 2]
        self._nd2nz_chunk(ready, nz_slot)
        if self.subblock_idx == 0:
            mem_copy(tile_slice(kv_lo, (GATHER_CHUNK_ROWS, DIM_NOPE), (chunk, 0)),
                     nz_slot)
        else:
            mem_copy(tile_slice(kv_hi, (GATHER_CHUNK_ROWS, DIM_NOPE), (chunk, 0)),
                     nz_slot)
```

- 尾行：`local_rows` 不足一个 chunk 时先 vstore 清零整 chunk 再 gather 有效行（`full=False` 路径）。
- `_nd2nz_chunk(ready, nz)`：行循环内按 256 列两 bank 交织（`fb` 与 `fb+128` 两次 vload → 两次 `vstore_strided`），`nz_m = (row // m0) * s_m1 + (row % m0) * s_m0`。
- 两 AIV 各写半环：subblock 0 写 lower 环、subblock 1 写 upper 环，互不重叠——这是"每 AIV 单写点"的所有权边界。

## 拼接顺序与门禁

```
F1 声明 → 冒烟（应与 baseline 数值同路径，仅声明变化）
F6 交接 → F4 QK → 逐位 + Task Duration
F5 PV → 逐位（重点盯"行0对/其余偏"静默误译）→ F7 O 原地 → 逐位
F2/F3 主循环替换 → 逐位 + Task Duration
F9 按 baseline 差异最小改
```

每步 `accuracy.py` 必须逐位 True；性能只认 `profile.sh` 的 Task Duration。历史阶梯数值与前置条件见惯用法 §8。

## 替换到同类算子：片段怎么用

1. **先试整类投放**（[积木模块](index.md)），只有当目标算子与 SFA 差异集中在局部（如 softmax 变体、gather 粒度）时才退回片段级拼装——片段拼装的集成面远大于整类（三轮盲测结论）。
2. 按 F1→F6→F4→F5→F7→F2/F3 顺序拼接；每拼一段跑一次逐位门禁 + Task Duration，不连续拼多段。
3. 替换后易错点随形状变化：NZ offset 换算、延迟拍数、槽位算术都要按[容量方程](../optimize/3-capacity-equations.md)的新解重算，逐字复制代码而不改数是常见翻车原因。
