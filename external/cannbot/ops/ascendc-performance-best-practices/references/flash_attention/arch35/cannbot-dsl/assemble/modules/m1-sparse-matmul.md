> FA 族 CANNBot-DSL 第 4 层「积木模块」的 SFA 实例，按类边界拆分为独立文件以便逐模块复用；定位与使用规则见 [组装层索引](../index.md)。

# 积木模块 M1：MM 积木——Cube 类 _SparseMatmul（源 L607-756）

> **为什么**：Cube 指令链必须改"真实依赖"——unit_flag/mmad 方向、D 向 64 分块、L0 四槽贴顶；纯改循环/编号（step7）实测无收益。L0B 双半装配依赖 [惯用法](../glue-idioms.md) §1 的显式 NZ 物理布局，否则拆块拷贝布局被编译器改写（数值错）。
```python
class _SparseMatmul:
    """Cube matmul stages and their L1/L0 buffers."""

    def __init__(self, group_size: int, dtype_16, has_rope: bool):
        self.group_size = group_size
        self.has_rope = has_rope

        # Two 64-row KV rings, each depth 3. Vector writes a future tile
        # while Cube reads the current one. Cube consumes each slot once,
        # then carries the same handle from QK to the following PV.
        self.right_lower = RingBuffer(MemLoc.L1, dtype_16, make_layout((TILE_S2 // 2, DIM_NOPE)),
                                   depth=PIPELINE_SLOT_COUNT)
        self.right_upper = RingBuffer(MemLoc.L1, dtype_16, make_layout((TILE_S2 // 2, DIM_NOPE)),
                                   depth=PIPELINE_SLOT_COUNT)
        self.k_rope_l1 = None
        if has_rope:
            self.k_rope_l1 = RingBuffer(
                MemLoc.L1, dtype_16, make_layout((TILE_S2, DIM_ROPE)),
                depth=1,
            ).next_write()
        self.q_lower = [Buffer(MemLoc.L1, dtype_16, make_layout((group_size // 2, width)),
                               data_format="nz") for width in (384, 384, 128)]
        self.q_upper = [Buffer(MemLoc.L1, dtype_16, make_layout((group_size // 2, width)),
                               data_format="nz") for width in (384, 384, 128)]
        self.q_rope_l1 = None
        if has_rope:
            self.q_rope_l1 = RingBuffer(
                MemLoc.L1, dtype_16, make_layout((group_size, DIM_ROPE)),
                depth=1,
            ).next_write()

        # Four operand slots; independent QK and per-feature PV accumulators.
        self.l0a = RingBuffer(
            MemLoc.L0A, dtype_16, make_layout((TILE_M, TILE_S2)), depth=4,
            data_format="nz", physical_layout=_nz_layout(TILE_M, TILE_S2),
        )
        self.l0b = RingBuffer(
            MemLoc.L0B, dtype_16, make_layout((TILE_S2, MM_FEATURE_CHUNK)), depth=4,
            data_format="nz", physical_layout=_nz_layout(TILE_S2, MM_FEATURE_CHUNK),
        )
        self.qk_l0c = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((TILE_M, TILE_S2)), depth=1
        )
        self.pv_l0c = [Buffer(MemLoc.L0C, dtypes.float32, make_layout((TILE_M, MM_FEATURE_CHUNK)))
                       for _ in range(DIM_NOPE // MM_FEATURE_CHUNK)]

    @jit
    def load_q_wide(self, query_token, slot):
        mem_copy(self.q_lower[:2][slot], query_token[0:self.group_size // 2, 0:384])
        mem_copy(self.q_upper[:2][slot], query_token[self.group_size // 2:self.group_size, 0:384])

    def load_q_tail(self, query_token):
        mem_copy(self.q_lower[2], query_token[0:self.group_size // 2, 384:512])
        mem_copy(self.q_upper[2], query_token[self.group_size // 2:self.group_size, 384:512])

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

    def store_score(self, qk_ub, valid_n):
        """Split L0C score rows across AIVs while preserving TILE_S2 pitch."""
        score = _bounded_local(
            self.qk_l0c.next_read(), (self.group_size, TILE_S2), (self.group_size, TILE_S2),
        )
        mem_copy(qk_ub.next_write(), score.partition(dim=0), options=copy_options(unit_flag=3))



```

