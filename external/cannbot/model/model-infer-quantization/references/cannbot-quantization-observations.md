# CANNBot 量化历史实测记录

保留自 cannbot-skills 提交 `5963b147b4ac4154a04809a4c6d8bd2add57dd34` 中 `quantization-fusion-and-benefit.md` 的 LongCat-Flash-Lite 记录。此处保存既有数据供条件相近时追溯，本次同步未重跑 NPU 实验；原文未附原始日志的结论不能据此当作当前环境已复现结果。

通用判断规则与当前框架接入方式见 [量化收益判断](quantization-fusion-and-benefit.md) 和 [量化契约](quantization-contract.md)。历史估值、显存量级和归因不作为默认参数或新模型收益承诺。

## LongCat-Flash-Lite 性能记录

原记录环境为 A3，除标注 eager 的一行外使用 ge_graph。Δ < 0 表示耗时下降，Δ > 0 表示耗时上升；保留原始工况记法。

| 配置 | T_FFN/T_decode 估值 | 预测 Δ | 实测 Δ |
| --- | --- | --- | --- |
| EP=8 b=2 1K | ~30% | -12% | -10.8% |
| EP=8 b=8 4K/1K | ~38% | -15% | -13.3% |
| EP=16 b=2 1K | ~30% + dispatch 减半 | -15% | -13.6% |
| eager + EP=8 b=2 1K | ~30% 但 host overhead 大 | +20% | **+23%（反向）** |

表中 T_FFN 占比及预测为当时估值。执行模式下收益方向不同不足以单独证明 host 开销是根因；复用时需固定负载、并行配置与其他优化条件，再检查 kernel、通信和 host 数据。

## LongCat-Flash-Lite 显存分账记录

下表保留原记录的量级与解释；其中 buffer 大小、通信载荷和临时分配都依赖具体实现，应在当前配置下重新核对。

| 栏 | 量化作用 | 典型量级（LongCat-Flash-Lite EP=8） |
| --- | --- | --- |
| 模型权重 | **覆盖 `targets` 内的层** -> bit_ratio 减少；scale 元数据增加 | BF16 19.74 / W8A8 14.34 GiB（**-27%**） |
| KV cache | 不量化时为 0；C8 KV 时减半 | b=8 4K/1K 约 10 GiB（W8A8 deploy 不动） |
| Activation / Hidden states | 常驻 hidden states 仍为 BF16；量化点临时转 int8 是否形成独立分配及其峰值，需按具体实现实测 | 约 5 GiB；临时峰值以实测为准 |
| MoE / GMM 中间 buffer | int8 GEMM 输出 int32 -> dequant 后 BF16；**尺寸由 token 数决定，量化不影响** | b=8 4K/1K 单次约 9 GiB（GMM workspace） |
| 通信预分配 | 不变 | HCCL 约 3-5 GiB |

LongCat-Flash-Lite W8A8 deploy 实测对账：

- coverage（量化覆盖率）约 80%（dense MLP + MoE expert，剩余约 20% 是 MLA + embed + lm_head + ngram 全 BF16）
- bit_ratio = 0.5（int8 / bf16）
- scale 元数据约 0.7-1 GiB（per-channel weight_scale + per-expert smooth_scale）
- 量化后体积 `W_quant ≈ 19.74 × (0.8 × 0.5 + 0.2 × 1.0) + 0.8 = 12.6 GiB`，对应节省 `Δ_weight ≈ 12.6 - 19.74 = -7.1 GiB`
- 实测 14.34 GiB 比理论 `W_quant` 多 1.7 GiB（MLA prolog 的 NZ 权重副本 + allocator 对齐）；实测净省约 -5.4 GiB（19.74 -> 14.34，即 -27%），与理论方向一致、量级略小

上述 NZ 副本和 allocator 的解释为原记录归因，本次未独立验证。权重节省不能代替峰值显存对照；遇到 OOM 时分别核对 KV cache、常驻激活、动态量化临时占用、GMM workspace、通信缓冲以及 prefill chunk 配置。
