# 用已有 Profiling 确认请求执行路径

适用于已有的 `trace_view.json` 或 `kernel_details.csv`。需要重新采集时，使用 [`pytorch-profiling-collection`](../../../profiling/pytorch-profiling-collection/SKILL.md) 在可控环境采集目标请求。优先让采集覆盖目标 worker、目标阶段和一条最小请求。

## 判读步骤

1. **锁定请求窗口。** 从请求日志或 Profiling 中的请求／阶段标记确定 worker、rank、Prefill 或 Decode 和起止范围。有多条请求重叠时，优先用同一条 trace 中的 host 到 device 关联，或在隔离环境复现单请求。日志与 trace 使用不同时钟时，先用共同的事件对齐，避免直接比较两者的时间值。
2. **列出分支标志。** 结合本次框架版本的源码、运行时日志或一组已确认走目标路径的对照，写下目标和普通分支各自独有的算子或连续调用。别名以当前构建为准，共用的 attention 算子名本身只能定位到共同入口。
3. **读取窗口内的设备记录。** 在 `trace_view.json` 里查看该 worker 对应的设备 stream 和先后关系。用 `kernel_details.csv` 时，从该 worker 对应的导出读取 `Name`（若有）、`Type`、`Stream ID`、`Start Time(us)`，以请求时间窗筛选；导出未含请求或 rank 标签时，保留采集目录或时间标记的来源。记录辨识到的算子、时间和证据位置。时间有重叠时，不能仅凭不同 stream 上的先后顺序推导依赖。
4. **按证据下结论。** 命中本请求内的分支特有设备事件，可判断该路径实际执行；配置开启、公共算子或找不到目标 kernel，只能作为线索。两类标志都出现且归属不清时，先补关联或隔离复现。若调用栈确认已进入目标算子，随后在二进制匹配时失败，报告「目标调用已进入，设备执行未证实」，并按首错检查调用签名与算子包。

输出时引用 `rank/worker + 请求阶段 + 时间窗 + 算子或首错`，再给出实际路径与最有价值的一项补证。

## 快速复现

以下是 **合成的** `kernel_details.csv` 切片。采集说明已确认全部行来自同一个 Prefill worker、rank 0，请求窗口在同一 trace 时钟下为 `[1000, 1200)` μs。示例中 `TargetMetadata`、`TargetAttention` 是目标路径标志，`FallbackAttention` 是普通路径标志。

```csv
Type,Stream ID,Start Time(us),Duration(us)
TargetMetadata,7,980,4
TargetAttention,7,990,5
FallbackAttention,7,1010,5
```

按 `Start Time(us)` 筛选，落在当前请求窗口内的分支标志只有 `FallbackAttention`（stream 7，1010 μs），所以这条请求走了普通路径。980 和 990 μs 的两个事件早于请求窗口，不能作为这条请求执行目标路径的证据。若该窗口的归属还未确认，先补 host 到 device 关联或单请求采集。
