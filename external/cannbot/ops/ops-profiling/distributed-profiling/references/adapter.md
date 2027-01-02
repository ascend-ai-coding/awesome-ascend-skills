# 算子接入与参考脚本协议

选定一个用例时冻结输入、设备映射、程序摘要和目标符号。精度标准由算子定义，配置只声明必须满足的条件。已有入口能隔离目标、保留逐卡输出和核验精度时可直接复用。对多次调用按输入标识、目标符号和调用序号区分。保留实际执行模式，不要把图执行或多次调用改写成一次 eager 报告。

## 使用仓内 Python worker 时

下面的约定只适用于 `capture.py` 和 `audit.py`。下例是双卡向量算子的示意配置，符号及布局要从实际运行确认。

```json
{
  "case": "vector-short",
  "cards": 2,
  "kernel_filter": "reduce*",
  "op_name": "reduce",
  "block_dim": 1,
  "is_mc2": 0,
  "samples": 1,
  "roles": ["veccore0"],
  "pipes": ["VECTOR"],
  "report_fields": {},
  "check_fields": {"verified": true},
  "stable_fields": ["input_id"]
}
```

- kernel_filter 原样交给工具，op_name 与逐卡 op_basic_info.txt 精确匹配。每卡仅接受一个目标调用。roles 对应 core0 到 core(samples−1) 每组的实际角色，pipes 是每卡必须出现的轨道。samples 与 block_dim 分别表示采样组数和实际启动规模。
- worker 由 Python 解释执行。入口使用脚本绝对路径或 `-m 包名.模块名`。启动器仅接受这两种形式，解释器选项和内联代码不能用作入口。程序必须能在切换工作目录后导入，输入文件、缓存和产物使用绝对路径。-- 后参数按原顺序传递，两个独立参数 {binary} 和 {output} 会分别替换为期望 SHA-256 和该次输出目录。入口须验证实际加载产物，不能把传入摘要直接作为实测摘要。
- 所有模式先运行无 Profiler 对照。对照和 original 采集均清除探针变量。使用 torchrun 时从 WORLD_SIZE 和 LOCAL_RANK 获取进程数和本地序号。自行拉起进程时可通过 worker 参数显式传入 profile.cards，按 ASCEND_RT_VISIBLE_DEVICES 的顺序核对映射。
- aligned 和 device 的启动器直接使用经校验的 `python3` 绝对路径。确保运行采集脚本的解释器目录中有指向同一解释器的 `python3`。若出现 `unexpected Python interpreter`，检查虚拟环境和启动器对 PATH 的调整，避免对照与采集加载不同环境。仅向启动器发送 TERM、INT 或 HUP 时，它会请求直接子进程终止并等待其退出。若 worker 另起进程，仍应检查整组进程是否退出。
- 仅在 aligned 或 device 的插桩采集阶段，v3 启动器按 profile.cards 设置 PIPE_CAPTURE_CARDS，并设置 PIPE_CAPTURE_PROGRESS，指向该轮共享的 host.progress 绝对路径。worker 可切换目录，启动子进程时须继承这两个变量。所有 Rank 须访问同一个 256 × cards 字节的普通文件，不得使用符号链接。
- 原生与采集使用相同输入、相同精度参考。完成准备和同步后，仅在 aligned 或 device 模式且 PIPE_CAPTURE_ARM=1 时按[调用边界](rebuild.md)用 p12_arm 和 p12_disarm 包住一次 eager 调用。无 Profiler 对照和 original 分支均不调用探针。每卡设备同步后写一份 rankN.json。下面的摘要仅为占位示意。

```json
{
  "rank": 0, "devices": "5,2", "case": "vector-short",
  "passed": true, "program_artifact": {"sha256": "<actual sha256>"},
  "checks": [{"execution": "eager", "repeat": 0, "verified": true, "input_id": "frozen-0"}]
}
```

report_fields 校验顶层字段，check_fields 校验唯一一次 checks 记录的输出判据。stable_fields 指定 checks 中必须在同一 Rank 的两次运行间相等的字段。推荐使用真实输入摘要。仅有计数一致不能证明内容相同。程序未通过精度检查必须写入失败或返回非零。可以重复给 --record 附带源码版本和编译清单。

设备号按 ASCEND_RT_VISIBLE_DEVICES 的顺序映射，不要求连续。--native-timeout 默认 100 秒。必须显式给出 --profile-timeout，并确保外部任务限时还覆盖构建、原生对照和产物写回。

## 声明发射与执行双轨标记

对于确定每次都有 SCALAR 发射记录和对应执行轨记录的探针，在 profile 顶层增加可选字段。示例中每个编号应在该用例每卡至少出现一次。

```json
{"marker_pairs": {"MarkStamp7": "VECTOR", "MarkStamp10": "CUBE"}}
```

按采样核、标记编号逐项比较两条轨道的数量。不要声明仅有 SCALAR 的计数器、可不执行的分支或不同轨道复用的编号。该检查不能发现两侧同时丢失同一分块的情况，仍须按布局复核预期次数和先后顺序。未插桩算子省略该字段。

## 可选的 BIU 通道选择

只用于已登记的 aarch64 device 模式。优先复用匹配的适配包，缺少通道选择功能时再评估构建，保留 channels.so 和 build.json。省略 biu_channels 时沿用工具默认的全部通道，修改 samples 或 roles 只会改变审计期望。要真正减少通道，在原 profile 中合并以下字段。每卡使用同一选择。

```json
{
  "biu_channels": [11, 12, 13],
  "samples": 1,
  "roles": ["cubecore", "veccore0", "veccore1"]
}
```

采样组 g 取 0 至 5。通道 11+3g 对应 cubecore，12+3g 和 13+3g 分别对应 veccore0、veccore1。例如选第 5 组使用 [26, 27, 28]。编号表示工具采样组，不能据此指定逻辑 block 或物理核。单组实验优先选完整三通道。任意子集的设备支持情况需单独验证。

- biu_channels 必须是 11 到 28 之间的非空、不重复整数列表。samples 是选中组数，roles 是选中角色的并集。轨道按实际编号精确匹配，不将非零组重编号。pipes 和 marker_pairs 只声明所选通道确实应出现的活动。
- 检查 console.log 的 PIPE_BIU start 和 stop。驱动实际启停集合、每卡原始有效区和导出轨道均需符合声明。缺失、额外通道、非零返回或数据丢失告警均拒绝。需要原始文件，不能用 --portable 验收裁剪结果。
- 2326 表示驱动报告通道丢数。保存异常证据，不以标记配对成功或少开通道推定数据完整。即便单组采集仍可能丢数。跨轮采样不能拼成同一次执行的时序。
