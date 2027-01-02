# 多卡 InstrTimeline 采集与复核

## 采集前

1. 在目标机确认实际工具、设备和算子支持上板 `InstrTimeline`。按 [msOpProf 用户指南](https://github.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_user_guide.md) 使用 `-g` 保留 PC 和源码信息。对实际加载的同一编译产物做 native 对照，保留设备镜像和摘要。仅在复用的适配包缺少指令采集支持时更新适配脚本。
2. 复用[接入协议](adapter.md)。按实际采样核型配置 samples、roles 和必需的 pipes，例如 `["MTE1","CUBE"]`。不设置 biu_channels 或 marker_pairs。筛选参数使用竖线分隔的 cube、fixp、vector、mte1、mte2、mte3 子集，例如 `--instr-timeline-pipe 'mte1|cube'`。省略筛选时由工具决定采样范围。
3. 分开运行 PipeTimeline 和 InstrTimeline，使用不同输出目录。不能把跨采集的事件拼成同轮指令序列。若只要指令，直接运行 InstrTimeline。禁止自动回退到 PipeTimeline 或仿真 TimelineDetail。

## 验收

逐 Rank 核对目标、输入、精度和设备映射。适配模式还需核对同步顺序。以下文件与字段要求适用于仓内脚本。每卡要求非空原始分块、visualize_data.bin 和 trace.json。完整采集还要求 pc_start_addr.txt。对每个正时长 X 事件检查指令名和 args.pc_addr，PC 不能低于本卡镜像基址。核数、轨道、必需流水及筛选条件须匹配。单卡缺失证据即整轮失败。

在 index.json 的 ranks 数组中按 rank 和 device 查找 trace 路径。instructions 给出 pc_base、unique_pcs、by_instruction、by_track 和 with_source（带源码信息的事件数）。逐条查看 trace 中的 pid、tid、name、ts、dur、args.pc_addr 及可选的 args.code。需要反汇编时仅使用本次、本卡的镜像和基址，先验证相对偏移。没有源码信息时不推断源码位置。

按上述工具指南，每条流水最多支持 1024 个 PC，SIMT VF、SIMD VF 内部指令无法展示。采样结果不代表完整动态指令流。未对 InstrTimeline 原始分块做 PipeTimeline 专用的 BIU 解码，raw_checked 为 false。计时可信度仍为 unverified。禁止跨卡直接相减时间戳或根据指令跨度计算收益。

## 失败处理

遇到回放序列变化、设备不支持、丢数、缺 PC 或缺轨道，检查 failure.json、capture.json、console.log 与逐卡 dump。适配探针使用已登记的回放与恢复序列，实际指令采集若不匹配应停止并记录差异，不可跳过屏障或降低验收标准。

建议 worker 把输入摘要和输出摘要分别写入 checks，并在 stable_fields 中声明，例如 `input_sha`、`output_sha`。先保存原生和采集报告再退出。两份报告齐全且身份一致时，审计会列出发生变化的字段。若仅输出变化，保留失败样本，按同一输入、同一设备镜像对照首次指令插桩执行、后续普通回放和最终返回值。禁止用普通回放结果替换插桩输出。

### MegaMoE 八卡精度异常

**已知案例。** Ascend 950DT、CANN 9.3.0 上，ASC 版 MegaMoE 的无 Profiler 对照通过。采集 InstrTimeline 时，8 个 Rank 都生成了 trace，只有 Rank 0 的首个 token 出现差异，4096 个 BF16 元素中有 3942 个变化。输入、专家计数和算子镜像一致。首次插桩执行已出现错误，后续普通回放输出正确，最终返回值仍有差异。

反汇编显示，`bisheng-tune` 生成的 DFX 插桩在保存寄存器时覆盖了向量核稍后还要读取的栈槽。插桩随后恢复了寄存器，却没有恢复栈槽的原值。针对该镜像，在隔离工具链中消除冲突后，保留诊断和去掉诊断重编的两轮八卡对照均通过。标准适配包不含此实验改动。

#### 如何判断是否为同类问题

1. **确认差异可复现。** 对照 `native` 与 `precision` 下的逐 Rank 报告，核对设备映射、实际加载镜像、输入摘要、路由计数和输出摘要。按 Rank、token 和元素定位首个差异，保留原始输出。若无 Profiler 运行本身不稳定，先排查用例与通信。
2. **确定首次出错阶段。** 在可独立观测各阶段的诊断环境中，等设备同步完成后分别比对首次插桩、普通回放和最终返回值。若仅恢复后异常，先检查恢复范围、缓冲区复用和跨流同步。只有最终输出时，报告已确认的差异和缺失的阶段证据，不能仅凭 Rank 编号或错误码归因。
3. **当差异从插桩开始且怀疑栈覆盖时，核对栈槽的使用时间。** 保存本轮工具版本、插桩参数、原始与插桩后的设备镜像及 PC 映射。对照同一核函数的反汇编，跟踪栈指针变化，换算实际读写地址与宽度。检查原程序写入后、下一次读取前，插桩是否覆盖了仍有效的数据。仅看到相同偏移不足以证明冲突。

#### 修复与复验

确认冲突后，将最小复现、逐阶段差异和相关指令片段交给插桩工具维护者。修复目标是让临时存储与原程序仍在使用的数据互不重叠，并遵守目标架构的调用约定。根据实际栈帧和工具版本选择方案，不套用其他镜像的固定偏移，不修改系统安装或绕过摘要检查。

在隔离环境保留未修复基线，固定算子产物、输入、设备映射和采集范围，只改变待验证的工具链因素。独立重编并复测，逐 Rank 检查精度、回放顺序、目标轨道及有效 PC，核实 PC 与对应镜像的映射。分别报告通过项和剩余缺口。精度恢复不能证明没有丢数，也不能解释其他用例的设备超时。

## 已验证范围

CANN 9.3.0 登记版本，x86_64、Ascend 950PR、单机 device 模式。UBMem AllGather 每 Rank 9 个 float，单 AIV。四卡未指定筛选时，每卡均有 MTE2 和 MTE3 事件，四个 Rank 共采到 110 条带 PC 和源码的事件。三卡指定 `--instr-timeline-pipe mte2` 时，每卡仅采到 12 条 MTE2 事件，均有 PC 和源码。两轮每卡通过原生与采集精度对照、提交放行和回放恢复顺序核验。此记录仅为采集验收，不能作为性能基线。
