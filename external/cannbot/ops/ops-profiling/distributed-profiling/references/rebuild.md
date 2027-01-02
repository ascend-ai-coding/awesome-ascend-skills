# 按能力缺口选择适配方案

## 先判断是否需要构建

原生采集满足目标时直接交付。工具缺失先恢复运行环境，精度异常先核对输入与插桩输出，驱动未上报丢数先核对环境。同步探针不能修复这些问题。

1. 从原生日志确认在哪一阶段需要观测或协调，区分插桩启动、实际回放和恢复。若证据不足，先记录顺序和返回码，避免直接加屏障。
2. 对照当前工具的接口、运行时语义和回放顺序选择方案。仅需 Host 观测和回放对齐时可评估 `aligned`。确需所有设备提交后统一放行，或需要已支持的 BIU 通道选择时，再评估 `device`。若接口不同，按文末的升级流程独立验证。
3. 保留原始工具，使用独立目录。验证失败时停止并保留日志。构建成功只代表生成了启动器，还需按同一用例验证实际效果。

## 如何为目标版本设计适配

先按 Rank 记录单调时间戳和返回码，区分回放进入、实际下发、空回放、同步以及最终恢复。用独立的正常样本确认哪些回调具有跨 Rank 对应关系，识别哪些操作必须在一次回放内部完成，哪些发生在回放返回之后。不要从待验日志自身推断期望次数，否则截断的日志也可能通过。

- 只缺下发时间时，优先评估已有时间戳或只读观测。确认有跨 Rank 等待需求后，才在各方均可达的位置设计同步。根据正常运行耗时、调度抖动和外层任务预算设置超时，保留失败退出路径。
- 编译器、工具接口或设备变化时，先确定变化范围。用独立目录记录来源、工具链与产物摘要，验证原生对照、逐卡精度、顺序及异常退出。按[新版本验证流程](recovery.md)登记通过验证的组合。已有探针与新接口不匹配时，保留原始证据，停止加载。
- 下面的次数、屏障与超时均属于 v3 参考实现。新版本可使用其他生命周期和同步机制。工具已有等效能力时直接复用。

## 已登记版本的可选实现

以下为仓内 v3 适配器示例，沿用主入口第 2 步的变量。原生路径不调用探针。适配路径需按下文的调用边界接入 worker。已有匹配的完整构建目录时跳过编译，使用当前脚本复用其中的二进制。卡数取自 profile。

```bash
# 按上面的判断设置 mode，构建时使用全新目录
case "$mode" in
    aligned) flags=() ;;
    device) flags=(--device-gate) ;;
    *) exit 2 ;;
esac
python3 "$skill/scripts/build.py" "${source_args[@]}" "${flags[@]}" --out "$build"
```

确认 `build.json` 的 `matches_reference` 为真，并保留完整构建目录。摘要不符时先检查工具链与依赖，不手改清单。独立启动器内置构建时的脚本。若旧包的探针源码或 worker.sh 与当前版本不一致（包括文件头和排版变更），请在新目录重新构建。复用校验通过的包时用下例加载当前审计逻辑，显式传入匹配的 mode 和工具来源。使用提取包时在 source_args 中指定实际路径。

```bash
python3 "$skill/scripts/capture.py" --mode "$mode" --reuse-build "$build" \
    "${source_args[@]}" --out "$adapted_out" "${common[@]}" -- "${worker[@]}"
```

## 固定版本的实现依据

样本使用 msopprof 27.0.0.dev202612022300，提交 7c46a1ddd8c4f1bb4e5bfcdebed4315a60d26160。保留原工具及其私有库。版本清单分别固定 AArch64 950DT、x86_64 950PR 的工具、注入库、探针源码和参考构建摘要。两个主机的二进制不可混用。

build.py 优先使用显式指定的 --extracted 目录，未指定时解析 PATH 中的 msopprof，检查版本、文件摘要和四个导出符号，生成 probe.so、worker.sh 与 build.json。对照 matches_reference。参考编译器为 ARM GCC 12.3.1（openEuler 12.3.1-62）和 x86 GCC 13.3.0（Ubuntu 13.3.0-6ubuntu2~24.04.2）。同版本号的不同发行版构建可能生成不同摘要。编译器变化导致摘要变化时保留新证据并重新验证，不能将新构建标为原始二进制。每次采集新建目录并确认进度文件全零。

## v3 的机制与时序

普通 DSL 样本的 op_basic_info.txt 显示 Is MC2=0。工具的 MC2 路径涉及 AICPU 上下文、通信域和跨流事件。不要伪造名称、强制改标志或把普通 HCCL 屏障等同于该路径。应用只调用一次时，工具内部还有多次执行。对固定版本和本次参数观察到下列顺序。

1. KernelLaunchForInstrProf 的实际启动回调执行一次，生成 Pipe 插桩数据。各卡在回调内第一个屏障对齐。此时普通 Replay 尚未开始，已能看到 timeline.bin。不要把流水解释为第六次 Replay 或应用预热。
2. ReplayOnce 共进入 12 次。仅前 6 次实际调用 launch。第二个屏障在每次实际启动前对齐，等待该轮所有 Rank 完成准备。没有实际启动的分支不能等待其他卡调用 launch。
3. 最后一次 MemoryContext::Restore 完成后再对齐，防止先返回的 Rank 进入后续执行时其他 Rank 尚未完成恢复。此风险得到对照支持，仍需同机消融才能证明因果。
4. 仅观测 aclrtSynchronizeStreamWithTimeoutImplOrigin 的参数和结果。预期每卡插桩一次、Replay 六次，各 10000 ms，均返回 0。工具内流同步通过后仍需应用侧设备同步、算子输出与输入一致性核验。

探针按 Rank 使用共享进度文件，分为插桩、回放、恢复、设备放行四段，每段每 Rank 独占 64 字节。每个 Host 屏障最多等待 30 秒。最后一次恢复的识别依赖 count==12。仅限单机、一个 worker 一个 Rank、一个目标调用、同一系统单调时钟和共同工作目录。不得把探针加入系统加载配置或普通性能测量。

## 设备侧等待实验

已登记的 x86_64 和 AArch64 构建可加 --device-gate。需要激活匹配的 ASCEND_HOME_PATH 与 libascendcl。device 沿用同一个目标算子二进制，额外的等待放在插桩调用的目标流上。普通 Replay 和恢复路径沿用 Host 屏障。不得将该机制用于正常 Benchmark。

1. 每个进程在 p12_arm 中创建独立控制流与本设备 Notify。仅处理一次插桩启动回调。各卡先通过 Host 屏障，再在目标流排入 aclrtWaitAndResetNotify，等待上限 5000 ms。
2. 在等待之后排入目标 Kernel。launch 返回后记录 instr_submitted。此时 Host 已返回，设备仍可能阻塞。每个 Rank 在共享文件的第四段发布状态，最多自旋两秒等齐其他提交。每个 Rank 需要可调度的 CPU 时间。
3. 所有提交到齐后，各自在控制流调用 aclrtRecordNotify。gate_release 和 gate_signal 分别记录这次调用的前后时刻。为避免日志影响放行，两条日志可能逆序输出，按单调时间戳审计。任意 Rank 提前放行、标记缺失、调用失败均不发布有效索引。
4. 等待目标设备同步完成后才释放 Notify 和控制流。此机制依赖异步提交、准确的目标流与可并发的控制流。如果 launch 同步等待执行完成、运行时缓冲未提交或发生超时，保留现场并停止。不得通过扩大超时认定成功。

复用入口会逐次核对工具、库、构建记录、探针和 worker。使用脚本调试时，等价入口为 python3 "$skill/scripts/capture.py" --mode device --reuse-build "$build" --extracted "$extracted" 加采集参数。独立验证未登记的编译器产物时，先复核源码、版本和编译环境。构建摘要不符时，直接采集和独立构建都会失败。可在匹配的工具链上构建后将完整目录复制到同架构、同版 CANN 的执行机。

## 适配双卡或其他算子

先在没有探针的相同输入和编译产物上验证精度。用普通工具日志确认被过滤的真实设备符号。按实际名称填写过滤器，避免把初始化、清零、屏障或其他内核采进来。正则字符集不受支持。双卡示例用 `_Z62kernel_allgather_kernel*`，单 AIV UBMem AllGather，每 Rank 9 个元素，一轮，提前初始化通信域和工作区。保留输出、保护区、工作区错误码检查及资源释放。其他实现使用真实 Rank 和自身精度参考。

在目标 worker 已准备完输入、完成设备同步和跨卡对齐后，仅在环境变量 PIPE_CAPTURE_ARM=1 时按下例包住唯一的目标调用。原生对照直接调用一次，两个路径都应完成同步和精度检查。

```python
import ctypes
bridge = ctypes.CDLL(None)
bridge.p12_arm.argtypes = [ctypes.c_void_p, ctypes.c_int]
bridge.p12_arm.restype = None
bridge.p12_disarm.restype = ctypes.c_uint
bridge.p12_arm(ctypes.c_void_p(1), rank)  # 非空启用标记，探针不解引用
try:
    run_target_once()
    torch.npu.synchronize()
finally:
    entries = bridge.p12_disarm()
check_output()
```

单 Rank 入口使用上文的采集命令，将主入口示例中的 --launcher python 改为 --launcher torchrun。由采集脚本按 profile.cards 启动进程并管理进度文件。确认各卡同组且映射正确。

双卡按实际单 AIV 核验两份精度、两份非空 trace 和两份目标信息。可导入 audit.stages(log, cards=2) 核对标记，若使用标准 Rank 报告可通过配置调用 audit CLI。已验证样本中插桩同步至第一次 Restore 花费约 217–226 秒。180 或 230 秒的外层限时会截断实验。520 秒限时下通过一次，未改内部同步参数。双卡不能覆盖 EP8 混合核与通信窗口行为。

## 升级时

如果更换工具或采集模式，先停止使用该探针。检查 msopprof --version、工具和库摘要、导出函数签名、原生同步支持。优先验证工具本身是否已能稳定采集。若仍需对齐，先用独立诊断记录实际回调、恢复和流同步顺序，再决定最终屏障的位置。任何新顺序需独立版本、源码校验和原生/采集对照。禁止仅替换哈希绕过版本检查。
