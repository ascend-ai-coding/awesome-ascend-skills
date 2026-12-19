# HCCL通信与Ascend C协同检视规则

```
<适用>
语言: C++
侧别: All
默认启用: true

领域: true
触发: Hccl, hccl_, HCCL_, Hcom, AllGather, ReduceScatter, AlltoAllV, AlltoAllv, sendCounts, recvCounts, SetAtomicAdd, SetAtomicMax, SetAtomicMin, DisableDmaAtomic, SetAtomicNone, FetchEventID, AllocEventID, ReleaseEventID, HardEvent, SetFlag, WaitFlag, EVENT_ID, taskCache, TaskCache, Mc2InitTiling, Mc2CcTiling
排除场景: 不涉及通信且未使用显式HardEvent事件或DMA原子搬运的普通计算代码；仅有同名业务变量且未使用相关接口的代码
</适用>
```

## 快速索引

| 规范编号 | 规范名称 | 类别 | 严重级别 | 适用范围 |
|---------|---------|------|---------|---------|
| HCCL-1 | 普通GM写入前必须关闭DMA原子模式 | 数据搬运 | 高 | [适用: Kernel] |
| HCCL-2 | 在途HardEvent必须保留独立ID | 并发安全 | 高 | [适用: Kernel] |
| HCCL-3 | 双缓冲复写前必须等待同槽消费完成 | 通信同步 | 高 | [适用: Kernel] |
| HCCL-4 | 变长通信注册范围必须覆盖最大结束位移 | 内存安全 | 高 | [适用: All] |
| HCCL-5 | 通信输出必须按逻辑rank布局 | API使用 | 高 | [适用: All] |
| HCCL-6 | 通信任务缓存必须校验语义和资源代次 | 资源管理 | 高 | [适用: Host] |
| HCCL-7 | 图捕获资源必须覆盖全部回放寿命 | 资源管理 | 高 | [适用: Host] |
| HCCL-8 | 异步建链必须逐通道检查就绪状态 | API使用 | 高 | [适用: Host] |
| HCCL-9 | Notify索引必须小于接收对象容量 | 资源管理 | 高 | [适用: All] |
| HCCL-10 | 跨rank通知必须匹配方向和代次 | 通信同步 | 高 | [适用: All] |
| HCCL-11 | 完成原语必须覆盖所用通道 | 通信同步 | 高 | [适用: All] |
| HCCL-12 | 超时后回收必须确认在途访问停止 | 资源管理 | 高 | [适用: All] |
| HCCL-13 | 通信恢复必须隔离旧任务和旧信号 | 通信同步 | 高 | [适用: All] |
| HCCL-14 | 非幂等通信结果未知时禁止单rank重放 | 通信同步 | 高 | [适用: All] |
| HCCL-15 | 直接传输必须使用当前peer的有效映射 | 内存安全 | 高 | [适用: All] |
| HCCL-16 | scratch回退路径必须保留容量检查 | 内存安全 | 高 | [适用: All] |
| HCCL-17 | 通信图资源必须按真实任务参数规划 | Tiling设计 | 高 | [适用: Host] |
| HCCL-18 | ReduceScatterV动态计数必须保留未知首维 | Tiling设计 | 高 | [适用: Host] |
| HCCL-19 | 未启用引擎跳过时不得清空聚合资源 | 资源管理 | 高 | [适用: Host] |
| HCCL-20 | 新增通信TilingKey必须有可达实现 | Tiling设计 | 高 | [适用: All] |
| HCCL-21 | 通信算法选择必须先过滤能力约束 | API使用 | 高 | [适用: Host] |
| HCCL-22 | AlltoAllV资源去重必须保留通道身份 | 资源管理 | 高 | [适用: Host] |

---

## HCCL-1: 普通GM写入前必须关闭DMA原子模式

**严重级别**：高

### 问题描述

纯计算Kernel仅在显式使用DMA原子搬运时适用本条；普通非原子搬运不在本条范围。

DMA原子搬运结束后，普通GM覆盖写入前必须关闭原子模式，否则覆盖写入会继续执行原子归约。

> **交叉引用**：原子累加初值复用 [ascendc-topk.md](ascendc-topk.md) TOPK-7；日落接口检查复用 [ascendc-sunset-api.md](ascendc-sunset-api.md) SUNSET-1。

**事实来源与适用边界**

[原子开关实现](https://gitcode.com/cann/asc-devkit/blob/a653a1e61a4c35d7fb998c59728b6345b5d74f8d/impl/basic_api/kernel_operator_set_atomic_intf_impl.h#L66)定义SetAtomicAdd及DisableDmaAtomic/SetAtomicNone的委托关系；[HCCL原子信号实例](https://gitcode.com/cann/hccl/blob/b3a8fe96684c4cf736e052c60e7d04749431b374/src/ops/op_common/algorithm/template/aiv/aiv_interface/sync_interface.h#L36)展示原子设置、搬运与恢复。适用于引用实现支持的NPU架构及数据类型；普通写入需恢复的判断由该状态机制推导，不把历史SetAtomicNone示例作为新版本推荐。示例采用支持DisableDmaAtomic的版本，恢复状态不等于等待搬运完成。

**示例类型**：真实API调用片段，依据上述来源；变量、头文件及初始化由调用上下文提供，不是独立可编译程序。

### 错误示例

```cpp
// ❌ 错误示例
AscendC::SetAtomicAdd<float>();
AscendC::DataCopy(reduceGm, partialLocal, count);
AscendC::DataCopy(copyGm, ordinaryLocal, count); // 本意覆盖，原子模式仍开启。
```

### 正确示例

```cpp
// ✅ 正确示例
// 目标版本支持DisableDmaAtomic，归约目标已按本轮契约初始化。
AscendC::SetAtomicAdd<float>();
AscendC::DataCopy(reduceGm, partialLocal, count);
AscendC::DisableDmaAtomic();
AscendC::DataCopy(copyGm, ordinaryLocal, count);
```

### 注意事项

涉及API时，以目标CANN版本和产品的官方契约为准。协议示意中的辅助函数须映射到实际实现。仅有关键词命中或材料缺口时记录核验状态，缺陷判定须有具体违规路径和证据。

### 专属检视方法

先通过`ascendc-docs-search`核对目标CANN版本官方文档和目标分支实现，确认DMA原子模式的作用范围、恢复接口及目标产品支持；记录版本、产品、接口及来源。资料不足时记录“核验未完成”，不据此产生缺陷；已有具体问题模式和证据时再按methodology阈值判定，低于70%为LOW、不判违规，70–79%为SUSPICIOUS，80%及以上为FAIL。协议示意辅助函数须映射到实际实现。

```bash
rg -n -i -C 4 'SetAtomic(Add|Max|Min)|DisableDmaAtomic|SetAtomicNone|DataCopy(Pad)?' <file>
```

**判定**：逐条核对“开启原子模式 → 普通GM写入”的可达路径；普通写入前没有恢复接口即违规。连续原子归约不要求逐次恢复，恢复接口按目标版本选择。

---

## HCCL-2: 在途HardEvent必须保留独立ID

**严重级别**：高

### 问题描述

同方向的重叠在途事件必须保留独立ID；AllocEventID取得的ID必须在对应Wait完成后释放。FetchEventID不占用ID，不能用于保留重叠事件；复用仍在途的ID会混淆不同事件的完成信号。

> **交叉引用**：核内事件方向及Set/Wait配对复用 [ascendc-kernel-rules.md](ascendc-kernel-rules.md) KERNEL-10；跨核flag复用同文件 KERNEL-4；MC²协议复用 [MC2-3.2](mc2-communication-compute.md#mc2-3-2)。

**事实来源与适用边界**

[FetchEventID](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/82RC1alpha002/API/ascendcopapi/atlasascendc_api_07_0116.html)、[AllocEventID](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/82RC1alpha002/API/ascendcopapi/atlasascendc_api_07_0114.html)、[ReleaseEventID](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/82RC1alpha002/API/ascendcopapi/atlasascendc_api_07_0115.html)的功能、约束及示例，基线为CANN 8.2.RC1.alpha002，列明Atlas训练系列、Atlas推理系列AI Core、A2训练/800I A2/A200I A2 Box。该基线说明Fetch不保留ID、Alloc占用至Release；生命周期示例先Wait再Release。固定ID重叠复用检查据相同事件身份的冲突推导；TQue隐式同步、ISASI及其他产品的资源机制另查对应契约。

**示例类型**：真实API调用片段，依据上述来源；变量、头文件及初始化由调用上下文提供，不是独立可编译程序。

### 错误示例

```cpp
// ❌ 错误示例
const auto first = pipe.FetchEventID(AscendC::HardEvent::MTE2_V);
AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(first);
const auto second = pipe.FetchEventID(AscendC::HardEvent::MTE2_V);
AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(second); // first尚未Wait，ID可能相同。
```

### 正确示例

```cpp
// ✅ 正确示例
// 目标产品支持显式事件分配；各生产者位于对应SetFlag之前。
const auto first = pipe.AllocEventID<AscendC::HardEvent::MTE2_V>();
const auto second = pipe.AllocEventID<AscendC::HardEvent::MTE2_V>();
AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(first);
AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(second);
AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(first);
pipe.ReleaseEventID<AscendC::HardEvent::MTE2_V>(first);
AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(second);
pipe.ReleaseEventID<AscendC::HardEvent::MTE2_V>(second);
```

### 注意事项

涉及API时，以目标CANN版本和产品的官方契约为准。协议示意中的辅助函数须映射到实际实现。仅有关键词命中或材料缺口时记录核验状态，缺陷判定须有具体违规路径和证据。

### 专属检视方法

先通过`ascendc-docs-search`核对目标CANN版本官方文档和目标分支实现，确认HardEvent类型、固定EVENT_ID、Fetch/Alloc/ReleaseEventID的占用语义及Set/Wait复用约束；记录版本、产品、接口及来源。资料不足时记录“核验未完成”，不据此产生缺陷；已有具体问题模式和证据时再按methodology阈值判定，低于70%为LOW、不判违规，70–79%为SUSPICIOUS，80%及以上为FAIL。协议示意辅助函数须映射到实际实现。

```bash
rg -n -i -C 4 'FetchEventID|AllocEventID|ReleaseEventID|SetFlag|WaitFlag' <dir>
```

1. 将固定EVENT_ID与Fetch/Alloc取得的ID一起追踪，补读完整调用及相关函数定义，记录事件所属执行上下文、HardEvent类型、实际ID、分支、循环轮次和Set/Wait/Release位置。
2. 展开首轮与后续轮次，追踪ID赋值和传参；检查if/return/break是否绕过Wait，或使ID在等待前被复用、释放。
3. 按可达执行路径比较同类型、同ID事件的Set、Wait完成和Release顺序，不以源文件行号先后代替执行关系。

**判定**：同一执行上下文中，同类型同ID的第二次Set可在第一次Wait完成前执行，或Release可在对应Wait完成前执行即违规。立即Set/Wait且无重叠的FetchEventID不要求Release。

---

## HCCL-3: 双缓冲复写前必须等待同槽消费完成

**严重级别**：高

### 问题描述

ping/pong槽复写前，必须等待该槽上一代通信和计算消费者全部完成。仅等待另一槽或完成任务提交，不能证明该槽可复用；提前复写会覆盖消费者仍需读取的数据。

**事实来源与适用边界**

[已提交任务完成语义](https://gitcode.com/cann/hcomm/blob/7039f58f0a918d11a691664b088345cf54323e0c/docs/zh/api_ref/comm_opdev/data_plane_api/cpu-cpu_ts-aicpu_ts/communication_operations/HcommChannelDrainOnThread.md)与[AllGather分轮缓冲执行](https://gitcode.com/cann/hccl/blob/b3a8fe96684c4cf736e052c60e7d04749431b374/src/ops/all_gather/algorithm/executor/ins_v2_all_gather_omnipipe_executor.cc#L560)分别提供异步访问完成和循环缓冲实例。由同一地址旧读与新写的先后关系推导本条；适用于存在重叠在途消费者的通信/计算流水，不能把某个引擎的Drain移用到其他引擎。同一有序流或框架已保证旧读完成时不额外要求Host等待。

**示例类型**：协议伪代码，仅表达状态和执行关系；辅助函数及符号不构成CANN API声明。

### 错误示例

```cpp
// ❌ 错误示例
// 协议示意：PostAsync返回完成凭据，允许通信尚未结束。
PostAsync(ping, generation0);
WaitLastConsumer(pong, generation1);
Overwrite(ping, generation2); // 未等ping的generation0完成。
```

### 正确示例

```cpp
// ✅ 正确示例
// 协议示意：等待覆盖该槽全部通信与计算消费者。
PostAsync(ping, generation0);
WaitLastConsumer(ping, generation0);
Overwrite(ping, generation2);
```

### 注意事项

涉及API时，以目标CANN版本和产品的官方契约为准。协议示意中的辅助函数须映射到实际实现。仅有关键词命中或材料缺口时记录核验状态，缺陷判定须有具体违规路径和证据。

### 专属检视方法

先通过`ascendc-docs-search`核对目标CANN版本官方文档和目标分支实现，确认通信提交与完成凭据的语义及buffer可复用时点；记录版本、产品、接口及来源。资料不足时记录“核验未完成”，不据此产生缺陷；已有具体问题模式和证据时再按methodology阈值判定，低于70%为LOW、不判违规，70–79%为SUSPICIOUS，80%及以上为FAIL。协议示意辅助函数须映射到实际实现。

```bash
rg -n -i -C 4 'ping|pong|doublebuffer|bufferindex|slot|Commit|Wait|SetFlag|WaitFlag' <dir>
```

1. 反查槽位地址及偏移，按实际buffer记录每轮写入、通信/计算消费者、完成凭据和下轮复写位置。
2. 代入首轮及相邻两轮的槽位索引，核对等待绑定的地址和代次；展开等待函数，确认其覆盖该槽全部消费者。
3. 检查分支和循环回边，确认所有下轮复写路径都经过旧代最后消费者的完成确认。

**判定**：同槽下轮写入可先于旧代最后消费完成即违规。首次使用的槽无旧代可等待；等待另一槽或仅完成任务提交不证明可复写。

---

## HCCL-4: 变长通信注册范围必须覆盖最大结束位移

**严重级别**：高

### 问题描述

AlltoAllV分配、注册范围必须覆盖所有非空段的实际访问。元素位移的字节跨度为`max(displ[i]+count[i])×dtypeBytes`，不能用`sum(counts)×dtypeBytes`替代。

> **交叉引用**：位移算术的溢出、回绕检查复用 [ascendc-red-line.md](ascendc-red-line.md)；搬运单位及对齐复用 [ascendc-kernel-rules.md](ascendc-kernel-rules.md) KERNEL-1。

**事实来源与适用边界**

[Host AlltoAllV参数单位](https://gitcode.com/cann/hccl/blob/b3a8fe96684c4cf736e052c60e7d04749431b374/docs/zh/api_ref/comm_op_interface/HcclAlltoAllV.md)及[AlltoAllVConstructOpParam与PreCheckSymmetricMemory](https://gitcode.com/cann/hccl/blob/b3a8fe96684c4cf736e052c60e7d04749431b374/src/ops/all_to_all_v/all_to_all_v.cc#L641)。适用范围为引用版本Host AlltoAllV中按元素计数/位移的收发段；含洞跨度公式由非空段区间并集的最大结束位置推导。其他Kernel/后端封装先确认单位；保守注册更大的已分配区域合法。

**示例类型**：布局/算术片段，按上述接口的单位推导，不构成完整API调用样例。

### 错误示例

```cpp
// ❌ 错误示例
// Host侧：counts={2,2}，displs={0,100}，元素宽度为4字节。
const uint64_t spanBytes = (counts[0] + counts[1]) * dtypeBytes; // 16字节。
// 第2段实际访问[400,408)，只注册[0,16)不能覆盖。
```

### 正确示例

```cpp
// ✅ 正确示例
// Host侧：counts/displs非负且长度等于rankSize；dtypeBytes>0及加乘安全已由上游证明。
uint64_t endElements = 0;
for (uint32_t i = 0; i < rankSize; ++i) {
    if (counts[i] == 0) {
        continue;
    }
    const uint64_t end = displs[i] + counts[i];
    if (end > endElements) {
        endElements = end;
    }
}
const uint64_t spanBytes = endElements * dtypeBytes; // 示例为408字节。
// 分配、注册和执行均覆盖该跨度。
```

### 注意事项

涉及API时，以目标CANN版本和产品的官方契约为准。协议示意中的辅助函数须映射到实际实现。仅有关键词命中或材料缺口时记录核验状态，缺陷判定须有具体违规路径和证据。

### 专属检视方法

先通过`ascendc-docs-search`核对目标CANN版本官方文档和目标分支实现，确认counts/displacements的类型、元素/字节单位及内存注册契约；记录版本、产品、接口及来源。资料不足时记录“核验未完成”，不据此产生缺陷；已有具体问题模式和证据时再按methodology阈值判定，低于70%为LOW、不判违规，70–79%为SUSPICIOUS，80%及以上为FAIL。协议示意辅助函数须映射到实际实现。

```bash
rg -n -i -C 4 'AlltoAllv|counts|displs|MemReg|Register|spanBytes|bufferSize' <file>
```

分别从收发路径提取rankSize、counts/displs、元素宽度、分配容量和注册容量，确认位移单位后换算为下列元素位移与字节容量。替换示例输入，复算逻辑跨度：

```bash
python3 - <<'PY'
rank_size = 2
counts, displs = [2, 2], [0, 100]
dtype_bytes, allocated_bytes, registered_bytes = 4, 16, 16
if (type(rank_size) is not int or rank_size <= 0
        or len(counts) != rank_size or len(displs) != rank_size
        or any(type(v) is not int or v < 0 for v in counts + displs)
        or type(dtype_bytes) is not int or dtype_bytes <= 0
        or any(type(v) is not int or v < 0
               for v in (allocated_bytes, registered_bytes))):
    raise SystemExit('INPUT_INVALID')
logical_span = max((displs[i] + counts[i] for i in range(rank_size)
                    if counts[i] > 0), default=0) * dtype_bytes
print('logical_span=', logical_span,
      'allocated_covers_logical=', allocated_bytes >= logical_span,
      'registered_covers_logical=', registered_bytes >= logical_span)
PY
```

**判定**：分别核对收发路径的实际访问结束位置，包括该路径确实存在的对齐或尾块扩展；超过分配或注册容量即违规。复算结果仅证明逻辑跨度，不能替代实际访问检查及工程加乘溢出校验。counts={2,2}、displs={0,100}、dtypeBytes=4时逻辑跨度为408字节，16字节不能覆盖；零长度段不计入跨度。实际访问范围无法确认时标待核验。

---

## HCCL-5: 通信输出必须按逻辑rank布局

**严重级别**：高

### 问题描述

AllGather的第r段必须来自通信域逻辑rank r；ReduceScatter必须返回该rank的归约分片。物理卡号和算法临时rank不能直接作为最终输出段号。

> **交叉引用**：通信签名及跨rank参数一致性复用 [MC2-3.4](mc2-communication-compute.md#mc2-3-4) 和 [MC2-3.5](mc2-communication-compute.md#mc2-3-5)。

**事实来源与适用边界**

[AllGather功能与sendCount](https://gitcode.com/cann/hccl/blob/b3a8fe96684c4cf736e052c60e7d04749431b374/docs/zh/api_ref/comm_op_interface/HcclAllGather.md)、[ReduceScatter功能与recvCount](https://gitcode.com/cann/hccl/blob/b3a8fe96684c4cf736e052c60e7d04749431b374/docs/zh/api_ref/comm_op_interface/HcclReduceScatter.md)。适用于文档产品矩阵支持的Host接口；示例为元素偏移计算片段，不是Kernel接口签名。内部临时rank和重排可不同，最终输出仍按当前通信域的逻辑rank核对。

**示例类型**：布局/算术片段，按上述接口的单位推导，不构成完整API调用样例。

### 错误示例

```cpp
// ❌ 错误示例
// count以元素计；物理设备号与通信域逻辑rank不同。
const uint64_t offset = deviceId * sendCount; // 错把物理卡号当AllGather段号。
```

### 正确示例

```cpp
// ✅ 正确示例
// logicalRank由当前通信域成员映射取得，加乘及容量已验证。
const uint64_t offset = logicalRank * sendCount;
// 输出第logicalRank段存放该逻辑rank的输入。
```

### 注意事项

涉及API时，以目标CANN版本和产品的官方契约为准。协议示意中的辅助函数须映射到实际实现。仅有关键词命中或材料缺口时记录核验状态，缺陷判定须有具体违规路径和证据。

### 专属检视方法

先通过`ascendc-docs-search`核对目标CANN版本官方文档和目标分支实现，确认通信输出的rank顺序、计数单位和布局契约；记录版本、产品、接口及来源。资料不足时记录“核验未完成”，不据此产生缺陷；已有具体问题模式和证据时再按methodology阈值判定，低于70%为LOW、不判违规，70–79%为SUSPICIOUS，80%及以上为FAIL。协议示意辅助函数须映射到实际实现。

```bash
rg -n -i -C 4 'AllGather|ReduceScatter|rankId|logicalRank|deviceId|offset|stride' <dir>
```

**判定**：列出“逻辑rank → 最终输出偏移”，核对AllGather偏移r×sendCount、ReduceScatter分片r×recvCount；物理卡号或临时rank导致分片归属错误即违规。Kernel封装的count单位按实际原型换算。

---

## HCCL-6: 通信任务缓存必须校验语义和资源代次

**严重级别**：高

### 问题描述

缓存复用必须匹配任务生成所依赖的语义参数及当前资源代次。通信域重建或资源替换后，不得仅凭相同地址或名称复用旧任务，否则旧任务可能仍引用已失效的channel或workspace。

**事实来源与适用边界**

[缓存键读取的语义字段](https://gitcode.com/cann/hccl/blob/b3a8fe96684c4cf736e052c60e7d04749431b374/src/ops/op_common/algorithm/template/aicpu/task_cache/aicpu_task_cache_key.cc#L42)、[任务生成与缓存执行](https://gitcode.com/cann/hccl/blob/b3a8fe96684c4cf736e052c60e7d04749431b374/src/ops/op_common/algorithm/template/aicpu/kernel_launch.cc)和[通信域缓存清理](https://gitcode.com/cann/hccl/blob/b3a8fe96684c4cf736e052c60e7d04749431b374/src/ops/op_common/algorithm/template/aicpu/task_cache/aicpu_task_cache_comm_manager.cc#L31)。适用于该AICPU任务缓存路径；旧任务引用旧资源的风险据生成/复用/清理关系推导，不声称实现已有epoch字段。框架能证明句柄稳定且缓存已刷新时通过。

**示例类型**：协议伪代码，仅表达状态和执行关系；辅助函数及符号不构成CANN API声明。

### 错误示例

```cpp
// ❌ 错误示例
// 协议示意：重建后comm地址复用，旧任务仍引用旧channel/workspace。
const auto key = MakeKey(commAddress, count);
Replay(cache[key], rebuiltResources); // 未核验模式、布局和资源代次。
```

### 正确示例

```cpp
// ✅ 正确示例
// 协议示意：生成期语义字段与资源代次均纳入复用判据。
const auto key = MakeKey(commIdentity, resourceEpoch, instructionSignature);
if (CacheMatches(key, currentResources)) {
    Replay(cache[key], currentResources);
} else {
    BuildCurrentTask(key, currentResources);
}
```

### 注意事项

涉及API时，以目标CANN版本和产品的官方契约为准。协议示意中的辅助函数须映射到实际实现。仅有关键词命中或材料缺口时记录核验状态，缺陷判定须有具体违规路径和证据。

### 专属检视方法

先通过`ascendc-docs-search`核对目标CANN版本官方文档和目标分支实现，确认任务缓存键、句柄有效期及资源代次契约；记录版本、产品、接口及来源。资料不足时记录“核验未完成”，不据此产生缺陷；已有具体问题模式和证据时再按methodology阈值判定，低于70%为LOW、不判违规，70–79%为SUSPICIOUS，80%及以上为FAIL。协议示意辅助函数须映射到实际实现。

```bash
rg -n -i -C 4 'taskCache|cachekey|lookup|replay|resourceEpoch|supportSymmetricMemory' <dir>
```

**判定**：逐项对照生成阶段读取的dtype、shape、布局、模式、引擎与缓存键/命中校验；改变任务的参数仍命中且未更新即违规。再定位重建、恢复、资源替换后的首次lookup，旧资源仍可被引用即违规。

---

## HCCL-7: 图捕获资源必须覆盖全部回放寿命

**严重级别**：高

### 问题描述

图捕获的借用资源必须保持有效，直至禁止后续回放且最后消费者完成。捕获返回和回放提交成功不能作为释放依据，否则后续回放可能访问已失效资源。

> **交叉引用**：基础Init/Commit/Wait/Finalize配对复用 [MC2-3.6](mc2-communication-compute.md#mc2-3-6) 和 [MC2-3.7](mc2-communication-compute.md#mc2-3-7)。

**事实来源与适用边界**

[ACL Graph捕获、重复回放与生命周期](https://gitcode.com/cann/hcomm/blob/7039f58f0a918d11a691664b088345cf54323e0c/docs/zh/aclgraph/aclgraph_introduction.md)的1.3、2.4节提供回放机制。借用地址不得早于最后消费者失效是据该机制推导的所有权要求，适用于实际借用workspace/参数的捕获路径。资料按Runtime接口实现描述，不等同独立产品支持矩阵；被捕获时复制或框架接管的资源按实际所有权判断。

**示例类型**：协议伪代码，仅表达状态和执行关系；辅助函数及符号不构成CANN API声明。

### 错误示例

```cpp
// ❌ 错误示例
// 协议示意：捕获仅记录地址，未拷贝参数或接管资源。
CaptureCommunication(graph, workspace, params);
Release(workspace, params);
ReplayAsync(graph); // 回放访问已释放资源。
```

### 正确示例

```cpp
// ✅ 正确示例
// 协议示意：资源所有者覆盖图的全部可回放寿命。
CaptureCommunication(graph, workspace, params);
ReplayAsync(graph);
DisableFurtherReplayAndWaitAllConsumers(graph);
Release(workspace, params);
```

### 注意事项

涉及API时，以目标CANN版本和产品的官方契约为准。协议示意中的辅助函数须映射到实际实现。仅有关键词命中或材料缺口时记录核验状态，缺陷判定须有具体违规路径和证据。

### 专属检视方法

先通过`ascendc-docs-search`核对目标CANN版本官方文档和目标分支实现，确认图捕获/回放的所有权及全部消费者完成保证；记录版本、产品、接口及来源。资料不足时记录“核验未完成”，不据此产生缺陷；已有具体问题模式和证据时再按methodology阈值判定，低于70%为LOW、不判违规，70–79%为SUSPICIOUS，80%及以上为FAIL。协议示意辅助函数须映射到实际实现。

```bash
rg -n -i -C 4 'capture|replay|workspace|params|Finalize|Destroy|free|release' <dir>
```

1. 补读捕获实现及资源创建/销毁路径，逐地址记录资源所有者、借用/复制方式、捕获位置、回放入口和释放/栈退出位置。
2. 展开回放提交和销毁函数，列出最后消费者及完成凭据；核对所有释放路径是否先禁止后续回放，再等待消费者完成。
3. 对照实际接口或框架契约确认禁止回放与完成等待的覆盖范围，不能以示意辅助函数名作为完成证明。

**判定**：可继续回放或仍有消费者时借用资源已失效即违规。被同步复制的参数及框架已接管的资源按其所有权契约判断。

---

## HCCL-8: 异步建链必须逐通道检查就绪状态

**严重级别**：高

### 问题描述

950PR/950DT的HcommChannelCreate/GetStatus路径必须逐通道确认建链就绪。查询成功不代表通道就绪：状态0允许下发，1继续建链，2～5按失败处理。

**事实来源与适用边界**

[创建与异步建链](https://gitcode.com/cann/hcomm/blob/7039f58f0a918d11a691664b088345cf54323e0c/docs/zh/api_ref/comm_opdev/control_plane_api/basic_resource_mgmt/HcommChannelCreate.md)、[GetStatus功能、状态表和串行约束](https://gitcode.com/cann/hcomm/blob/7039f58f0a918d11a691664b088345cf54323e0c/docs/zh/api_ref/comm_opdev/control_plane_api/basic_resource_mgmt/HcommChannelGetStatus.md)。该固定版本仅列Ascend 950PR/950DT支持；状态0就绪、1推进、2–5失败，调用返回值与逐通道状态分别核对。同句柄查询/通信/销毁须串行；已有同步建链或上层就绪保证的封装不重复查询。

**示例类型**：真实API调用片段，依据上述来源；QUERY_FAILED等错误码为协议示意，使用时映射实际返回类型。变量、头文件及初始化由调用上下文提供，不是独立可编译程序。

### 错误示例

```cpp
// ❌ 错误示例
const auto ret = HcommChannelGetStatus(channels, channelNum, statuses);
if (ret == 0) SubmitOnChannel(channels[0]); // 协议示意：未检查statuses[0]。
```

### 正确示例

```cpp
// ✅ 正确示例
const auto ret = HcommChannelGetStatus(channels, channelNum, statuses);
if (ret != 0) {
    return QUERY_FAILED; // 协议示意错误码。
}
if (statuses[0] == 0) {
    SubmitOnChannel(channels[0]);
} else {
    HandlePendingOrFailedStatus(statuses[0]);
}
```

### 注意事项

涉及API时，以目标CANN版本和产品的官方契约为准。协议示意中的辅助函数须映射到实际实现。仅有关键词命中或材料缺口时记录核验状态，缺陷判定须有具体违规路径和证据。

### 专属检视方法

先通过`ascendc-docs-search`核对目标CANN版本官方文档和目标分支实现，确认建链接口返回语义、逐通道状态和就绪条件；记录版本、产品、接口及来源。资料不足时记录“核验未完成”，不据此产生缺陷；已有具体问题模式和证据时再按methodology阈值判定，低于70%为LOW、不判违规，70–79%为SUSPICIOUS，80%及以上为FAIL。协议示意辅助函数须映射到实际实现。

```bash
rg -n -i -C 4 'HcommChannelCreate|HcommChannelGetStatus|channelList|statusList|statuses' <file>
```

**判定**：对每个使用的channelList[i]核对statusList[i]及查询返回值；查询失败后读取旧状态，或状态非0仍下发即违规。同步建链或上层已证明就绪的封装不重复要求查询。

---

## HCCL-9: Notify索引必须小于接收对象容量

**严重级别**：高

### 问题描述

Notify索引必须满足0≤notifyIdx<接收Thread或Channel的notifyNum。远端通知使用对端容量，本地等待使用本地所属对象容量。

> **交叉引用**：通用输入合法性检查复用 [cpp-secure.md](cpp-secure.md) SEC-3.1。

**事实来源与适用边界**

[Notify目标及remoteNotifyIdx约束](https://gitcode.com/cann/hcomm/blob/7039f58f0a918d11a691664b088345cf54323e0c/docs/zh/api_ref/comm_opdev/data_plane_api/cpu-cpu_ts-aicpu_ts/communication_operations/HcommChannelNotifyRecordOnThread.md)。以固定版本参数表的远端channel配置为准；本地Thread、远端Channel和其他引擎的容量分别取实际创建对象。产品和引擎限于该接口支持表，不能用本地thread数量代替接收方notifyNum。零容量是否允许由创建契约确定。

**示例类型**：协议伪代码，仅表达状态和执行关系；辅助函数及符号不构成CANN API声明。

### 错误示例

```cpp
// ❌ 错误示例
// 协议示意：threadNum=8，但接收Channel仅分配2个Notify。
if (notifyIdx < threadNum) RecordRemoteNotify(channel, notifyIdx);
```

### 正确示例

```cpp
// ✅ 正确示例
// 协议示意：notifyIdx为无符号索引，remoteNotifyNum来自本次建链的对端配置。
if (notifyIdx >= remoteNotifyNum) {
    return PARAM_ERROR;
}
RecordRemoteNotify(channel, notifyIdx);
```

### 注意事项

涉及API时，以目标CANN版本和产品的官方契约为准。协议示意中的辅助函数须映射到实际实现。仅有关键词命中或材料缺口时记录核验状态，缺陷判定须有具体违规路径和证据。

### 专属检视方法

先通过`ascendc-docs-search`核对目标CANN版本官方文档和目标分支实现，确认Notify索引的接收对象、容量及边界约束；记录版本、产品、接口及来源。资料不足时记录“核验未完成”，不据此产生缺陷；已有具体问题模式和证据时再按methodology阈值判定，低于70%为LOW、不判违规，70–79%为SUSPICIOUS，80%及以上为FAIL。协议示意辅助函数须映射到实际实现。

```bash
rg -n -i -C 4 'Notify(Record|Wait)|Write.*Notify|remoteNotifyIdx|notifyIdx|notifyNum|threadNum' <dir>
```

1. 从通知/等待的目标句柄反查创建配置，记录接收对象、所属rank、notifyNum和索引来源，核对远端容量与本地容量是否被混用。
2. 按目标版本契约确认容量与索引的合法范围。notifyNum>0时，分别代入0、notifyNum-1和notifyNum，前两者在其他参数合法时应允许，最后一者必须拒绝。
3. 若契约允许notifyNum=0，该对象无合法通知索引；若不允许0，先按非法创建参数处理，不套用正容量边界用例。

**判定**：实际索引越界，或可达路径允许越界索引进入通知/等待调用即违规。校验采用其他对象容量时，须代入接收对象真实容量复核；索引范围无法确认时标待核验。

---

## HCCL-10: 跨rank通知必须匹配方向和代次

**严重级别**：高

### 问题描述

跨rank通知与等待必须匹配发送方向、槽位及代次。复用槽前必须消费或隔离旧信号；零数据量不能删除对端仍需的控制通知。漏发通知会使等待缺少配对信号，错代消费会错误满足新轮同步条件。

**事实来源与适用边界**

[通知记录](https://gitcode.com/cann/hcomm/blob/7039f58f0a918d11a691664b088345cf54323e0c/docs/zh/api_ref/comm_opdev/data_plane_api/cpu-cpu_ts-aicpu_ts/communication_operations/HcommChannelNotifyRecordOnThread.md)、[通知等待及约束](https://gitcode.com/cann/hcomm/blob/7039f58f0a918d11a691664b088345cf54323e0c/docs/zh/api_ref/comm_opdev/data_plane_api/cpu-cpu_ts-aicpu_ts/communication_operations/HcommChannelNotifyWaitOnThread.md)。由通知/等待的目标、索引和消费关系推导跨轮及零流量配对检查，适用于对应接口产品/引擎支持范围；文档不提供通用epoch字段或一套全局握手。已有协议隔离、非消费型信号或无需握手的分支按实际契约处理。

**示例类型**：协议伪代码，仅表达状态和执行关系；辅助函数及符号不构成CANN API声明。

### 错误示例

```cpp
// ❌ 错误示例
// 协议示意：B仍等待来自A的控制通知。
if (sendCount != 0) RecordNotifyToPeer(peerB, slot, epoch);
ReuseNotifySlot(slot, epoch + 1); // 旧代通知可能尚未消费。
```

### 正确示例

```cpp
// ✅ 正确示例
// 协议示意：由双方共同通信计划决定控制边。
if (plan.requiresNotify) {
    RecordNotifyToPeer(peerB, slot, epoch);
}
WaitNotifyConsumed(slot, epoch);
ReuseNotifySlot(slot, epoch + 1);
```

### 注意事项

涉及API时，以目标CANN版本和产品的官方契约为准。协议示意中的辅助函数须映射到实际实现。仅有关键词命中或材料缺口时记录核验状态，缺陷判定须有具体违规路径和证据。

### 专属检视方法

先通过`ascendc-docs-search`核对目标CANN版本官方文档和目标分支实现，确认Notify方向、消费语义和跨轮复用条件；记录版本、产品、接口及来源。资料不足时记录“核验未完成”，不据此产生缺陷；已有具体问题模式和证据时再按methodology阈值判定，低于70%为LOW、不判违规，70–79%为SUSPICIOUS，80%及以上为FAIL。协议示意辅助函数须映射到实际实现。

```bash
rg -n -i -C 4 'Notify(Record|Wait)|sendCount|recvCount|epoch|generation|slot|hasSend' <dir>
```

**判定**：将两端通知/等待调用按(peer, direction, slot, epoch)配对，并代入单向零流量分支；存在等待但无对应通知，或旧代信号可满足新代等待即违规。协议明确无需控制握手的分支除外。

---

## HCCL-11: 完成原语必须覆盖所用通道

**严重级别**：高

### 问题描述

回收或复用通道资源前，必须确认所选完成原语覆盖该通道的在途请求，否则未完成请求可能访问已失效资源。Drain的已提交请求完成语义不能直接替代Fence的保序语义。

**事实来源与适用边界**

[Drain完成范围](https://gitcode.com/cann/hcomm/blob/7039f58f0a918d11a691664b088345cf54323e0c/docs/zh/api_ref/comm_opdev/data_plane_api/cpu-cpu_ts-aicpu_ts/communication_operations/HcommChannelDrainOnThread.md)、[ChannelFence保序范围](https://gitcode.com/cann/hcomm/blob/7039f58f0a918d11a691664b088345cf54323e0c/docs/zh/api_ref/comm_opdev/data_plane_api/cpu-cpu_ts-aicpu_ts/communication_operations/HcommChannelFenceOnThread.md)、[Fence内部资源Flush范围](https://gitcode.com/cann/hcomm/blob/7039f58f0a918d11a691664b088345cf54323e0c/docs/zh/api_ref/comm_opdev/data_plane_api/cpu-cpu_ts-aicpu_ts/communication_operations/HcommFenceOnThread.md)。按各自产品、引擎与协议表使用；950PR/950DT Host CPU RoCE的内部Flush不能替代任意channel排空。保序和完成分别取证，已有排空及再下发依赖保证时不机械补Fence。

**示例类型**：协议伪代码，仅表达状态和执行关系；辅助函数及符号不构成CANN API声明。

### 错误示例

```cpp
// ❌ 错误示例
// 协议示意：内部资源表未包含指定channel的在途请求。
FlushInternalResources();
RecycleChannelBuffer(channel); // Flush成功不证明此通道已完成。
```

### 正确示例

```cpp
// ✅ 正确示例
// 协议示意：目标产品、引擎和协议支持指定通道排空。
DrainSpecifiedChannelAndConfirmCompletion(channel);
RecycleChannelBuffer(channel);
```

### 注意事项

涉及API时，以目标CANN版本和产品的官方契约为准。协议示意中的辅助函数须映射到实际实现。仅有关键词命中或材料缺口时记录核验状态，缺陷判定须有具体违规路径和证据。

### 专属检视方法

先通过`ascendc-docs-search`核对目标CANN版本官方文档和目标分支实现，确认Fence/Drain/Flush对引擎、协议及通道的完成与保序覆盖范围；记录版本、产品、接口及来源。资料不足时记录“核验未完成”，不据此产生缺陷；已有具体问题模式和证据时再按methodology阈值判定，低于70%为LOW、不判违规，70–79%为SUSPICIOUS，80%及以上为FAIL。协议示意辅助函数须映射到实际实现。

```bash
rg -n -i -C 4 'Hcomm(ChannelDrainOnThread|ChannelFence(OnThread)?|FenceOnThread)|Drain|Fence|Flush|Recycle' <dir>
```

1. 从回收/复用点反查在途请求，记录channel、请求所属引擎/协议及完成原语调用位置。
2. 展开完成封装，对照目标版本接口契约列出实际覆盖的channel和请求集合，核对失败分支是否仍执行回收。

**判定**：所用通道不在完成覆盖集合却回收即违规。950PR/950DT的Host CPU RoCE场景中，HcommFenceOnThread仅Flush内部已初始化资源，不作为任意通道排空证明。已完成排空且满足再下发依赖时，不因缺少Fence报告问题。

---

## HCCL-12: 超时后回收必须确认在途访问停止

**严重级别**：高

### 问题描述

等待超时不代表Device、NIC及peer停止访问资源。超时路径释放或复用buffer、句柄前，必须取得覆盖全部在途访问的停止确认。

**事实来源与适用边界**

[等待及超时参数](https://gitcode.com/cann/hcomm/blob/7039f58f0a918d11a691664b088345cf54323e0c/docs/zh/api_ref/comm_opdev/data_plane_api/cpu-cpu_ts-aicpu_ts/communication_operations/HcommChannelNotifyWaitOnThread.md)和[请求完成保证](https://gitcode.com/cann/hcomm/blob/7039f58f0a918d11a691664b088345cf54323e0c/docs/zh/api_ref/comm_opdev/data_plane_api/cpu-cpu_ts-aicpu_ts/communication_operations/HcommChannelDrainOnThread.md)。超时参数描述等待时限，不能由等待失败推出Device/NIC/peer访问已停止；本条由资源仍被异步访问的风险推导。仅用于超时后释放/复用路径；具体停止能力及产品支持须查实际接口，具有明确“返回即全部终止”保证的封装可以直接回收。

**示例类型**：协议伪代码，仅表达状态和执行关系；辅助函数及符号不构成CANN API声明。

### 错误示例

```cpp
// ❌ 错误示例
// 协议示意：Wait返回超时，远端写入可能仍在途。
if (WaitCompletion(task) == TIMEOUT) Free(buffer);
```

### 正确示例

```cpp
// ✅ 正确示例
// 协议示意：停止保证必须覆盖任务及其远端访问。
if (WaitCompletion(task) == TIMEOUT) {
    StopAndConfirmAllAccess(task);
    Free(buffer);
}
```

### 注意事项

涉及API时，以目标CANN版本和产品的官方契约为准。协议示意中的辅助函数须映射到实际实现。仅有关键词命中或材料缺口时记录核验状态，缺陷判定须有具体违规路径和证据。

### 专属检视方法

先通过`ascendc-docs-search`核对目标CANN版本官方文档和目标分支实现，确认超时、停止及完成确认对Device/NIC/peer在途访问的覆盖范围；记录版本、产品、接口及来源。资料不足时记录“核验未完成”，不据此产生缺陷；已有具体问题模式和证据时再按methodology阈值判定，低于70%为LOW、不判违规，70–79%为SUSPICIOUS，80%及以上为FAIL。协议示意辅助函数须映射到实际实现。

```bash
rg -n -i -C 4 'timeout|Stop|Abort|Cancel|free|Destroy|reuse' <dir>
```

1. 补读每个TIMEOUT出口至首次释放/复用的完整路径，记录task、buffer、Device/NIC/peer访问者、停止请求、完成确认和释放位置。
2. 搜索并展开实际停止/确认函数定义，对照目标版本契约记录其覆盖的访问者及成功/失败分支；请求提交成功不能代替访问停止确认。
3. 核对全部释放/复用路径是否具有覆盖在途访问的停止保证；示意函数StopAndConfirmAllAccess必须映射到实际实现和契约。

**判定**：仍可能存在在途访问的路径执行释放/复用即违规。接口明确保证超时返回已终止全部访问时通过；停止或超时契约无法确认时标待核验。

---

## HCCL-13: 通信恢复必须隔离旧任务和旧信号

**严重级别**：高

### 问题描述

通信恢复必须按域级协议停接任务、协调成员并隔离旧任务、句柄和信号。旧任务访问新轮复用资源或旧通知满足新轮等待，会破坏新轮数据与同步关系。

**事实来源与适用边界**

[Resume前置约束](https://gitcode.com/cann/hcomm/blob/7039f58f0a918d11a691664b088345cf54323e0c/docs/zh/api_ref/comm_mgr_c/HcclCommResume.md)明确要求恢复前停止本Device任务及集群同步；该版本标注预留、不支持开发者使用，列950PR/950DT、A3、A2适配。旧任务/句柄/信号隔离据恢复前后资源复用关系推导，不声称Resume自动提供所有保证，也不推荐业务直接调用预留接口。

**示例类型**：协议伪代码，仅表达状态和执行关系；辅助函数及符号不构成CANN API声明。

### 错误示例

```cpp
// ❌ 错误示例
// 协议示意：仅本rank进入新轮，旧任务仍可能产生信号。
StopHostSubmission();
ResumeWithNewPlan(comm);
AcceptNotify(oldSlot);
```

### 正确示例

```cpp
// ✅ 正确示例
// 协议示意：由目标集群恢复协议协调各成员。
StopHostSubmission();
CoordinateRecoveryAndQuiesceOldTasks(comm, oldEpoch);
IsolateOldHandlesAndSignals(oldEpoch);
ResumeWithNewPlan(comm, newEpoch);
```

### 注意事项

涉及API时，以目标CANN版本和产品的官方契约为准。协议示意中的辅助函数须映射到实际实现。仅有关键词命中或材料缺口时记录核验状态，缺陷判定须有具体违规路径和证据。

### 专属检视方法

先通过`ascendc-docs-search`核对目标CANN版本官方文档和目标分支实现，确认域级恢复、任务停止及旧句柄/信号隔离契约；记录版本、产品、接口及来源。资料不足时记录“核验未完成”，不据此产生缺陷；已有具体问题模式和证据时再按methodology阈值判定，低于70%为LOW、不判违规，70–79%为SUSPICIOUS，80%及以上为FAIL。协议示意辅助函数须映射到实际实现。

```bash
rg -n -i -C 4 'suspend|resume|recover|reset|epoch|generation|Notify' <dir>
```

1. 补读恢复入口及其调用链，记录通信域成员、旧/新代次和“停接单→协调成员→旧访问停止→句柄/信号隔离→新轮下发”的实际执行路径。
2. 展开旧任务停止、句柄隔离和通知过滤实现，核对失败或提前返回分支是否仍能进入新轮。
3. 对照域级恢复契约，逐项检查旧任务能否访问新轮资源、旧句柄能否被重新使用、旧信号能否满足新轮等待。

**判定**：旧任务、句柄或信号仍可干扰新轮即违规。已有域级恢复机制覆盖这些保证时，不重复添加握手；恢复契约无法确认时标待核验。

---

## HCCL-14: 非幂等通信结果未知时禁止单rank重放

**严重级别**：高

### 问题描述

原子归约、通知消费或远端写入结果未知时，禁止单rank直接重放非幂等操作。只有恢复协议证明未执行、幂等或完成去重时才允许重放。

**事实来源与适用边界**

[写归约的目标数据副作用](https://gitcode.com/cann/hcomm/blob/7039f58f0a918d11a691664b088345cf54323e0c/docs/zh/api_ref/comm_opdev/data_plane_api/cpu-cpu_ts-aicpu_ts/communication_operations/HcommWriteReduceOnThread.md)与[域恢复约束](https://gitcode.com/cann/hcomm/blob/7039f58f0a918d11a691664b088345cf54323e0c/docs/zh/api_ref/comm_mgr_c/HcclCommResume.md)。WriteReduce基线支持950PR/950DT、A3、A2，dtype支持按产品区分。归约重放可能重复改变目标是由副作用推导；不把所有max/min或普通写入一律当非幂等，须确认具体操作及并发条件。恢复接口为预留接口，不作为通用重试API示例。

**示例类型**：协议伪代码，仅表达状态和执行关系；辅助函数及符号不构成CANN API声明。

### 错误示例

```cpp
// ❌ 错误示例
// 协议示意：超时前原子归约可能已写入目标。
if (WaitResult(reduction) == TIMEOUT) Replay(reduction);
```

### 正确示例

```cpp
// ✅ 正确示例
// 协议示意：明确处理未知状态，由恢复协议决定是否重放。
if (WaitResult(reduction) == TIMEOUT) {
    RecordUnknownOutcome(reduction);
    RecoverAccordingToProtocol(comm);
}
```

### 注意事项

涉及API时，以目标CANN版本和产品的官方契约为准。协议示意中的辅助函数须映射到实际实现。仅有关键词命中或材料缺口时记录核验状态，缺陷判定须有具体违规路径和证据。

### 专属检视方法

先通过`ascendc-docs-search`核对目标CANN版本官方文档和目标分支实现，确认重试操作的副作用、幂等性及协议去重保证；记录版本、产品、接口及来源。资料不足时记录“核验未完成”，不据此产生缺陷；已有具体问题模式和证据时再按methodology阈值判定，低于70%为LOW、不判违规，70–79%为SUSPICIOUS，80%及以上为FAIL。协议示意辅助函数须映射到实际实现。

```bash
rg -n -i -C 4 'retry|replay|timeout|reduce|Write|Notify' <dir>
```

1. 展开每个重试回边，记录原操作、受影响的归约目标/远端数据/通知状态、结果确认及重放位置。
2. 核对原操作是否可能已产生副作用，沿实际恢复函数查找未执行证明、幂等保证或协议去重条件；对照目标恢复契约确认这些条件在当前路径成立。

**判定**：结果未知、操作非幂等且无未执行或去重证明时直接重放即违规。纯本地无副作用查询不按通信重放处理；恢复契约无法确认时标待核验。

---

## HCCL-15: 直接传输必须使用当前peer的有效映射

**严重级别**：高

### 问题描述

直接传输必须使用当前Endpoint、peer、方向和资源代次对应的有效映射。每个peer的实际访问必须落在其注册/导入窗口内。

**事实来源与适用边界**

[Endpoint内存注册及字节区域](https://gitcode.com/cann/hcomm/blob/7039f58f0a918d11a691664b088345cf54323e0c/docs/zh/api_ref/comm_opdev/control_plane_api/basic_resource_mgmt/HcommMemReg.md)、[远端内存导入](https://gitcode.com/cann/hcomm/blob/7039f58f0a918d11a691664b088345cf54323e0c/docs/zh/api_ref/comm_opdev/control_plane_api/basic_resource_mgmt/HcommMemImport.md)。固定版本上述接口列950PR/950DT支持；本条由Endpoint所属注册/导入区域与实际访问关系推导身份、方向和代次检查。映射权限、粒度、窗口寿命由实际后端确定，不推广固定2MB或RoCE key约束。

**示例类型**：协议伪代码，仅表达状态和执行关系；辅助函数及符号不构成CANN API声明。

### 错误示例

```cpp
// ❌ 错误示例
// 协议示意：沿用旧Endpoint的窗口，未核对新peer映射。
const auto remote = oldMapping[peer];
DirectWrite(newEndpoint, remote + offset, bytes);
```

### 正确示例

```cpp
// ✅ 正确示例
// 协议示意：校验实际后端映射，不套用固定粒度。
const auto mapping = CurrentPeerMapping(endpoint, peer, resourceEpoch);
if (!MappingAuthorizes(mapping, direction, offset, bytes)) {
    return PARAM_ERROR;
}
DirectWrite(endpoint, mapping.base + offset, bytes);
```

### 注意事项

涉及API时，以目标CANN版本和产品的官方契约为准。协议示意中的辅助函数须映射到实际实现。仅有关键词命中或材料缺口时记录核验状态，缺陷判定须有具体违规路径和证据。

### 专属检视方法

先通过`ascendc-docs-search`核对目标CANN版本官方文档和目标分支实现，确认Endpoint/peer/方向/代次对应的映射权限及注册范围；记录版本、产品、接口及来源。资料不足时记录“核验未完成”，不据此产生缺陷；已有具体问题模式和证据时再按methodology阈值判定，低于70%为LOW、不判违规，70–79%为SUSPICIOUS，80%及以上为FAIL。协议示意辅助函数须映射到实际实现。

```bash
rg -n -i -C 4 'Endpoint|peer|MemReg|MemImport|mapping|remoteAddr|offset|symmetric' <dir>
```

**判定**：对每次直接传输列出(endpoint, peer, direction, epoch, base, size, offset, bytes)；身份不匹配、权限不足或offset+bytes>size即违规。映射粒度按实际后端核对，不统一套用固定2MB或RoCE key约束。

---

## HCCL-16: scratch回退路径必须保留容量检查

**严重级别**：高

### 问题描述

直接访问优化只允许对不再访问scratch的路径解除容量限制。回退、模式切换或尾轮仍访问scratch时，必须保留相应容量检查，否则搬运可能超出scratch范围。

> **交叉引用**：通用索引边界检查复用 [ascendc-red-line.md](ascendc-red-line.md) RED-2，片上内存配对复用 [ascendc-kernel-rules.md](ascendc-kernel-rules.md) KERNEL-2；本条检查通信scratch回退路径的实际容量。

**事实来源与适用边界**

[对称路径与scratch容量分流](https://gitcode.com/cann/hccl/blob/b3a8fe96684c4cf736e052c60e7d04749431b374/src/ops/all_gather/algorithm/executor/ins_v2_all_gather_omnipipe_executor.cc#L560)在支持对称内存时调整loop上界，普通路径仍使用CCL scratch。适用于该executor及可达回退模板，产品随目标selector/模板支持范围；“仍访问scratch的分支保留容量检查”由该访问分流推导，不对所有对称模式保留旧门禁。

**示例类型**：协议伪代码，仅表达状态和执行关系；辅助函数及符号不构成CANN API声明。

### 错误示例

```cpp
// ❌ 错误示例
// 协议示意：未证明回退路径不用scratch。
if (symmetricSupported) RemoveScratchLimit();
if (!fastPathAvailable) RunScratchFallback(count);
```

### 正确示例

```cpp
// ✅ 正确示例
// 协议示意：按实际执行模板保留容量检查。
if (selectedPlan.accessesScratch && requiredBytes > scratchCapacity) {
    return NOT_SUPPORTED;
}
RunSelectedPlan(selectedPlan);
```

### 注意事项

涉及API时，以目标CANN版本和产品的官方契约为准。协议示意中的辅助函数须映射到实际实现。仅有关键词命中或材料缺口时记录核验状态，缺陷判定须有具体违规路径和证据。

### 专属检视方法

先通过`ascendc-docs-search`核对目标CANN版本官方文档和目标分支实现，确认所选执行模板的scratch访问及容量契约；记录版本、产品、接口及来源。资料不足时记录“核验未完成”，不据此产生缺陷；已有具体问题模式和证据时再按methodology阈值判定，低于70%为LOW、不判违规，70–79%为SUSPICIOUS，80%及以上为FAIL。协议示意辅助函数须映射到实际实现。

```bash
rg -n -i -C 4 'scratch|ccl.*buffer|symmetric|fallback|capacity|requiredBytes' <dir>
```

**判定**：分别展开快路径、回退和尾轮，记录scratch访问的最大结束位置及容量守卫；仍访问scratch但越界数据量可进入该路径即违规。完全直访且不依赖scratch的专用路径不要求旧容量门禁。

---

## HCCL-17: 通信图资源必须按真实任务参数规划

**严重级别**：高

### 问题描述

通信图的loop、CCL字节量和任务数必须覆盖实际任务需求。未知维度应采用框架约定的动态预留、运行时规划或已证明足量的保守上界；不得将未知维度当作静态1而缩小资源。

**事实来源与适用边界**

[图资源聚合与CalcTaskNum](https://gitcode.com/cann/hccl/blob/b3a8fe96684c4cf736e052c60e7d04749431b374/src/ops/interface_graph_mode/calc_resource_graph_mode.cc#L625)用数据量、类型、每轮上限和并行因子计算任务数。适用于该图模式及目标引擎支持路径；动态维度采用何种预留由框架契约确定。未知维度按1本身不直接判错，必须证明实际需求超过已申请或保守上界。

**示例类型**：协议伪代码，仅表达状态和执行关系；辅助函数及符号不构成CANN API声明。

### 错误示例

```cpp
// ❌ 错误示例
// 协议示意：未知shape被当成静态1规划通信资源。
const auto count = shapeUnknown ? 1 : actualCount;
PlanCommunicationResources(count);
```

### 正确示例

```cpp
// ✅ 正确示例
// 协议示意：动态路径按框架契约预留、运行时规划或使用足量保守上界。
if (shapeUnknown) {
    PlanDynamicResourcesByContract();
} else {
    PlanCommunicationResources(actualCount);
}
```

### 注意事项

涉及API时，以目标CANN版本和产品的官方契约为准。协议示意中的辅助函数须映射到实际实现。仅有关键词命中或材料缺口时记录核验状态，缺陷判定须有具体违规路径和证据。

### 专属检视方法

先通过`ascendc-docs-search`核对目标CANN版本官方文档和目标分支实现，确认图资源规划、动态维度预留及任务数量的框架契约；记录版本、产品、接口及来源。资料不足时记录“核验未完成”，不据此产生缺陷；已有具体问题模式和证据时再按methodology阈值判定，低于70%为LOW、不判违规，70–79%为SUSPICIOUS，80%及以上为FAIL。协议示意辅助函数须映射到实际实现。

```bash
rg -n -i -C 4 'calc.*res|plan.*res|UNKNOWN_DIM|shape|loop|ccl|tasknum' <dir>
```

1. 补读资源规划和消费函数，记录实际count、slice、loop、任务数及申请容量，核对参数单位。
2. 未知维度先核对框架动态预留、运行时规划或保守上界契约，再按合法任务范围重算最大需求，逐项比较所需与申请资源。

**判定**：实际需求超过申请资源即违规。未知维度按静态1规划时，须先核对框架契约及资源上界，仅对已证实不足的规划报告违规。已证明覆盖合法任务范围的动态预留或保守上界通过；需求上界或容量保证无法确认时标待核验。

---

## HCCL-18: ReduceScatterV动态计数必须保留未知首维

**严重级别**：高

### 问题描述

ReduceScatterV图推导中，输入维数已知且非零、动态计数确实可改变输出首维，且目标框架以UNKNOWN_DIM表达未知维度时，输出首维应保持未知，尾维按算子定义推导。不能仅因计数非const就忽略框架约束或已证明固定的维度关系。

> **交叉引用**：通用shape维度合法性检查复用 [ascendc-topk.md](ascendc-topk.md) 条例7。

**事实来源与适用边界**

[HcomReduceScatterVInferShapeV2](https://gitcode.com/cann/hccl/blob/b3a8fe96684c4cf736e052c60e7d04749431b374/src/ops/reduce_scatter_v/op_graph/reduce_scatter_v_proto.cc#L23)展示常量路径首维由recvCount/otherDims决定，而引用快照的非常量路径仅复制输入并打印unknown日志。只有已证明动态计数可改变首维、rank已知且非零、目标推断框架支持UNKNOWN_DIM时，才能据该计数依赖要求未知首维；这是检查判据的推导，不声称快照已实现修复。零维、未知rank或框架另有动态Shape表达时按对应契约。

**示例类型**：协议伪代码，仅表达状态和执行关系；辅助函数及符号不构成CANN API声明。

### 错误示例

```cpp
// ❌ 错误示例
// 输入维数已知且非零，动态计数可改变首维，框架用UNKNOWN_DIM表示未知。
*outputShape = *inputShape;
return GRAPH_SUCCESS; // 把输入首维误当作确定的输出首维。
```

### 正确示例

```cpp
// ✅ 正确示例
// 输入维数已知且非零，UNKNOWN_DIM使用本框架定义。
*outputShape = *inputShape;
outputShape->SetDim(0, UNKNOWN_DIM);
return GRAPH_SUCCESS;
```

### 注意事项

涉及API时，以目标CANN版本和产品的官方契约为准。协议示意中的辅助函数须映射到实际实现。仅有关键词命中或材料缺口时记录核验状态，缺陷判定须有具体违规路径和证据。

### 专属检视方法

先通过`ascendc-docs-search`核对目标CANN版本官方文档和目标分支实现，确认ReduceScatterV计数、动态Shape和推断框架的未知维度表示；记录版本、产品、接口及来源。资料不足时记录“核验未完成”，不据此产生缺陷；已有具体问题模式和证据时再按methodology阈值判定，低于70%为LOW、不判违规，70–79%为SUSPICIOUS，80%及以上为FAIL。协议示意辅助函数须映射到实际实现。

```bash
rg -n -i -C 4 'ReduceScatterV|recvCount|sendCounts|const|SetDim|UNKNOWN_DIM|outputShape' <dir>
```

**判定**：先证明动态计数可改变首维，且框架按UNKNOWN_DIM表达该未知维度，再定位非const分支中的输出shape赋值和SetDim(0)。输入shape={8,4}且尾维按算子定义保持不变时，输出应为{UNKNOWN_DIM,4}；无依据固定首维8或改动尾维4才构成问题模式。常量计数、未知rank、零维输入及已证明固定的维度关系不套用该判据。

---

## HCCL-19: 未启用引擎跳过时不得清空聚合资源

**严重级别**：高

### 问题描述

入口明确约定aivCoreLimit=0为成功skip时，skip不得修改其他引擎已聚合的资源，否则会丢失其他引擎所需资源。非法参数仍须失败。

> **交叉引用**：返回值校验复用 [ascendc-topk.md](ascendc-topk.md) 条例1。

**事实来源与适用边界**

[聚合顺序与HcclCalcAivResOffline](https://gitcode.com/cann/hccl/blob/b3a8fe96684c4cf736e052c60e7d04749431b374/src/ops/interface_graph_mode/calc_resource_graph_mode.cc#L575)显示AICPU先聚合、AIV后合并，并取各资源max；但引用版本aivCoreLimit=0返回HCCL_E_PARA。仅在被检入口另有明确“0为成功skip”契约时启用本条的skip判据；本条不把该快照说成支持成功skip，也不将合法的参数失败改为成功。

**示例类型**：协议伪代码，仅表达状态和执行关系；辅助函数及符号不构成CANN API声明。

### 错误示例

```cpp
// ❌ 错误示例
// 协议示意：本入口约定0为成功skip。
if (aivCoreLimit == 0) {
    aggregate = EmptyResources(); // 覆盖已聚合的AICPU资源。
    return SUCCESS;
}
```

### 正确示例

```cpp
// ✅ 正确示例
// 协议示意：非法参数仍失败，合法skip不改已有结果。
if (!InputsValid()) {
    return PARAM_ERROR;
}
if (aivCoreLimit == 0) {
    return SUCCESS;
}
MergeRequiredResources(aggregate, aivResources);
```

### 注意事项

涉及API时，以目标CANN版本和产品的官方契约为准。协议示意中的辅助函数须映射到实际实现。仅有关键词命中或材料缺口时记录核验状态，缺陷判定须有具体违规路径和证据。

### 专属检视方法

先通过`ascendc-docs-search`核对目标CANN版本官方文档和目标分支实现，确认引擎跳过开关的默认行为及资源聚合所有权；记录版本、产品、接口及来源。资料不足时记录“核验未完成”，不据此产生缺陷；已有具体问题模式和证据时再按methodology阈值判定，低于70%为LOW、不判违规，70–79%为SUSPICIOUS，80%及以上为FAIL。协议示意辅助函数须映射到实际实现。

```bash
rg -n -i -C 4 'aivCoreLimit|aggregate|resources|memset|clear|Merge' <dir>
```

**判定**：定位aivCoreLimit==0分支，以已有AICPU资源为非零输入，逐字段对照返回前后的聚合结果；skip清零或减少已有资源即违规。0表示非法参数的入口不启用本条。

---

## HCCL-20: 新增通信TilingKey必须有可达实现

**严重级别**：高

### 问题描述

新增通信TilingKey必须贯通Host选择、实例注册及对应Kernel行为。选择到未注册实例或不能实现所承诺模式的分支即违规。

> **交叉引用**：模板宏及注册约定复用 [ascendc-kernel-rules.md](ascendc-kernel-rules.md) KERNEL-6/7，不得引入其禁止的Kernel TILING_KEY_IS。

**事实来源与适用边界**

[AIV模式、类型与kernel实例注册表](https://gitcode.com/cann/hccl/blob/b3a8fe96684c4cf736e052c60e7d04749431b374/src/ops/op_common/algorithm/template/aiv/aiv_kernel_def.h)提供实例选择所依赖的dtype、kernel名及参数形态；模板约定参见[ascendc-kernel-rules.md](ascendc-kernel-rules.md) KERNEL-6/7。Host选择必须有实际消费者是据注册/分派关系推导的检查，不声称所有通信实现使用同一TilingKey协议；产品按实际binary和架构分支，等价共享实现和编译期特化合法。

**示例类型**：协议伪代码，仅表达状态和执行关系；辅助函数及符号不构成CANN API声明。

### 错误示例

```cpp
// ❌ 错误示例
// 协议示意：Host承诺两种通信模式，注册表只有旧实例。
const auto key = mode == NEW_MODE ? newKey : oldKey;
LaunchRegisteredKernel(key);
```

### 正确示例

```cpp
// ✅ 正确示例
// 协议示意：每个支持组合均能到达对应实现或等价特化。
const auto key = BuildSupportedKey(mode);
if (!HasReachableImplementation(key)) {
    return NOT_SUPPORTED;
}
LaunchRegisteredKernel(key);
```

### 注意事项

涉及API时，以目标CANN版本和产品的官方契约为准。协议示意中的辅助函数须映射到实际实现。仅有关键词命中或材料缺口时记录核验状态，缺陷判定须有具体违规路径和证据。

### 专属检视方法

先通过`ascendc-docs-search`核对目标CANN版本官方文档和目标分支实现，确认TilingKey注册、Host生成与Kernel派发的目标版本约定；记录版本、产品、接口及来源。资料不足时记录“核验未完成”，不据此产生缺陷；已有具体问题模式和证据时再按methodology阈值判定，低于70%为LOW、不判违规，70–79%为SUSPICIOUS，80%及以上为FAIL。协议示意辅助函数须映射到实际实现。

```bash
rg -n -i -C 4 'TilingKey|TILING_KEY|ASCENDC_TPL|REGISTER.*TILING|mode|select' <dir>
```

**判定**：逐新增key值列出“Host赋值行 → 注册实例行 → 编译门禁 → Kernel消费分支”；任一支持组合缺少可达实现或落入错误模式即违规。等价共享实现、编译期特化及固定0UL占位不要求运行时分支。

---

## HCCL-21: 通信算法选择必须先过滤能力约束

**严重级别**：高

### 问题描述

正常、强制和回退选路只能选择满足产品、拓扑、dtype、引擎及buffer约束的候选。成本比较不得重新启用不支持的算法。

> **交叉引用**：MC²具体硬件门禁复用 [MC2-7.3](mc2-resources-errors.md#mc2-7-3)。

**事实来源与适用边界**

[算法选择和能力筛选入口](https://gitcode.com/cann/hccl/blob/b3a8fe96684c4cf736e052c60e7d04749431b374/src/ops/op_common/selector/auto_selector_base.cc)。仅检查被检selector的实际能力过滤及最终分派，产品、拓扑、dtype和引擎约束来自该候选的注册/支持条件。强制配置和回退不得恢复已排除能力是从“被选算法必须可执行”推导的要求；不能把某个成本负值当成所有selector的通用约定。

**示例类型**：协议伪代码，仅表达状态和执行关系；辅助函数及符号不构成CANN API声明。

### 错误示例

```cpp
// ❌ 错误示例
// 协议示意：不可执行候选被成本或强制配置重新选中。
const auto candidate = Cheapest(allCandidates);
RunTemplate(candidate);
```

### 正确示例

```cpp
// ✅ 正确示例
// 协议示意：正常、强制和回退路径共用能力约束。
const auto supported = FilterByActualCapabilities(allCandidates, params);
if (supported.empty()) {
    return NOT_SUPPORTED;
}
RunTemplate(Cheapest(supported));
```

### 注意事项

涉及API时，以目标CANN版本和产品的官方契约为准。协议示意中的辅助函数须映射到实际实现。仅有关键词命中或材料缺口时记录核验状态，缺陷判定须有具体违规路径和证据。

### 专属检视方法

先通过`ascendc-docs-search`核对目标CANN版本官方文档和目标分支实现，确认目标产品、引擎、协议及数据类型的算法支持矩阵；记录版本、产品、接口及来源。资料不足时记录“核验未完成”，不据此产生缺陷；已有具体问题模式和证据时再按methodology阈值判定，低于70%为LOW、不判违规，70–79%为SUSPICIOUS，80%及以上为FAIL。协议示意辅助函数须映射到实际实现。

```bash
rg -n -i -C 4 'select|cost|support|capability|force|fallback|NOT_SUPPORTED' <dir>
```

**判定**：分别定位正常成本选择、强制覆盖和失败回退的最终派发点，逐项核对候选能力条件；任一路径能派发已判定不支持的候选即违规。负cost等过滤标记必须在覆盖、回退后仍有效。

---

## HCCL-22: AlltoAllV资源去重必须保留通道身份

**严重级别**：高

### 问题描述

AlltoAllV只能合并同一实际channel的重复资源。不同方向或链路的channel不得仅按peer混并，否则条目覆盖可能遗漏后续传输所需资源；合并必须保留必要数据条目和控制边。

**事实来源与适用边界**

[Endpoint、引擎和channel描述与返回句柄](https://gitcode.com/cann/hcomm/blob/7039f58f0a918d11a691664b088345cf54323e0c/docs/zh/api_ref/comm_opdev/control_plane_api/basic_resource_mgmt/HcommChannelCreate.md)及[AlltoAllV执行分派入口](https://gitcode.com/cann/hccl/blob/b3a8fe96684c4cf736e052c60e7d04749431b374/src/ops/all_to_all_v/all_to_all_v.cc#L730)提供通道和使用者的身份关系。以950PR/950DT HCOMM显式channel为实例，其他后端按其描述和句柄判等。去重不得丢失不同实际通道及控制边是由资源使用关系推导，不声称引用入口已实现某个固定dedup key；同一实际通道的重复申请可以合并。

**示例类型**：协议伪代码，仅表达状态和执行关系；辅助函数及符号不构成CANN API声明。

### 错误示例

```cpp
// ❌ 错误示例
// 协议示意：同peer存在两个不同方向或链路的channel。
resources[peer] = channel; // 后条目覆盖前条目。
```

### 正确示例

```cpp
// ✅ 正确示例
// 协议示意：由实际通道身份判断资源是否相同。
const auto key = ActualChannelIdentity(channel, direction, link);
resources[key].KeepRequiredDataAndControlEdges(item);
```

### 注意事项

涉及API时，以目标CANN版本和产品的官方契约为准。协议示意中的辅助函数须映射到实际实现。仅有关键词命中或材料缺口时记录核验状态，缺陷判定须有具体违规路径和证据。

### 专属检视方法

先通过`ascendc-docs-search`核对目标CANN版本官方文档和目标分支实现，确认实际channel身份、资源去重及必要控制边的契约；记录版本、产品、接口及来源。资料不足时记录“核验未完成”，不据此产生缺陷；已有具体问题模式和证据时再按methodology阈值判定，低于70%为LOW、不判违规，70–79%为SUSPICIOUS，80%及以上为FAIL。协议示意辅助函数须映射到实际实现。

```bash
rg -n -i -C 4 'AlltoAllv|dedup|unique|resources|channel|peer|direction|link' <dir>
```

**判定**：记录每次map插入/去重的key和实际channel，代入“同peer、不同方向或链路”的两条资源；第二条覆盖第一条、必要数据或控制边消失即违规。同一实际channel的重复申请允许合并。
