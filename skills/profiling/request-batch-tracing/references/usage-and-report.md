# 用户说明：要接入什么、报告怎么看

这份说明面向第一次使用的人。先打开 [完整七页HTML教学案例](../assets/full_report.html)，按“完整案例阅读顺序”操作；再用 [轻量交互HTML案例](../assets/reading_example.html) 对照通用工具的实际输出。插桩流程见 [SKILL.md](../SKILL.md) 和 [框架适配说明](adapters.md)。

**两个案例全部是合成metadata，时间／性能也是教学数值，不是模型实测或性能基线。** 完整案例展示队列、KV等待、客户端性能、批次、请求和DP的整个阅读链；只附一个独立HTML，不复制旧部署源码／完整渲染器／真实大数据。通用核心仍保持轻量。

## 1. 这个Skill具体要实现什么

目标是建立“本次请求 → 参与的batch → 实际token范围 → CPU执行窗口 → 可选DP轮次／设备事件”的可检查联系。模型计算、路由、调度策略不在本Skill内实现或改动。

```text
原调度器产生本次请求/token分配
  → 薄适配：取ID、prompt长度、token起点、实际scheduled tokens
  → 记录器包住原执行边界，写JSONL
  → 可选：已有DP同步、设备elapsed、生命周期事件
  → 离线校验、生成analysis.json和report.html
  → 点击批次／请求，核对范围、欠填充和负载分配
```

需要接入的最小内容只有两处：

1. 初始化记录器，提供统一run_id、输出目录、逻辑dp_rank和是否TP代表卡。
2. 在**唯一实际执行边界**前快照当次请求metadata，用`trace.batch`包原调用。

可选能力按场景增加，不为凑完整度强制实现：

| 可选打点 | 插入哪里 | 没有时怎么办 |
| --- | --- | --- |
| DP轮次 | 现有shape／wave同步完成后，所有active/idle DP调用sync | 只看累计分配，不声称同轮均衡。 |
| 设备间隔 | 现有GPU/NPU计时事件完成回调，把真实elapsed传给device | 只看CPU，设备栏显示未采；不填假值。 |
| 生命周期 | proxy／scheduler的真实received/enqueued/wait_kv/kv_ready/scheduled/finished等位置 | 请求区仍可看token和batch，缺失等待区间不补造。 |

不包含：自动部署模型、重写scheduler、TP通信／算子优化、自动推断TTFT数组、完整物理队列快照。需要这些时用目标框架的插件，不把模型专属逻辑放进通用核心。

## 2. 最小接入例子

以下变量由应用提供，不是可以脱离模型直接执行的推理示例：

```python
from runtime import Trace

trace = Trace(trace_dir, run_id=run_id, dp_rank=dp_rank,
              representative=(tp_rank == 0))
rows = [dict(request_id=request_id, prompt_tokens=prompt_length,
             token_start=current_computed, scheduled_tokens=actual_scheduled)]
with trace.batch(rows, phase="formal") as batch_id:
    output = existing_execute(...)
# 自己已有的设备回调完成后，正常关闭记录器。
trace.close()
```

- `current_computed`取**本次调度元数据**，不能是上一轮缓存的值。
- `actual_scheduled`不是budget／padding。`token_end=start+scheduled`。
- Prefill计算量是本轮token范围与prompt范围的交集；Decode可以超出prompt末端。
- 不传prompt正文、token IDs或生成文本；run_id和phase由实验控制端明确。
- 每个DP内只选TP0记录逻辑请求，不能把同一batch复制TP倍数。
- 打点代码改动后的安装和重启遵循自己的环境；本Skill不会自动启动。

## 3. 从日志生成自己的HTML

在Skill目录运行CPU测试，然后读已有日志，输出到新目录：

```bash
python -B scripts/test_report.py -v
python -B scripts/report.py \
  --input /本次trace目录 --run-id 本次统一ID --phase formal \
  --dp-size 2 --budget 4 --output /新的报告目录
```

这里`dp-size=2、budget=4`只是命令示意，要改成自己的实际参数；不能把案例的小预算带入真实模型。

生成两个文件：
- `report.html`：浏览器直接打开，离线、无需服务／CDN。
- `analysis.json`：数值、选区范围、校验告警和逐request/batch/round证据。

不传budget就不算填充率；不传dp-size就不假定完整DP拓扑。完整Prefill窗口才加`--strict-prefill`，需要设备全覆盖才加`--require-device`。旧项目日志导入参数见SKILL.md；现成HTML不能替代原事件做重绘。

## 3.1 打点数据有哪些：先分清输入、原始事件、派生统计

**基础必需的是请求范围和批次执行边界；DP同步、设备和生命周期按需启用。** 客户端性能和模型配置是外部证据，不是记录器自己测出来的。`report.py`输出的`analysis.json`主要有validation、scope、stats、chunks、requests、dp_totals、rounds。

### A. 公共身份与时间：把同一实验的数据对上

所有轻量记录器事件带下列字段。不会采集prompt正文、token IDs、输出文本或密钥。

| 字段 | 来自哪里／单位 | 作用与注意 |
| --- | --- | --- |
| schema | 固定batch-trace-light/1 | 区分数据协议；不能把不兼容旧字段强套新含义。 |
| run_id | 实验控制端统一传入 | 隔离不同测试，所有进程统一；不是每个rank各生成一个。 |
| phase | 调用时显式指定formal/warmup等 | 排除预热／选择窗口，不根据文件mtime倒推。 |
| host_id | 主机时钟身份 | 各host独立时间轴；容器/进程名不等于已对齐的时钟。 |
| dp_rank | 逻辑DP编号，从0开始 | 区分独立DP引擎；API数、world rank、TP rank都不能直接替代。 |
| pid、session | 进程ID及该recorder实例身份 | 避免重启后的chunk_id碰撞；一个DP只保留一个代表worker session。 |
| component | worker/proxy/prefill/decode等 | 区分哪个边界记录的事件，不把scheduler与设备混算。 |
| event | chunk_start/end、dp_sync、forward_device或生命周期名 | 确定处理方式。 |
| time_ns | Unix墙钟纳秒 | 同host事件展示；不能跨机直接相加。 |
| monotonic_ns | 本进程单调纳秒 | 可用于适配器验证同进程顺序；轻量report不自动据此重建全链路。 |

批次配对按`(host_id, session, chunk_id)`。文件名中的DP/PID是辅助定位，不能用文件顺序配对。兼容的旧版协议导入时用pid/rank构造legacy session，并强制用户声明host／request prefix；没有run/phase证据就明确标为限定导入。

### B. 每请求token范围：解释“到底算了多少”

一次batch的`requests`数组只保存当次参与请求；这些不是生成器抽样片段，而是实际执行分配。

| 字段 | 类型／单位 | 作用 |
| --- | --- | --- |
| request_id | 非空字符串 | 同请求跨batch、proxy、scheduler、性能结果的关联键。 |
| prompt_tokens | 非负整数，token | 本请求完整prompt长度，不是本轮Q。 |
| token_start | 非负整数，token位置 | 本轮computed起点，取当前调度快照，不能用上轮滞后状态。 |
| scheduled_tokens | 正整数，token | 本轮实际分配，不是padding、budget或TP分片形状。0token请求不记实batch成员。 |
| token_end | start+scheduled，半开区间末端 | 检查连续性／缺口／重算；Decode可超prompt末端。 |
| prefill_tokens | min(scheduled,max(0,prompt−start)) | 实际Prefill计算量；含重算，不等于去重未命中输入。 |
| admission | new/continuing/resumed/unknown，可选 | 帮助检查首次入批、继续和恢复；缺证据不自动猜resumed。 |
| stage | prefill/decode/mixed，自动按范围得出 | 区分当前行属于哪类计算，不将Decode当Prefill。 |

例：prompt=18、start=10、scheduled=4得到`[10,14)`、Prefill=4；prompt=10、start=8、scheduled=4得到`[8,12)`、Prefill=2、Decode=2。

分析端累计每request的members、tokens/prefill/decode，标记range_holes与recompute。范围重叠是重算线索，缺口在部分窗口可能正常；只在明确完整Prefill时加strict检查。

### C. 批次CPU边界：知道何时提交了哪些成员

`chunk_start`在原execute边界前、`chunk_end`在正常／异常退出时写出；start/end保存相同请求快照。

| 字段 | 作用 |
| --- | --- |
| chunk_id | 当前recorder递增批次编号，不能当全局DP轮次。 |
| start_time_ns / end_time_ns | CPU执行边界墙钟起止；画相对CPU时间轴。 |
| duration_ms | perf_counter_ns测得的CPU调用窗口；不逐batch设备同步。 |
| num_requests / total_scheduled_tokens | 校验成员数量和token求和，拒绝半批过滤后的假计时。 |
| status / error_type | 成功或异常类型；异常仍抛出，不能将失败算正常batch。 |
| sync_id | 可选既有DP wave身份，在chunk_end关联；不是本地chunk_id。 |

用途：找未满批／长CPU窗口／跨batch请求；限制：**CPU窗口不是纯Scheduler.schedule时间，也不是所有GPU/NPU kernel耗时。** 成员子条共享batch窗口，不能均分为各请求的独立耗时。

### D. DP同步：同一轮比较，而不是只比较总量

`dp_sync`含`sync_id`和`counts`数组，长度是DP数、顺序是逻辑DP编号。只在**原来已有的**shape/wave完成后记录，active和idle rank都要参与。

用途：验证各DP同轮身份、counts相同、active batch的scheduled与counts一致；通过后生成rounds中的Q与prompt暴露／balance。空rank即使有协议dummy count，正式Q仍为0。没有peer就告警而不造轮次。

典型误读：各DP本地第5个chunk不是同一个sync；累计Q均衡也不保证轮间同时均衡；Q平衡不代表EP专家负载或设备利用率。

### E. 设备计时：外部提供真实elapsed，不由CPU猜

`forward_device`含`chunk_id`、`device_duration_ms`、`timing_scope`。计时插件在目标stream前后记录设备事件，原异步回收完成后传入，不在热路径加synchronize。

用途：给选中batch补充指定设备边界时长；必须说明包括target forward、哪些joined侧流／等待。每DP只采TP0代表卡，不是假定全TP均值。轻量report默认允许缺失，`--require-device`才要求每batch都有有效elapsed；多个边界不能混到同一个forward_device。

### F. 生命周期：解释在哪个逻辑阶段等待

每条包含公共身份、request_id和事件名，按真实proxy／scheduler分支插入。

| 事件 | 插入点／作用 | 成对分析条件 |
| --- | --- | --- |
| received | proxy handler接收到请求 | 要区分处理入口与body解析结束；不是客户端发出时刻。 |
| enqueued | 进入P/D调度队列 | 和scheduled可分析逻辑等待；包含KV等待时要另拆。 |
| wait_kv / kv_ready | 真实Connector未就绪／就绪 | 完整同component事件对才能解释KV等待。 |
| scheduled | 实际被调度成功 | 不在每次候选遍历就写；running为逻辑驻留。 |
| preempted | 抢占／恢复前的真实状态转移 | 重排队／resume按段读，不能将全部间隔当连续运行。 |
| finished | 逻辑请求结束 | 不等于客户端收到最后一个字节。 |
| route_prefill_only | proxy真实选择P-only分支 | D未参与的证明，不能凭output=1或D READY猜。 |
| prefill/decode_dispatch、prefill_response等 | 已有框架可按需记录的分发/返回边界 | 只解释确实记录的边界，不自动把间隔叫网络传输。 |

**轻量生成器只展示原始生命周期事件，不自动生成完整队列快照／等待累计。** 完整七页教学HTML演示的是可选增强渲染器在事件充分时能得到的逻辑状态分析；两者能力不能混淆。多机不校准时钟不能拼全链路，P/D可重叠，不能相加为TTFT。

### G. 外部性能与配置：不是记录器的测量字段

- 客户端performance：completed/failed、request_ids、input_lens、ttfts、latencies、duration、throughput等，单位／数组顺序由客户端协议规定。完整案例中ttfts/latencies原单位为秒，展示转ms。
- 实验配置：TP/DP/EP/CP、budget、长请求阈值、partial/max-num-seqs、seed/N/并发、cache策略及数据指纹。应从该run的真实配置读取，不用今天编辑过的值。
- budget由当前轻量CLI显式传入，不在trace中自动采集；未提供就不算fill。
- 完整HTML里的逐请求TTFT需要ID和input_lens完整关联，不能猜数组。**轻量report.py不读取performance JSON、不推断TTFT、不反算吞吐。**

### H. 派生指标：怎么从原始数据得到，不能代表什么

| 指标 | 计算方式 | 不等于 |
| --- | --- | --- |
| fill / mean_fill | batch scheduled/B；Σscheduled/(batch数×B) | 硬件利用率。 |
| prompt_exposure | Σ该batch成员prompt；跨batch重复累计 | 去重输入tokens、实际HBM流量、cache占用。 |
| balance | Σ各DP的x/(D×max x)，全0时None | 吞吐加速／性能损失比例。 |
| q_balance | x为Prefill Q，区分累计与已验证同轮 | TP/EP负载平衡。 |
| remaining Q（完整案例增强项） | 后验实际Prefill计算−CPU已提交Q | 实时scheduler估计／设备尚未完成Q。 |
| queue/KV/running（完整案例增强项） | 完整生命周期按状态转移分段 | 原内部waiting/deferred物理队列或NPU busy。 |
| causal_qk_pairs（历史增强协议） | count×(2start+count+1)/2，工作量代理 | SFA真实TopK FLOPs/访存；通用轻量协议不要求此字段。 |

最小数据可只启用A/B/C；只有需要跨DP分析才启用D，设备差异才启用E，排队归因才启用F。G/H始终注明来源和计算口径，避免为了“完整”给所有模型增加不必要依赖。

## 4. 跟着轻量案例读一遍

打开 [reading_example.html](../assets/reading_example.html)。这个例子是2个DP、预算4、3条请求、5个batch、3轮既有DP同步；请求名都是`sample-*`，页面顶部明确合成标记。

### 第一步：读顶部“范围与校验”

应看到requests=3、chunks=5、device_chunks=5、tokens=16、prefill=16、mean_fill=0.8、q_balance=0.8、verified_dp_rounds=3。

passed仅表示合成输入满足所选结构／范围合同，不证明模型数值或性能正确。所有device值都注明合成scope；真实报告没有设备事件就应该缺失，不能仿照案例手填。

### 第二步：看未满batch，而不是先猜scheduler问题

勾选“仅未满批”，应只剩两个scheduled=2、fill=50%的batch。点击表行或时间轴条形，成员区分别显示：

- `sample-b`：prompt=6，最后一轮范围`[4,6)`，只剩2个token，是该成员的收尾。
- `sample-c`：prompt=100，范围`[98,100)`，历史很长但本次只算2个token。

可得出“当前batch成员本次Q不足预算”；**不能**得出“当时没有其他可合并请求”或“scheduler有bug”，因为案例没有候选skip／active限额等证据。

### 第三步：从成员点击request，核对跨batch范围

点`sample-a`，请求区应有两个参与batch，范围`[10,14)`、`[14,18)`；prompt=18、实际Prefill=8、hole=false、recompute=false。说明这次从位置10开始计算，而不是把18个输入token都重算一遍。

再点击参与batch行返回成员；过滤框输入完整`sample-a`，批次表只显示该请求参与的两批。清空过滤恢复全量。表格每页20批，案例只有5批所以不会翻出第二页。

### 第四步：看生命周期，区分已记录事实和缺失推测

`sample-a`有enqueued、wait_kv、kv_ready、scheduled、finished。案例中wait_kv在−0.008秒、kv_ready在−0.004秒；在“同host、同component、事件完整且定义一致”的教学前提下，这一段是4ms。负相对秒只是它在首个CPUbatch前发生，不是错误。

页面展示原事件，不自动算完整queue／端到端。P/D可能重叠、CPUspan和设备elapsed边界不同，不能相加；也不能把没有记录的D阶段当0ms。

### 第五步：累计分配和当轮分配分开看

DP累计Q为`[10,6]`，balance=`16/(2×10)=80%`。三个已验收同步轮如下：

| 同步轮 | 本轮Q各DP | Q balance | prompt暴露各DP | prompt balance |
| --- | --- | --- | --- | --- |
| 1 | 4 / 4 | 100% | 18 / 6 | 66.7% |
| 2 | 4 / 2 | 75% | 18 / 6 | 66.7% |
| 3 | 2 / 0 | 50% | 100 / 0 | 50% |

第一轮Q完全均匀但prompt暴露不均：可以列为“历史长度相关工作量可能不同”的检查线索，不能直接证明某个KV算子耗时差异。第三轮DP1没有正式请求，Q=0；它仍需有既有同步peer，不能凭本地batch序号猜。

**80% balance和80%平均fill都不是硬件利用率，也不是20%性能损失。** prompt暴露跨batch会重复计算，不是去重输入、KV传输量或cache占用。

## 4.1 完整七页HTML：建议按这个顺序读

打开 [full_report.html](../assets/full_report.html)。它与轻量例子使用相同小型负载：`example-0/1/2`分别对应`sample-a/b/c`，额外提供完整proxy/P生命周期、显式P-only路由和合成客户端性能。全部CPU、设备、客户端时间都为教学数值。

**这是完整增强报告的阅读案例，不是轻量report.py新增了七页功能。** 本包只保存生成好的独立HTML，未携带模型专属完整渲染器／部署代码。想让自己的报告也具备七页增强，应按需扩展适配层或使用现有完整工具；通用核心不会凭缺失数据自动补全。

| 页面 | 怎么操作 | 要观察什么 |
| --- | --- | --- |
| 1 总览 | 检查范围、覆盖和最长chunk | 3请求、5chunk、5设备事件、3满批、80%平均fill；passed不是模型验证。 |
| 2 Chunk timeline | 点击CPU条形／批次，读取成员；从成员跳请求 | `[10,14)`和`[14,18)`是同一请求分两批执行，不是独立请求。 |
| 3 请求追踪 | 搜索example-0；查看token范围和关联batch | prompt=18、实际Prefill=8、两批、连续；TTFT/E2EL来自合成客户端而非CPU相加。 |
| 4 Chunk分析 | 对比tokens→耗时、批次数随时间 | 2token收尾与4token满批分开；散点相关不能证明效率/算子归因。 |
| 5 分布与明细 | 查输入长度、实际计算长度和TTFT；选个体回查 | example-2的prompt=100，但本次Q=2，长prompt不代表应当满批。 |
| 6 DP域内均衡 | 先累计，再选sync1/2/3，切Q/prompt指标 | 累计Q=[10,6]、balance=80%；sync1的Q100%但prompt66.7%。 |
| 7 排队与请求链路 | 全景选时刻／区间、筛未满、选batch/成员，2/3/7双向跳转 | 找请求在哪段等待，检查CPU提交前状态和remaining Q；下方逐请求默认20条分页。 |

### 一个完整分析练习：example-0为什么在首batch前等待

1. 第7页过滤`example-0`，查看事件表和阶段条形。proxy收到−12ms，P入队−10ms；等待KV−8→−4ms，实际scheduled−3ms，P结束23ms，proxy结束25ms。
2. P逻辑队列等待分为−10→−8和−4→−3，两段合计**3ms**；KV等待**4ms**；逻辑running从−3到23，**26ms**。
3. P内总墙钟=3+4+26=33ms，成立是因为本例同一P角色的阶段完整、不重叠。proxy总墙钟37ms包含前后段，不再把P的33ms加一遍。
4. 第2/3页看CPU实际两次batch窗口：0→1ms和20→22ms，合计**3ms**。因此P逻辑running26ms不等于CPU执行3ms，也不是设备kernel总时长。
5. 合成客户端TTFT=36ms、E2EL=38ms；它们由显式performance映射得出，不能用P/proxy/CPU相加“算出”同样数值。D在本例明确P-only，显示不参与，而不是填0稀释D均值。

### 另一个练习：未满batch是否就是调度问题

第7页只看未满，选example-1的`[4,6)`和example-2的`[98,100)`，两批都只调度2token／预算4。成员确实收尾，但页面中的逻辑等待状态不等于原Scheduler候选可合并集合；缺skip/预算/active/KV子队列证据，不能认定存在可用请求却未填满。

全景的remaining Q是在CPU提交时扣除后验实际Q，不是设备已完成量。时间轴负值只是请求在正式首CPUbatch前已到达。当前完整案例只有3条请求，分页只有一页；缩放上方全景不会改变下方每页请求自动适配。

### 两种HTML各自用来做什么

- **轻量HTML**：由包内`report.py`直接生成，默认批次／请求／DP三部分，按需缺设备或生命周期。适合跨模型最小接入。
- **完整七页教学HTML**：解释数据充分时怎么沿队列、KV、客户端、请求和DP做分析，含增强统计；只能在原事件／性能／配置满足契约时迁移同样能力。

不能把完整案例里有字段理解为自己的模型已经采到了；应先按3.1节逐类核对来源和缺失项。

## 5. 写分析结论时只需要这些

```text
范围：run/phase、DP/TP、实际预算、请求数与覆盖。
事实：哪条request、哪个batch/round、token范围、fill或已记录等待事件。
解释：收尾/历史暴露/同步偏斜等候选原因。
限制：缺哪些skip、设备profile、性能或时钟证据。
位置：report.html、analysis.json和原trace。
```

本案例可以练习页面和分析口径，不用于A/B收益、模型正确性或真机性能结论。Skill保留轻量核心；模型、框架、部署差异只通过小适配层处理。
