# 适配只做薄钩子，不携带模型源码

## 普通执行循环

最小输入协议每请求4个字段：

```python
rows = [dict(request_id="req-001", prompt_tokens=4096,
             token_start=3072, scheduled_tokens=512)]
```

`prompt_tokens`是本请求完整prompt长度；`token_start`是本次已computed起点；`scheduled_tokens`是本次实际分配，不是padding／max budget。记录器算end和prefill交集；admission可选。不同phase（warmup/formal/steady/decode）由控制端显式传入，不能混阶段后再凭文件mtime猜。

```python
from runtime import Trace
t = Trace(log_dir, run_id=run_id, dp_rank=rank,
          representative=(tp_rank == 0), host_id=clock_host)
with t.batch(rows, phase=phase) as batch_id:
    result = existing_execute(rows)
# 本次无设备计时，就不调用device。正常结束后close。
t.close()
```

`directory=None`或`representative=False`关闭；不记录正文／token IDs／输出。记录器无设备import、后台线程、collective、网络、安装／启动行为。同步调用用上下文；异步函数需让context保持到原执行await返回，不能把“创建task”时间误叫执行完成。

## vLLM MRv1示意（按当前源码核查签名）

- worker进入runner.execute_model之前快照SchedulerOutput。new用new.num_computed_tokens；cached/resumed用当次scheduled_cached_reqs.num_computed_tokens，不用runner上一次computed。
- prompt长度new可取prompt_token_ids长度或prompt_embeds.shape[0]，cached取当前请求num_prompt_tokens。只保存长度。
- TP代表卡用get_tp_group().rank_in_group判断，不用world rank==0替所有DP。dp_rank必须是逻辑全局DP身份，API数量不是DP数。
- worker只包唯一实际执行边界；不要同时在runner/worker各包一次。target模型forward设备事件另外薄钩子。

```python
new = {r.req_id: r for r in scheduler_output.scheduled_new_reqs}
cached = scheduler_output.scheduled_cached_reqs
starts = dict(zip(cached.req_ids, cached.num_computed_tokens))
rows = []
for rid, count in scheduler_output.num_scheduled_tokens.items():
    if not count:
        continue
    if rid in new:
        r = new[rid]
        prompt = len(r.prompt_token_ids) if r.prompt_token_ids is not None else r.prompt_embeds.shape[0]
        start = r.num_computed_tokens
    else:
        prompt = runner.requests[rid].num_prompt_tokens
        start = starts[rid]
    rows.append(dict(request_id=rid, prompt_tokens=int(prompt),
                     token_start=int(start), scheduled_tokens=int(count)))

with tracer.batch(rows, phase=phase) as batch_id:
    output = runner.execute_model(scheduler_output)
```

仅示意接口契约，不承诺任意vLLM版本、投机／多pipeline状态都自动兼容。不要凭固定函数名批量改未读源码。

## DP既有同步在execute内部发生怎么办

首次batch入口round尚不知道可留None。同线程执行内部的原shape collective完成后调用：

```python
tracer.sync(existing_sync_sequence, cpu_readable_counts, phase=phase)
```

记录器自动把本线程active batch的chunk_end关联该round；空rank即使没有实请求batch也要在原协议位置调用sync。每个DP共享round身份、counts向量包含全部DP，必须来自同一个已存在的wave，而不是为打点新增同步。一个batch存在不同round会报错，需换正确边界。跨线程sync不会自动猜active batch，应在batch入口已有共享round时显式传round_id。

独立async服务／没有DP collective时不添加sync，报告给累计分布且不声称同轮比较。只有已验证空rank和counts的轮才展示。每run不要混重启session，P和D worker或pipeline stage分别生成执行报告。

## 可选GPU/NPU计时：由框架插件负责

在真正target forward的同一stream上record开始／结束事件。现有异步event回收完成后才提交：

```python
# CPU只接收真实elapsed，不自行生成数字。
tracer.device(batch_id, elapsed_ms, phase=phase,
              scope="main-stream target forward including joined dependencies")
```

不能在热路径为日志调用torch.cuda/npu.synchronize；不能把CPUspan当device_ms。graph capture/profile初始化等不允许插事件的路径跳过并注明缺失。TP0 event不是全TP均值；未join侧流不属于主流完成范围。device可延迟写，但需保活handle／batch_id／phase、等已有回调完成再close，否则记录丢失。一个batch只选一个设备计时边界，多阶段耗时另用自己插件，不混进同一个forward_device。

## 可选生命周期／排队证据

proxy／prefill／decode／scheduler各用独立component的Trace，在原事件点记录：

```python
control = Trace(log_dir, run_id=run_id, component="prefill", host_id=clock_host)
control.lifecycle("enqueued", request_id, phase=phase)
control.lifecycle("wait_kv", request_id, phase=phase)
control.lifecycle("kv_ready", request_id, phase=phase)
control.lifecycle("scheduled", request_id, phase=phase)
control.lifecycle("finished", request_id, phase=phase)
```

同request-id、run和phase贯穿边界。真实proxy路由才记录route_prefill_only；不要凭output1／D READY猜绕过。轻量HTML显示原始事件，不自动推断缺失区间：若要queue_ms，先验证同host/component的enqueued→scheduled契约；KV等待还需wait_kv→kv_ready；preempt/resume要分段，不能所有间隔都称queue。P/D可重叠，不能加成E2EL。

生命周期序列可在batch首个CPU点之前到达，负相对时间正常；每host有自己的origin。跨机不得用wallclock或CPUevent猜端到端；需要外部clock校准后单独扩展插件。

## 旧项目日志轻量导入

兼容的旧版 schema_version=2 事件包括 chunk_start/end、forward_device、dp_sync和RequestTrace事件可用--legacy-host／--request-prefix。目录扫描只读顶层*.jsonl以及derived的device-events.json／dp-sync.json，不读模型／plan／大HTML。

- request前缀取本次真实benchmark.log或chunk-log-summary，不自行生成匹配。
- 声明legacy-host是在assert同一clock host；多机旧日志不能全部标同一host。
- 没有run_id/phase不补造：报告标legacy-id-filter，只能说明前缀过滤的观测。
- derived只有chunks、device和sync时请求生命周期自然为空；不require全P/D，不拿缺事件算0。
- input可重复指定；完全相同事件去重，冲突／重复session／多个TP代表会拒绝，不合并不同run。

[完整教学案例](../assets/full_report.html) 展示队列与客户端性能的合成数据。实测分析需由目标框架提供相应证据。

## 结果口径与边界

1. host timeline是CPU调用区间，不是device绝对起止。设备只接受外部elapsed和scope。
2. scheduled与prefill分开；mixed可同batch不同阶段。decode全部不要求prefill_end==prompt。
3. range缺口可由部分窗口造成，默认告警；--strict-prefill只用于完整prefill选区。重算重叠不静默丢弃。
4. prompt暴露跨batch重复累加，不是输入tokens/cache大小。DP balance是token分配，不是NPU util/吞吐收益。
5. frontend TTFT/performance可另存原结果，由用户明确ID映射后分析。本Skill不猜数组、不开HTTP、也不从CPU窗口反算客户端性能。
6. 长batch先看实际Q、历史成员和原事件，再看已有profiler／skip诊断。没证据就限定结论，不能自动调参数或重采全部。
