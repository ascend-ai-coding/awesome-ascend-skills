# Reviewer Runbook — lingxi 路径

> 供 `evo-reviewer` 在执行 `MODE=verify-candidate / param-sweep / baseline /
> final-validate / deep-profiling` 时读取。所有输入以
> `REQUEST_FILE` 与 `state_ops.py run-config` 为准；worker 产物只作待审查对象。

## 通用约束

- **禁止**修改 `kernel/`、`model_new_ascendc.py`、`pybind11.cpp` 等源码；
  reviewer 只写 `review/`、`profiling/`、`param_sweep/` scratch、
  `evaluation_results.json`、world_model 诊断/Profiling 字段与 counters。
- **禁止**手写计时脚本；性能数据只来自 `msprof_perf_summary.py` /
  `evaluate_ascendc.sh` 标准产物。**例外**：请求带 `eval_flow=source-specialized`
  时，性能数据来自 `harness.measure_cmd`（产出与 quick-batch 同构、仅
  `timing_method` 为 `cann_bench.*` 的 `performance.json`），禁止套用
  `msprof` / `evaluate_ascendc.sh`。
- 评估必须用 `device_lease.py acquire-eval` 后台持锁。

## MODE=verify-candidate

请求文件字段（evo 写入）：
`variant_dir` / `phase`（initial|improve{i}|final）/ `attempt` /
`device_id` / `device_pool_dir` /
`before_anchor`（shared|parent:{solution_ref}）/ `best_performance_path`（可选）/
`feedback_path`（可选）。

> **source-specialized 分支**：请求含 `eval_flow=source-specialized`（或
> `harness.build_cmd`）时，跳过下列标准 tilelang 步骤 1-6，改为：
> 1. 修改前快照：复制 `shared/` 或 `parent:{ref}` 的任务文件（自定义内核源码、
>    `build.sh`、bench harness）到 `{variant_dir}/review/before/`；
> 2. 构建修改前：在 before 目录内 `harness.build_cmd` 产出基准 `.so`；
> 3. 修改前测量：`harness.measure_cmd` 产出 `review/before/performance.json`
>    （`timing_method="cann_bench.*"`，per_case 含 `asc_us/ref_us/speedup`）；
> 4. 构建候选：在 `{variant_dir}` 内 `harness.build_cmd`；
> 5. 精度门禁：`harness.accuracy_gate`（失败 → 写 rejection + failure analysis）；
> 6. 候选测量：`harness.measure_cmd` 产出 `{variant_dir}/performance.json`；
> 7. 证据 + 三门禁裁决：`implementation_review.py --mode source-specialized ...`
>    （其余参数、`--write-eval-block`、写 `review/reviewer_{phase}.json` 与标准
>    流程一致，`{before_perf}` 仍取 `review/before/performance.json`）。
>    注意：source-specialized 无 `evaluate_ascendc.sh` 产出 `evaluation_results.json`，
>    reviewer 须在 `--write-eval-block` 前先写该文件顶层 `comparison` 块——
>    `compilation_success`=build_cmd 是否成功、`precision_passed`=accuracy_gate 结果、
>    `speedup`=候选 `performance.json` 的 `geomean_speedup`；`--write-eval-block`
>    只在已有文件上追加 `implementation_review` 子块，数字不可手填。
> 全程用 `device_lease.py acquire-eval` 持锁；不调用 msprof/evaluate_ascendc.sh。

步骤：

1. **修改前快照（reviewer 自己生成，不信任 worker）**
   - `before_anchor=parent:{ref}` → 复制 `{EVO_DIR}/{ref}` 的任务文件
     （`model.py`、`model_new_ascendc.py`、`pybind11.cpp`、`kernel/`、
     `<op_name>.json` 及 `.json.bak`、`design/`）到
     `{variant_dir}/review/before/`；
   - 否则复制 `{EVO_DIR}/shared/` 对应文件到同目录；校验
     `review/before/kernel/` 非空。
   - 修改前测量（asc-only quick-batch）：
     ```bash
     export ASCEND_RT_VISIBLE_DEVICES={device_id}
     python3 .../ops-evaluation/scripts/device_lease.py acquire-eval \
         --pool-dir {device_pool_dir} --timeout 1800 \
         > /tmp/review_lock_$$.log 2>&1 &
     LOCK_PID=$!; until grep -q ACQUIRED /tmp/review_lock_$$.log; do sleep 1; done
     bash ops/ops-profiling/scripts/msprof_profile_run.sh --quick --quick-batch \
         --impl=asc --output-dir="{variant_dir}/review/before" --device={device_id}
     kill "$LOCK_PID"; wait "$LOCK_PID" 2>/dev/null
     ```
   - 产物必须为 `{variant_dir}/review/before/performance.json`；缺失 →
     写 reviewer JSON `{"overall":"reject","error":"before_measurement_missing"}`。

2. **评审前静态检查（原 worker 预筛迁入 reviewer）**
   - include 自洽 + 括号/分号静态检查；
   - `prescreen_check.py`（纯 numpy 重算 tiling 覆盖/尾块/workspace）；
   - 3 个最小 case 的 CPU 数学参考对照；
   - 失败 → 归入 verify 的 failure-analysis，不提交构建。

3. **构建 + 全量精度**
   - `bash ops-lab/tilelang-to-ascendc/.../evaluate_ascendc.sh {variant_dir}`
   - 精度失败 → 写 rejection + failure analysis，跳过性能门禁。

4. **quick-batch 性能测量**
   - 同步骤1的 eval-lock 包装，执行
     `msprof_profile_run.sh --quick --output-dir={variant_dir} --device={device_id} --reference-cache {EVO_DIR}/reference_cache.json`
     （`--quick` 默认即 quick-batch）。
   - 边际提升（gate2 inconclusive）→ 同卡 `--quick-batch --repeats=3` 复测一次，
     覆盖 `performance.json` 后重跑证据脚本。

5. **确定性证据 + 三门禁裁决**
   ```bash
   python3 community/ops/ascendc-evolution-world-model/scripts/implementation_review.py \
       --mode lingxi --variant-dir "{variant_dir}" \
       --before-performance "{before_perf}" \
       --idea-file "{variant_dir}/review/idea.md" \
       --implementation-note "{variant_dir}/implementation_note.txt" \
       --output "{variant_dir}/review/evidence_{phase}.json" \
       --feedback-md "{variant_dir}/review/review_feedback_{phase}.md" \
       --write-eval-block --overall {accept|reject|revise} \
       --gate1-verdict {pass|fail} --reviewed-phase {phase} \
       --reviewer claude \
       [--gate1-evidence review/gate1_{phase}.json] \
       [--reviewer-raw review/reviewer_{phase}.json]
   ```
   - `{before_perf}`：phase=initial/final 用 `review/before/performance.json`；
     phase=improve 用 `review/best_performance.json`。
   - 退出码 3 → 证据缺失/口径不可比：先补测，不得 accept。
   - reviewer 语义结论写成 `review/reviewer_{phase}.json`（模板见
     `reviewer-prompts.md`）；`--write-eval-block` 由证据确定性写入
     `evaluation_results.json.implementation_review`（数字不可手填）。
   - accept 后若 phase=improve 且收益 ≥2%：同步刷新
     `review/best_performance.json` 与 `review/best_kernel/` 作为下一锚点。

6. **W1 compare 深采（条件触发，每变体至多一次）**
   - 条件：quick 数据瓶颈=`balanced` 且 `best_speedup < target_speedup × 0.7`；
   - `msprof_perf_summary.py --compare --device {device_id} --output-dir {variant_dir}`，
     并把 `PROF_GROUP_*` 归置到 `profiling/`；
   - 读取 `profiling/**/op_summary_*.csv` 做指令级分析与 `evolved.pipeline` 更新。

7. **返回**：紧凑结果表（compile/precision/speedup/review/issues）+ 告警；
   全量证据留在磁盘。

## MODE=param-sweep

1. 读 `{variant_dir}/param_sweep/proposals.json`（worker 产出）；
2. 对每个 config：
   ```bash
   python3 community/ops/ascendc-evolution-world-model/scripts/apply_param_overrides.py \
       --src "{variant_dir}" --dst "{variant_dir}/param_sweep/config_{i}" \
       --config "{variant_dir}/param_sweep/proposals.json" --config-index {i}
   ```
   `--src` 使用 worker 当前 kernel 快照（不得包含 review/ 自身递归）；
3. 对 scratch 副本执行与候选一致的 quick-batch 测量（同 eval lock 口径）；
   失败配置记 `status=failed` + 日志尾部；
4. 用节点 score 同口径选最优（multi-shape = aggregate.target_min_speedup；
   否则 = performance.json geomean_ref_us/geomean_asc_us）；
5. 写 `review/param_sweep_result.json`（契约见 reviewer-prompts 模板5）；
   **不得改写主 kernel/**；worker 会按 best_params 落最终代码。

## MODE=baseline

1. 基线目录 = `{EVO_DIR}/shared/kernel` 或请求文件 `baseline_dir`；
2. quick-batch 采集（同 verify 步骤1口径，`--impl=asc` 可选）；
3. 运行 `generate_baseline_eval.py` 生成 `{EVO_DIR}/baseline_evaluation.json`；
4. 返回 baseline_time_us / avg_speedup / 产物路径。

> source-specialized：基线用 `harness.build_cmd` + `harness.measure_cmd`
> 产出 baseline `performance.json`（`timing_method="cann_bench.*"`），再
> `generate_baseline_eval.py`；不调用 msprof。

## MODE=final-validate

- 全量 case 交付门禁：重新执行 `evaluate_ascendc.sh`；case 数不符按红线拒绝；
- 最终复测：同口径 quick-batch，写最终 performance/evaluation；
- 返回最终 speedup / precision / case 数 / `.so` 路径。

> source-specialized：改用 `harness.build_cmd` + `harness.accuracy_gate` +
> `harness.measure_cmd` 复测并写最终 performance/evaluation；不调用
> evaluate_ascendc.sh/msprof。

## MODE=deep-profiling（W2/W3）

- deep（W2）：对本轮最优 passed 节点执行触发门控（C1-C4）、可选 compare 深采、
  `wm_ops.py deep-profiling --node-id ... --merge-children`、diff 对比、
  `state_ops set-counter last_deep_profiling_round {r}`；
- extension（W3）：CSV 补全（`analyze_profiling.py`）→ 深度决策 →
  四条「有新方向」判据 → 生成 dp1/dp2 节点 →
  `set-counter profiling_extension_used 1` → 返回 `EXTEND: true|false`。
- 所有 msprof 采集遵守 eval lock 口径。
