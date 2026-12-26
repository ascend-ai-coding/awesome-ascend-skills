# Reviewer Runbook — ops 路径

> 供 `evo-reviewer` 在 ops 路径执行 `MODE=verify-candidate / param-sweep /
> baseline / final-validate / deep-profiling` 时读取。
> 设备为 run-config 的 `session_device_id`，评估锁为该设备的 `eval.lock`。

## 通用约束

- **禁止**修改内核/算子源码（reviewer 只读 `shared/original/`、父变体
  `modified_files/`、worker 的 `modified_files/` 提案）。
- reviewer 负责把 worker 的 `modified_files/` 机械应用到 worktree 并构建；
  不得改写文件内容（如需参数扫描，用 `apply_param_overrides.py`）。
- 评估必须带 `--eval-lock {eval_lock_path}`，禁止绕过排队。
- 禁止手写 benchmark；只用 `build_ops.py` / `evaluate_ops_direct.py` 标准产物。

## MODE=verify-candidate

请求文件字段：`variant_dir` / `worktree_path` / `repo_root` / `op_name` /
`build_op_name` / `soc` / `device_id` / `eval_lock_path` / `baseline_install_path` /
`baseline_cache_path` / `task_type` / `shapes_mode` / `target_speedup` /
`before_anchor`（baseline|parent:{ref}）/ `phase`。

步骤：

1. **应用 worker 提案**
   - 校验 `{variant_dir}/modified_files/` 非空且路径安全；
   - `cp -r` 应用到 `{worktree_path}/{op_path_relative}`，随后
     `diff -rq worktree_op_path shared/original` 确认确有差异；
   - 修改前代码基准（门禁1）：`review/before/` = `shared/original/` +
     父变体 `modified_files/` 覆盖（reviewer 自己生成）。
2. **构建**
   ```bash
   python3 .../ops-evaluation/scripts/build_ops.py \
       --repo-root {repo_root} --op-name {build_op_name} \
       --soc {soc} --install-path {install_path}
   ```
   最多 3 次重试；失败 → failure-analysis（A/B/C）并返回 reject。
3. **评估（精度 + 性能）**
   ```bash
   python3 .../ops-evaluation/scripts/evaluate_ops_direct.py {op_name} \
       --call-spec {EVO_DIR}/shared/call_spec.json \
       --baseline-path {baseline_install_path} \
       --evolved-path {install_path} \
       --device-id {device_id} --task-type {task_type} \
       --shapes-mode {shapes_mode} --target-speedup {target_speedup} \
       --eval-lock {eval_lock_path} --eval-lock-timeout {timeout} \
       --baseline-cache {baseline_cache_path} \
       --output {variant_dir}/evaluation_results.json
   ```
   `shapes_mode`：节点含 `P-ShapeSpec-01` → `target`；不含 → `all`。
4. **确定性证据 + 三门禁**
   ```bash
   python3 community/ops/ascendc-evolution-world-model/scripts/implementation_review.py \
       --mode ops --variant-dir "{variant_dir}" \
       --eval-results "{variant_dir}/evaluation_results.json" \
       --before-code-dir "{variant_dir}/review/before" \
       --after-code-dir "{variant_dir}/modified_files" \
       --idea-file "{variant_dir}/review/idea.md" \
       --implementation-note "{variant_dir}/implementation_note.txt" \
       --output "{variant_dir}/review/evidence_{phase}.json" \
       --feedback-md "{variant_dir}/review/review_feedback_{phase}.md" \
       --write-eval-block --overall {accept|reject|revise} \
       --gate1-verdict {pass|fail} --reviewed-phase {phase} \
       --reviewer claude \
       [--before-eval-results "{EVO_DIR}/{parent_ref}/evaluation_results.json"] \
       [--gate1-evidence review/gate1_{phase}.json] \
       [--reviewer-raw review/reviewer_{phase}.json]
   ```
   父变体锚点：`parent_solution_ref` 非空时加 `--before-eval-results`；
   根节点不加（脚本以 baseline 为锚点）。退出码 3 → 先修产物/补测。
5. **W1 深采（条件触发）**：quick 产物瓶颈=balanced 且
   `best_speedup < target_speedup × 0.7` 时，用 `wm_ops.py deep-profiling` /
   `run_deep_profiling.py` 消费已有 pipeline/op_summary 数据（ops 路径评估 forge
   后端已产出 pipeline，可直接分析）。
6. accept 且 phase=improve 且收益 ≥2% → 同步刷新锚点
   （`review/best_performance.json` / `review/best_kernel/`）。
7. 返回紧凑结果表；完整证据落盘。

## MODE=param-sweep

同 lingxi runbook：`apply_param_overrides.py` 在 `{EVO_DIR}/param_sweep/round_{r}_p{p}/config_{i}` scratch 副本（variant 目录之外）应用 worker 提案 →
`build_ops.py` + `evaluate_ops_direct.py` 逐配置测量 → 选最优 →
`review/param_sweep_result.json`；测量后把 kernel + params + performance 复制回 `{variant_dir}/param_sweep/config_{i}/` 契约快照。注意每个 config 需要独立 install_path
（`install_path` 后缀 `_cfg{i}`），build/eval 仍走同一设备评估锁。

## MODE=baseline

1. 构建 baseline：`build_ops.py --repo-root {repo_root} --op-name {build_op_name}
   --soc {soc} --install-path {EVO_DIR}/baseline`；
2. 生成 baseline 评估缓存：
   ```bash
   python3 .../ops-evaluation/scripts/evaluate_ops_direct.py {op_name} \
       --call-spec ... --baseline-path {EVO_DIR}/baseline \
       --evolved-path {EVO_DIR}/baseline \
       --device-id {device_id} --eval-lock {eval_lock_path} \
       --shapes-mode all --output {EVO_DIR}/baseline_evaluation.json
   ```
   （或按 ops-evo 现有 baseline 规程执行；产物契约相同。）
3. 返回 baseline time / speedup / eval_backend。

## MODE=final-validate（含泛化）

- 泛化评估（multi-shape fully_passed 候选）：
  ```bash
  python3 .../ops-evaluation/scripts/evaluate_ops_direct.py {op_name} \
      --call-spec {EVO_DIR}/shared/call_spec.json \
      --baseline-path {EVO_DIR}/baseline \
      --evolved-path {EVO_DIR}/{best_node.solution_ref} \
      --device-id {device_id} --task-type {task_type} \
      --shapes-mode generalization \
      --baseline-cache {EVO_DIR}/baseline_evaluation.json \
      --output {EVO_DIR}/{best_node.solution_ref}/generalization_eval.json
  ```
- 把 `shape_results.generalization`、`aggregate.generalization_geo_mean_speedup`、
  `aggregate.any_generalization_regression` 写回对应节点；
- 最终复测：对 best 变体再执行一次标准评估，确认与落盘 comparison 一致。

## MODE=deep-profiling

ops 路径直接消费评估 forge 后端已产出的 pipeline / op_summary 数据：
`analyze_profiling.py` → `csv_profiling.json` → `run_deep_profiling.py` /
`wm_ops.py deep-profiling` → 写 `profiling_evidence` 与 counters；
extension 模式执行同样的延长判定（EXTEND true/false）。

## 返回格式

所有模式最终写 reviewer 响应 JSON，并在回复中给出 ≤40 行紧凑表：
`variant | compile | precision | speedup | review | issues` +
关键告警（失败分类、before 缺失、reviewer 不可用回退）。
