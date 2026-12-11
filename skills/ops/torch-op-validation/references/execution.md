# 按计划执行与自动补测

先把已确认的用例展开为冻结计划，再运行 `run_plan.py`。首次执行完成全部必测项；续跑读取已有回执，只调度缺失或未完成项，结束后重新检查覆盖。脚本仅依赖 Python 标准库，执行端需要 POSIX 环境；ATK、插件、设备和数据按实际任务准备。

## 准备计划

Agent 按以下顺序准备，参数不完整时先结合调用代码和输入记录补齐：

1. 将指定算子、重载、dtype、shape、布局、属性和输入来源展开为独立用例。冻结输入及上游梯度，保存哈希；实际输入和按模型形状构造的数据分别记录。核对 2.1 所需等级、用例分布、特殊值、平台与执行次数，不能只将现有结果反推成计划。
2. 为每个适用的阶段、专项、候选/对照/Golden 角色和设备建立计划项。单标杆不硬加第三端；训练反向由各端重新执行前向并使用自身缓存。计划项列出全部预期输出/梯度叶子和实际所需重复次数，叶子数与重复次数不增加独立用例数。
3. 为 ATK 或专项测量准备执行适配器。先用最小用例核对命令、节点角色、比较器、Golden dtype 和回执解析，再将已验证命令写入 `recipes`。同一个适配器可处理多个角色和前后向，避免重复启动 ATK。
4. 将配置、插件及输入清单等文件的 SHA256 写入 recipe 的 `files`，在启动前保存整个计划文件的 SHA256。修改用例定义后建立新计划；不能为迁就已跑结果而缩减旧计划。

计划结构如下。`<...>` 均须替换为实值，不能直接执行：

```json
{
  "schema_version": 1,
  "id": "rmsnorm-l1-run",
  "recipes": {
    "rmsnorm-atk": {
      "argv": ["/path/to/python3", "operator_atk_recipe.py"],
      "preflight": ["/path/to/python3", "check_test_resources.py"],
      "timeout_seconds": 1800,
      "files": {"operator_atk_recipe.py": "<sha256>", "case.json": "<sha256>", "nodes.yaml": "<sha256>"}
    }
  },
  "items": [{
    "case_id": "rms-bf16-64x1024-001",
    "operator": "torch.nn.functional.rms_norm",
    "phase": "forward",
    "suite": "accuracy",
    "backend": "npu",
    "reference": "gpu",
    "role": "candidate",
    "device": "npu:0",
    "case_fingerprint": "<sha256 of the frozen case definition>",
    "required": true,
    "repeats": 50,
    "outputs": ["output"],
    "recipe_id": "rmsnorm-atk"
  }]
}
```

上例只展示一个计划项；实际浮点双标杆任务还需加入同精度对照和 Golden 的对应项，以及所有适用的反向、设备和专项。`case_fingerprint` 是约定序列化后的完整用例定义哈希，覆盖重载、命名输入及实际 shape/dtype/layout、属性、冻结输入/梯度哈希、计算模式和 Golden 方案。适配器在调用前核对这些信息，不能只复制计划中的指纹便声称已验证输入。

行键为 `(case_id, phase, suite, backend, reference)`；执行计划再加 `role, device` 区分三端和多卡，`iteration` 为从 1 开始的重复编号。`required` 必须显式填写；非必测项还须提供 `optional_reason`，不得用于排除标准要求。

## 执行适配器的输入与回执

执行器以 argv 数组启动命令，不通过 shell 拼接。工作目录是计划所在目录，每次尝试使用独立输出目录。适配器读取以下环境变量：

| 变量 | 内容 |
| --- | --- |
| `TORCH_OP_PENDING_FILE` | 本次待执行项 JSON，`records` 中含计划字段及 `iteration` |
| `TORCH_OP_RECEIPT_PATH` | 本次应写入的回执 JSON 路径 |
| `TORCH_OP_ATTEMPT_DIR` | 原始输出、日志和测量证据目录 |
| `TORCH_OP_PLAN_SHA256`, `TORCH_OP_RUN_ID` | 冻结计划与本轮身份 |

同一个 recipe 的待执行用例、角色和迭代合并到一次启动中，由适配器批量处理，避免为每次压测重复启动 ATK。适配器只执行请求的项；若反向需要前向缓存，可重做该端前向，但不将额外准备计算记作其他计划项完成。

回执顶层包含 `schema_version: 1`、`run_id`、`plan_sha256`、`records`。每条记录保留请求中的行键、`operator`、`role`、`device`、`case_fingerprint` 和 `iteration`，并增加：

```json
{
  "status": "COMPLETED",
  "exit_code": 0,
  "outputs": ["output"],
  "evidence": [{"path": "raw/actual-execution.json", "sha256": "<sha256>"}]
}
```

`evidence.path` 相对本次回执目录，文件须存在且哈希一致。原始证据应包含输入检查、实际调用和完成/同步记录，关联三方输出、ATK 报告及实际循环记录。只取得 ATK 退出码 0 不足以写 `COMPLETED`，也不能按命令请求的循环次数凭空补齐回执。按已验证版本解析实际执行记录；每次迭代或阶段没有可靠完成证据时保留未完成。

`COMPLETED` 表示调用及所需采集已完成，精度结果可以是 FAIL，另存原始 ATK/2.1 结果。执行异常使用 `ERROR`、`TIMEOUT`、`BLOCKED`、`NOT_RUN`、`UNSUPPORTED` 或 `NOT_APPLICABLE`，均不能完成必测项。适配器须返回恰好请求的执行项，逐项报告部分成功与失败。

`preflight` 每次启动前执行，检查本轮设备授权/占用、租约、训练任务、ATK 与运行环境、配置和数据。非零或超时即停止本轮调度，不启动测试命令，也不靠重试绕过资源检查。共享 NPU 按适用的租约流程持有资源；训练占用时等待空闲后续跑。脚本不自行申请资源或安装、更换 Torch/CANN。

## 首次执行和续跑

从技能目录运行；计划、配置和数据先放入本轮目录：

```bash
PLAN_SHA=$(python3 -c 'import hashlib,pathlib; print(hashlib.sha256(pathlib.Path("run/plan.json").read_bytes()).hexdigest())')
python3 scripts/run_plan.py run/plan.json --plan-sha256 "$PLAN_SHA" \
  --run-id validation-run --out run/attempt-001

# 条件恢复后，从本轮既有回执继续；输出使用新目录。
python3 scripts/run_plan.py run/plan.json --plan-sha256 "$PLAN_SHA" \
  --run-id validation-run --receipts run/attempt-001/execution-receipts.json \
  --out run/attempt-002
```

只复用同一 run ID、同一计划中的有效记录。缺失、执行异常、身份/输出不符或缺证据的必测项会被选中补跑；重复回执涉及的项重新执行，旧记录仍在 initial-receipts 和尝试目录保留。未计划的执行项不能自动删除来制造完整覆盖，须核实来源。有效完成项不会再启动，也不会因其数值失败而反复重测。精度复现与统计复检仍按 [2.1 复检要求](precision.md#失败后的复现与复检)另行安排。

临时执行异常默认最多补跑两轮，可用 `--max-retries 0` 关闭、或设为 1；同一执行问题再次出现即停止。命令超时会终止本次进程组，再记录未完成。冻结文件损坏、参数缺失和未验证的适配器需先修复，不猜参数继续跑。

输出包括 `execution-receipts.json`、`initial-receipts.json`、`attempts.json`、每次尝试的请求/命令日志/原始回执，以及 `coverage/coverage.json` 和通用英文列的 `coverage.csv`。退出码：0 为计划覆盖完整，1 为仍有必测缺项，2 为输入、哈希或运行配置错误。覆盖完整不等于精度通过。

## 独立核对与报告接入

```bash
python3 scripts/check_coverage.py run/plan.json --plan-sha256 "$PLAN_SHA" \
  --receipts run/attempt-002/execution-receipts.json --out run/coverage-check
```

检查器逐项列出 `missing`、`duplicate`、`unexpected`、`unfinished`、`mismatch`、`outputs` 和 `evidence` 问题。它核对记录及证据哈希，不替代数值计算，也不能证明计划本身满足 2.1 的全部规模和分布要求。

将以下字段加入 `bundle.json` 顶层，路径相对 bundle 所在目录：

```json
"execution_coverage": {
  "plan_file": "plan.json",
  "plan_sha256": "<the frozen SHA256>",
  "receipts_file": "attempt-002/execution-receipts.json"
}
```

报告生成及平台导出会重新执行覆盖核对，并检查必测结果行是否缺失或仍未完成、多余结果是否来自计划之外。覆盖不足的诊断报告仍会生成，HTML 显示 BLOCKED 并列出缺项，新增 `coverage.json/csv`，CLI 返回 1；原数值结果保留。已有回执但汇总缺行时补解析，不重复执行算子。

正式 PASS 字段（`run.metadata.standard_acceptance`、结果 metadata 的 `standard_acceptance/formal_status`、`assessment_scope=operator_acceptance` 或 `formal_acceptance` 下的 PASS，以及逐叶 `standard21.formal_status`）要求 hardware 来源和完整覆盖，否则报告/平台导出拒绝该声明。未绑定计划的旧报告显示 NOT_CHECKED，可以用于诊断，不能声明正式 PASS。覆盖 PASS 仍须与适用的 2.1 数值、复检、规模和平台要求共同评定。

Allure 附件保留覆盖明细；已绑定计划但覆盖受阻时，hardware 的原 PASS 显示 broken，保留原状态。Prometheus 增加 `torch_op_execution_coverage`，沿用已有平台，不新增服务。

## 本机流程演示

以下只运行 Python CPU 加和，验证首次执行和续跑机制，不使用 ATK、Torch 或设备，不产生 2.1 精度结论：

```bash
RUN_DIR=$(mktemp -d /tmp/torch-op-execution.XXXXXX)
PLAN_SHA=$(python3 -c 'import hashlib,pathlib; print(hashlib.sha256(pathlib.Path("assets/execution-demo/plan.json").read_bytes()).hexdigest())')
python3 scripts/run_plan.py assets/execution-demo/plan.json --plan-sha256 "$PLAN_SHA" \
  --run-id execution-demo --out "$RUN_DIR/first"
python3 scripts/run_plan.py assets/execution-demo/plan.json --plan-sha256 "$PLAN_SHA" \
  --run-id execution-demo --receipts "$RUN_DIR/first/execution-receipts.json" --out "$RUN_DIR/resumed"
```

首次完成两次执行；完整续跑不再启动命令，`attempts.json` 为 `[]`。回归测试另验证删除一条回执后只补跑该项、临时错误恢复、资源检查失败不启动、无回执不算完成，以及精度失败不反复测到通过。

下图来自 CPU 流程演示：故意移除第 2 次执行的回执后显示 BLOCKED、1/2；续跑只执行缺失项，恢复为 2/2。PASS 仅指计划覆盖完整。

![缺少第 2 次执行回执，覆盖受阻](images/execution-coverage-before.jpg)

![只补缺项后恢复完整覆盖](images/execution-coverage-after.jpg)
