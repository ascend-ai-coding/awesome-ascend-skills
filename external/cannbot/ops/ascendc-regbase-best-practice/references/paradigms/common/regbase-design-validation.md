# AscendC RegBase 设计校验契约

## 适用范围与执行责任

本契约适用于 AscendC RegBase 的 Reduction、Broadcast 及包含这些计算的向量融合设计；DSL、MemBase 和纯知识查询不自动执行此管线。先确认平台与 API 能力，再按 [C1–C9、C1′、C10](vf-split-fusion-rules.md) 确定段边界；段内融合不能覆盖段级边界。

首次形成具体 VF / Buffer 方案的 Host Tiling 或 UB 预算设计任务负责执行三脚本。例如 `write-design-host-tiling` 交付 `HostTiling.md`，或分段设计任务交付 `DESIGN.md` 的实现方案章节；direct 方案设计的 `2.2 开发方案设计` / `2.2-开发方案设计.md` 同样适用；任务名与文档名由调用方决定。单段 VF、direct 文档或静默模式均不豁免。Kernel/API/分支任务消费同一份证据，不得将执行责任顺延给不存在的后续任务。调整调度、融合、dtype 路径、pinned 或分支结构后，重算受影响阶段。

证据支持独立文件与单文档内嵌两种方式。允许额外文件时可使用工作目录的 `design/liveness/<阶段或路径>/`；只允许写 HostTiling.md / DESIGN.md 时，必须使用下文的内存串联入口，将完整证据块放入获准文档已有的 UB/存活节点分析章节，不新增顶层章节、不创建临时文件或目录。只有连内嵌证据也不允许时才报告范围冲突并停止。不得将本可内嵌的证据顺延给后续任务。

## 设计与执行顺序

1. 从规格构造计算图，记录每个分段决定的 C1–C9、C1′、C10 编号与节点锚点；验证 API 是否 VF-safe。先按 C1′ 评估行内归约，再按 C8 核实实际 API 边界；归约高阶 API 不能因为名字含 Reduce 就视为可内联。完成 C10 合并复核，登记合法性与边界成本对比，不覆盖硬边界。
2. 对未融合计算图运行 `liveness.py` 得到 P_baseline。调度顺序由设计者提供，脚本不搜索最优调度；L 仅作可选交叉参考，不要求手写 L trace。
3. 确定融合与物化方案，声明 tensor 级物理流的 steps、pinned、exclusive_branches。执行 `allocate.py` 生成槽位映射与 B 名物理流，不手推复用映射。
4. 将生成的 B 名流交 `physical_p.py`，检查 P、warnings（含 WAR）与 lower_bound_check。不是只检查命令退出码：下界检查触发时必须解释实际 I/O 错峰或寄存器消除等原因；WAR 违规必须修正。失败时调整语义约束并重跑配槽与验证，未解决前不确定 Tiling 参数。
5. 将物理 trace、P/P_baseline、槽位映射与文档逐项对账，再计算 UB 字节预算。P 是峰值计数，不自动等于已分配槽总数或字节数；预算按实际槽数、每槽大小、dtype、对齐及 cacheBuf 等固定额外空间核算，不漏算也不重复算。

同一基线动作流、相同 excluded 口径下 P_baseline ≥ L；融合后 P 与 L/P_baseline 无普遍大小关系。禁止以 P ≥ L、P ≥ P_baseline 或 P=L 推断通过/最优。未读出的悬空产出持有到流程结束；真实输出要显式 CopyOut。跨阶段驻留仅在已隔离、已扣除容量且不复用的保留区内才可排除，否则联合分析生命周期；固定 extras 不重复计费，三个输入保持相同计数边界，详见 C1–C9、C1′、C10 §12。

## 独立文件模式（仅在允许额外文件时使用）

`SCRIPT_DIR` 为本 Skill 内 `references/paradigms/common/scripts` 的绝对路径；`EVIDENCE_DIR` 为上述已获准的产物目录。三个输入 schema 见 [脚本说明](scripts/README.md)。以下命令要求先准备当前算子的 `dag.json` 与 `alloc.json`，不得用示例代替真实设计证据。

```bash
python3 "$SCRIPT_DIR/liveness.py" "$EVIDENCE_DIR/dag.json" --json > "$EVIDENCE_DIR/baseline.json"
python3 "$SCRIPT_DIR/allocate.py" "$EVIDENCE_DIR/alloc.json" --out "$EVIDENCE_DIR/flow.json" > "$EVIDENCE_DIR/allocation.txt"
python3 "$SCRIPT_DIR/physical_p.py" "$EVIDENCE_DIR/flow.json" --json > "$EVIDENCE_DIR/physical.json"
```

`dag.json` 必须声明 pinned（无独占时显式 `[]`）；其 steps 使用 inputs/outputs，alloc.json 使用 reads/writes。pinned 非空时 baseline.json 的 mode 为 P_baseline；为空时脚本输出 mode=L，此时同一未融合动作流的 value 也作为 P_baseline，不能误判为未运行。未融合 dag 与融合后 alloc 不一定有相同 steps，不能把融合流机械改字段名当成未融合基线。分配器要求 SSA tensor 名；B 名复用由分配器生成。基线 dag 保留未融合的数学中间量；纯寄存器中间量只从融合后 alloc 的 reads/writes 中消除。VF 内真实 UB 交接仍作为动作记录，不能因同一次调用而省略。

## 单文档模式（不创建额外文件）

`SCRIPT_DIR` 为本 Skill 内 `references/paradigms/common/scripts` 的绝对路径。执行本 Skill 的 `scripts/design_evidence.py`，从 stdin 输入 JSON 对象，包含：
- `case`：唯一的阶段/dtype/分支标识；
- `dag`：未融合计算图（steps 使用 inputs/outputs）；
- `alloc`：融合后 tensor 流（steps 使用 reads/writes，顶层 inputs/outputs 为本阶段 I/O）。
两者均显式声明 pinned、exclusive_branches（没有时为 []）；真实算子的输入由设计者依据规格生成。脚本只复算声明的方案，不能证明数学语义与规格一致。

```bash
python3 -B "$SCRIPT_DIR/design_evidence.py" <<'JSON'
{"case":"post/fp32/default","dag":{"steps":[{"id":"S1","inputs":[],"outputs":["x"]},{"id":"S2","inputs":["x"],"outputs":["y"]},{"id":"S3","inputs":["y"],"outputs":[]}],"pinned":[],"exclusive_branches":[]},"alloc":{"inputs":["x"],"outputs":["y"],"steps":[{"id":"S1","op":"CopyIn","reads":[],"writes":["x"]},{"id":"S2","op":"VF","reads":["x"],"writes":["y"]},{"id":"S3","op":"CopyOut","reads":["y"],"writes":[]}],"pinned":[],"exclusive_branches":[]}}
JSON
```

上例仅展示输入形式，不能替代当前算子的证据。命令输出完整的 `regbase-evidence` 围栏块（含 schema、input、baseline、映射、物理流及各互斥分支的检查结果），把实际 stdout 原样嵌入当前文档。每条实际路径一块，禁止只贴摘要或手改结果。脚本不写文件、不生成 Python 缓存；不要重定向覆盖整个设计文档，使用编辑工具只更新其获准章节。

只读复算（无需提取到临时文件）：

```bash
python3 -B "$SCRIPT_DIR/design_evidence.py" --verify "$WORK_DIR/design/HostTiling.md"
```

退出码：0 = 机器检查通过；1 = 存在物理流警告，必须修复；2 = 输入错误、无证据块或结果与复算不符；3 = 下界检查需人工审查。复算成功不代表语义验收通过。退出码 3 时，设计者在证据块外记录解释，评审核实后才能认可；复算仍保留 3，不以文本解释自动消除提示。缺少阶段/dtype 覆盖、输入与规格不符、UB 字节预算错误需由评审另行检查。输入或计算实现变更导致复算不一致时，重新执行并更新证据，不修改旧结果冒充一致。

## 范式覆盖

- Reduction：preReduce、postReduce 均须覆盖，保留 dtype / 分支差异；无该阶段时记录 N/A 与依据。若经 C1′/C10 合并为同一实际流，可共用一份证据，但须记录逻辑阶段到实际 steps 的映射，跨原阶段驻留量改按合并后的计数域归属，避免遗漏或重复计数。Group 模板的 Phase 2 若有不同物理流，额外配槽并校验。cacheBuf、preReduceResultTail 等归约额外空间单列。
- Broadcast：为实际不同的 dtype / 融合路径执行；共用方案须说明为何调度与生命周期等价，按 [Cast 转换与物化](vf-split-fusion-rules.md#cast-转换与物化) 区分寄存器转换与独立转换，不能漏算实际物化的 Cast 临时空间。

## 交付与评审门禁

设计文档须逐处记录 Cast 的实现类别、API/配置依据、融合或断链决定及物化位置，按 [Cast 转换与物化](vf-split-fusion-rules.md#cast-转换与物化) 核对实际槽位与字节预算；转换实现改变后重算受影响路径。

交付每条实际路径的独立输入输出文件，或完整的内嵌 regbase-evidence 块；二者等价。设计文档的证据索引登记阶段/dtype/分支、文件路径或 case 标识、P_baseline/P、固定额外空间、跨阶段保留区的物理隔离/生命周期/同步/扣除位置及警告解释。保留全部输入，评审才能复算。另登记 C1′ 能力/精度依据与 C10 边界成本表（节点、物化量、UB 读写字节、动态 VF 调用次数、同步/资源差异、决策与待验证项）；三脚本不计算这些性能指标。

评审必须打开独立证据文件或读取内嵌证据块；单文档模式必须运行 --verify 复算；核对输入来自当前规格与方案，映射和物理 trace 一致，WAR 已消除，下界提示已有可核实解释，实际 UB 分配未超容量。仅写脚本名、计划稍后执行、仅贴 demo 结果或只有文档中的 P 数值均不满足交付要求。缺证据或不一致时返回设计任务修复，不确认资源方案通过。评审须核对 C10 未跨越硬边界、C6 输出有真实搬出时机、基线与融合流的口径分离；不能把脚本通过视为融合正确性证明。此为 Skill 的执行与评审契约，只允许单文档的编排任务使用内嵌模式；这些要求不等于外部编排器已增加机器门禁。
