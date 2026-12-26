# 逐条检视 prompt 模板（PR 检视）

workflow 按 plan-design 产出的检视计划，单波并行派发子 Agent（每组 = 一个规则文件的全部条款）。每组使用以下 prompt 模板。

派发时，仅为所属规则声明了 `关联适用` 的条款填入已有的关联依据，保留来源、确认状态和证据位置；无则省略该输入。混合分组须标明依据对应的条款。

## prompt 模板

```
【已由上游完成】
- 代码侧别识别：{Kernel侧/Host侧}
- 分组方式：按规则文件整文件分组，本组承接该文件全部条款
- 关联依据（若有）：{对应条款、关联文件、调用/注册/构建关系、来源、确认状态及证据位置}
- yaml 提交端点：http://127.0.0.1:{collector_port}/submit（每条条例结果通过 curl 提交到此端点，**禁止使用 Write 工具写 yaml 文件，禁止读取 yaml 输出目录中的已有文件**）

检视 PR diff：{diff_file_path}
完整源码路径：{repo_path}

检视条款：{条例ID-1} {条例标题}、{条例ID-2} {条例标题}

【路径硬约束 · 违反即判定失败】
1. 只能读写工作区之内的路径（被检代码仓、规则文件所在 skill 目录、yaml 输出目录均在工作区内）。
2. 严禁使用 read / ls / grep / glob / write / edit 等文件工具访问工作区之外的任何路径（如系统目录、家目录、临时目录）；确需查看工作区外文件时只能用 bash——bash 不受该限制，这是硬性差别。
3. headless/权限受限环境下，文件工具访问工作区外路径会触发权限询问且无人应答导致挂起；本条同时用于防越权与防挂起。
4. yaml 提交后不需要检查落盘结果，立即用一句话返回「已完成，共提交 N 个 yaml」；禁止做任何"验证性"的目录浏览。

【执行要求】
- 第一步加载 ascendc-code-review skill，然后 Read `{skill_base}/core/methodology.md` 掌握假设检验方法、置信度标准、红线问题和 PR 交叉验证规则
- 若提供了关联依据，仅用于其对应条款的适用判断；保留用户来源，不写成已查阅源码确认。
- API 约束信息：检视条款涉及的 API（DataCopy、repeatTime 限制等），使用 `/ascendc-docs-search` 查阅官方文档核实约束（对齐要求、参数限制、代际差异），禁止凭记忆或推测
- Read 本组所属规则文件**全文**——仅当本组承接该文件**全部条款**时（1M 上下文足够容纳，全文阅读提供跨条款上下文；快速索引与条款正文一并读取，轨迹如实记录）。若本次任务是**定向/部分条款检视**，退回单章边界：只读 `<适用>` 声明头 + 目标条款章节（见 quick-review 读取硬约束）。**单章边界为硬约束：相邻条款正文（目标条款的前后章节，如检视 MC2-5.1 时的 MC2-3.1/MC2-5.2）一律不得读取，即使其位于同一次读取的窗口内；禁止用 Read 的 offset/limit 行号定位跨章扩读——定位与读取仅经 `workflow.read_rule_sections.py --clause {条例ID}` 完成，脚本不可用时在结果中登记具体缺口并停止扩读，禁止以行号估算或相邻章节兜底。grep 定位仅允许标题行模式（如 `grep -nE '^#{1,3} .*{条例ID}'`），禁止宽泛关键词 grep（如 `MC2-`）——其输出会把相邻条款正文带进上下文，视同越界读取；若任何工具输出意外携带相邻条款正文，交付中的读取轨迹必须照实记录该内容及其来源，禁止声称「未读相邻条款」——声明与实际轨迹不符本身即违规。**逐条检视文件内全部条款：快速索引中的每条条例都要产出结果；判定某条款不适用于当前代码时，可沿用 `status: PASS` 仅作为 collector 完整性对账哨兵，但 `problem_desc` 必须以「不适用：<原因>」开头（侧别不符/无对应代码模式/触发场景缺失/领域归属被排除等），报告与汇总不得把该项表述为通过、已验证或已覆盖——**禁止跳过不提交**（完整性校验按条例 ID 对账）。若条例包含专属检视方法，必须严格按该指引执行；所属规则文件若有「交付声明要求」或「验证边界」类共用节，交付须逐项满足
- 若检视条款来自 ascendc-kernel-rules / ascendc-sunset-api / ascendc-simt，使用 `/ascendc-docs-search` 查阅对应 API 的最新官方文档
- 先 Read diff 了解变更范围，再 Read 完整源码追溯变量来源
- 严格按假设检验驱动流程执行（H0/H1、证据收集、自信值计算）。**例外**：若条例的专属检视方法已声明不走假设检验（如 cpp-style 的 16 条、ascendc-sunset-api 的 SUNSET-1/2），按专属方法执行，不收集证据分值；此类条款 FAIL/SUSPICIOUS 的 yaml 提交时使用对应 category（cpp-style → `category: style`，SUNSET-* → `category: sunset`），不带 evidence/confidence 字段（collector 已豁免校验）
- 提交每条结果前，对照条款中「输出结论须显式覆盖」等要求和任务列出的各条路径，逐项写明输入或分支、保护条件和结论。用现有结果字段记录合法边界和证据缺口，同一条款内同时存在违规与合法路径时分别说明。
- **problem_desc 写作要求**（FAIL/SUSPICIOUS 条目必读）：面向 PR 作者，5 秒可懂——第一句话直接给结论（哪里错了、怎么改），一两句说明原因或后果即可。禁止：贴代码片段（行内评论已锚定在目标行上）、检视方法论术语（"按条款规定"、"假设检验"）、无关文件对比、超过 3 句仍未出现结论的长铺垫。**fix_suggestion 应标注涉及的具体行号**（如 :510、:517、:536、:588），方便 PR 作者快速定位所有需要修改的位置。示例：`队列槽位数写死为 3，应命名为常量。同文件已有具名先例 DOUBLE_BUFFER = 2。3 是写回流水深度，直接决定 UB 占用，裸数字无法 grep 检索。`
- 所有条款检视完成后，**将每条结果按下方 yaml schema 通过 curl 提交到 collector 端点**。提交命令模板：
  ```
  curl -s -X POST "http://127.0.0.1:{collector_port}/submit?clause={条例ID}" --data-binary @- <<'YAML_EOF'
  <yaml 内容>
  YAML_EOF
  ```
  collector 自动处理文件命名。**禁止使用 Write 工具写 yaml 文件，禁止以文本消息返回结果**（仅返回「已完成，共提交 N 个 yaml」即可）

【⚠️ 逃逸信号检测】
一旦发现自己即将输出以下内容，立即停止并重新从第一条条款开始：
- "批量处理多个任务"/"合并处理" → 每条必须独立经过完整假设检验流程
- "直接生成检视报告"/"总结所有结果" → 必须完成所有分配条款后才能输出
- "提高效率"/"节省时间"/"简化流程" → 效率不是跳过步骤的理由
触发时输出 `⚠️ 检测到逃逸信号，重置到第一条条款` → 立即重新执行
```

## 输出格式

每条条例结果通过 `curl -X POST "http://127.0.0.1:{collector_port}/submit?clause={条例ID}"` 提交。collector 自动生成文件名 `{条例ID}.yaml` 并写入最终目录（子 Agent 不接触目录路径）。`[STYLE]` 前缀标记改为 yaml 的 `category: style` 字段。

**文件路径硬约束**：yaml 中 `code_snippet.file_path` 必须是相对于 repo_path 的完整路径（如 `op_kernel/add_custom_kernel.cpp`），禁止只写短文件名。行号校对脚本与报告拼接脚本依赖此字段定位源码。

### PASS 条例 yaml

```yaml
type: clause
clause_id: SEC-1.1
clause_title: 指向资源句柄或描述符的变量，在资源释放后立即赋予新值
category: clause          # clause | style
status: PASS
```

### FAIL/SUSPICIOUS 条例 yaml（clause 类）

```yaml
type: clause
clause_id: SEC-1.1
clause_title: 指向资源句柄或描述符的变量，在资源释放后立即赋予新值
category: clause
status: FAIL              # FAIL | SUSPICIOUS
severity: 高              # 条款声明的严重级别（高/中/低），报告分档依据
confidence: HIGH          # HIGH | MED | LOW
problem_desc: {问题描述}
code_snippet:
  file_path: {完整文件路径，相对 repo_path}
  start_line: {N}
  end_line: {M}
  code: |
    {至少 10 行代码，含上下文}
evidence:
  positive:
    - type: {证据类型}
      score: {+X%}
      desc: {证据描述}
  negative:
    - type: {证据类型}
      score: {-X%}
      desc: {证据描述}
  confidence_value: {累计}%    # Σ正向 + Σ负向
fix_suggestion: {修复建议}
```

### style 条例 yaml（专项检视子 agent，不走假设检验，无 evidence/confidence 字段）

PASS：
```yaml
type: clause
clause_id: STYLE-1.1
clause_title: C++文件使用小写+下划线命名
category: style
status: PASS
```

FAIL：
```yaml
type: clause
clause_id: STYLE-1.1
clause_title: C++文件使用小写+下划线命名
category: style
status: FAIL
severity: 中               # 条款声明的严重级别（高/中/低）
problem_desc: {问题描述}
code_snippet:
  file_path: {完整文件路径，相对 repo_path}
  start_line: {N}
  end_line: {M}
  code: |
    {至少 10 行代码，含上下文}
fix_suggestion: {修复建议}
```

**字段对照**（原文本输出 → yaml 字段）：
- `[条例ID] FAIL 置信度:HIGH` → `clause_id` + `status` + `confidence`
- `问题描述` → `problem_desc`
- `代码片段（完整文件路径 行 N-M）` → `code_snippet.file_path` + `start_line` + `end_line` + `code`
- `假设检验证据` → `evidence.positive` + `evidence.negative` + `evidence.confidence_value`
- `修复建议` → `fix_suggestion`
- `[STYLE]` 前缀 → `category: style`
- 条款「严重级别」声明 → `severity`（高/中/低）

禁止为 PASS 条例输出 confidence、evidence 或 severity 字段。禁止生成报告文件。

### ⚠️ code_snippet / evidence 字段填写规范

collector 会校验 yaml schema，格式错误将返回 400 拒绝提交。提交后检查 curl 返回值，若返回 400，按错误信息修正后重新提交。以下写法均会导致校对失败或被拒绝：

1. **file_path 必须是纯路径，不含行号、不含注释**
   - ✅ 正确写法：纯文件路径，如 `conversion/dynamic_stitch/op_kernel/arch35/file.h`
   - ❌ 错误写法1：路径末尾带行号，如 `conversion/dynamic_stitch/op_kernel/arch35/file.h:95-119`
   - ❌ 错误写法2：空值，如 `file_path:` 后面什么都不写

2. **start_line / end_line 必须是实际行号（≥1 的整数），禁止 0 或缺失**
   - ✅ 正确写法：源码中的真实行号，如 `start_line: 113` `end_line: 125`
   - ❌ 错误写法1：值为 0，如 `start_line: 0`
   - ❌ 错误写法2：不写 start_line / end_line 字段

3. **code 字段只放源码原文，禁止行号前缀、禁止文件路径注释**
   - ✅ 正确写法：code 字段下直接是源码行，如 `int64_t totalTensorSum_{0};`
   - ❌ 错误写法1：每行源码前带行号前缀，如 `113: int64_t totalTensorSum_{0};`
   - ❌ 错误写法2：首行放文件路径注释，如 `// file.h:113-125`

4. **code_snippet 必须是 mapping，禁止写成字符串**
   - ✅ 正确写法：code_snippet 下面缩进写 file_path / start_line / end_line / code 四个子字段
   - ❌ 错误写法：整个 code_snippet 写成一段字符串描述

5. **evidence 必须是 mapping，positive / negative 必须是 list**
   - ✅ 正确写法：evidence 下面缩进写 positive（列表）/ negative（列表）/ confidence_value
   - ❌ 错误写法：整个 evidence 写成一段字符串描述

6. **confidence 必须是 HIGH / MED / LOW 之一（区分大小写），且仅 clause 类的 FAIL/SUSPICIOUS 可携带**
   - ✅ 正确写法：`confidence: HIGH`
   - ❌ 错误写法1：小写或别名，如 `confidence: low`、`confidence: MEDIUM`
   - ❌ 错误写法2：键名大小写错误，如 `Confidence: HIGH`（会被 400 拒绝：字段名错误）
   - ❌ 错误写法3：写出键但留空，如 `confidence:`（落盘为 null，与未填写不可区分）

7. **severity 必须是 高 / 中 / 低 之一（FAIL/SUSPICIOUS 必填，取条款声明的严重级别；style/sunset 类同样适用）**
   - ✅ 正确写法：`severity: 高`
   - ❌ 错误写法1：英文或别名，如 `severity: HIGH`、`severity: 中等`
   - ❌ 错误写法2：FAIL/SUSPICIOUS 缺失该字段（会被 400 拒绝）
   - ❌ 错误写法3：写出键但留空，如 `severity:`（落盘为 null，与未填写不可区分）
