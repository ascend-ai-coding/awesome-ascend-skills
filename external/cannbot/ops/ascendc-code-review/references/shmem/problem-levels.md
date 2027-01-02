# SHMEM 问题分类

先确认改动影响的是库实现、随库样例还是验收。库和样例中的功能错误按下表分级。数据生成、参考值、比较范围或退出码错误记为验收问题。诊断、文档、纯性能建议单列。

| 级别 | 通信中检查什么 | 根因码 |
| --- | --- | --- |
| lv0 低级错误 | 展开索引、字节数和边界分支，代入合法首尾值，核对运算位宽。 | `S0-INDEX` 索引、长度来源 · `S0-WIDTH` 溢出、截断 · `S0-BRANCH` 空值、边界分支 |
| lv1 功能级错误 | 对照同版本接口说明，核对支持的平台、后端、操作、数据表示和明示的拒绝行为。 | `S1-CAPABILITY` 支持范围 · `S1-REPRESENTATION` dtype、布局、ABI · `S1-INPUT` 参数拒绝和错误返回 |
| lv2 指令级错误 | 查实际后端对单次传输、原子操作、等待的要求，算出一条请求的地址、长度、资源和完成范围。 | `S2-ADDRESS` 地址域、MR 范围 · `S2-OPERAND` 单位、单次上限 · `S2-RESOURCE` UB、队列、字段布局 · `S2-COMPLETION` 单次等待的对象与保证 |
| lv3 方案级错误 | 从设计或同版本接口与完整调用链，还原各 PE 的数据归属、先后关系、资源代次及规约顺序。 | `S3-ORDER` 发布、等待与复用 · `S3-LIFETIME` 注册、回滚与释放 · `S3-TOPOLOGY` team、路由与分工 · `S3-ALGORITHM` 集合步骤、中间舍入 |

按第一处能证明的错误选主类。表外原因可沿用通用分类，证据不足时保留待验证项。

| 容易混淆的场景 | 判断依据 |
| --- | --- |
| 长度、路由与拒绝 | 取错长度或 PE 编号归 S0-INDEX，窄化归 S0-WIDTH。范围判断漏掉负索引归 lv0。代码已识别非法输入却返回成功归 S1-INPUT。接口明示排除且没有拒绝或诊断要求的输入，不能仅凭其行为定错。 |
| 单次请求与跨请求顺序 | 操作数超过单次上限归 S2-OPERAND，对端地址重复转换归 S2-ADDRESS，暂存区过小归 S2-RESOURCE。等待与提交的 QP 不一致归 S2-COMPLETION。等对了请求却在等待前覆盖源数据归 S3-ORDER。 |
| 资源复用 | 单次 MR 范围错误归 S2-ADDRESS。需要经由注销、重建、再次使用才会命中旧登记时，归 S3-LIFETIME。写明哪一步释放了什么，哪些状态仍被下一次调用读取。 |
| 参与者与精度 | 后端组合不受支持归 S1-CAPABILITY。多个 PE 争写同一分片归 S3-TOPOLOGY。违反规定的中间累加或舍入顺序归 S3-ALGORITHM。实际传输正确而 golden 取错对端、比较器吞 NaN 或脚本丢退出码，记为验收。 |

## 优先级、报告与复测

优先采用目标仓的分级。仓库未规定时，核心路径大范围损坏数据或整体不可用且无可行规避可建议 P0，正常使用可静默错数、越界写或整组挂起可建议 P1，影响局限且有等价绕行可建议 P2，可核实的轻微诊断偏差可建议 P3。逐条写触发范围和后果。lv0～lv3、条款严重级别和修复优先级分别判断。

PR 和文件检视沿用[通用报告格式](../../steps/common.report-write.md)。在 `problem_desc` 中写明触发条件、预期和实际结果，分类依据和反证记入 `evidence`。注明证据来自源码、Host、编译还是设备实测。统计时区分已确认问题、待验证项和未覆盖路径。同一根因涉及多个入口时列全位置，只计一次。

回放历史问题时固定模型、规则、源码和输入。分别检查修复前、修复后和独立正常对照，先保存原始意见，再统计命中、漏检、误报及证据不足。检出率用命中数除以已核实目标数，有效率用真问题数除以已裁定意见数。已有意见、本轮新增和实际发布分开统计。

## 检视方式

使用现有的 [PR 检视](../../workflows/pr-review.md)、[文件检视](../../workflows/file-review.md)和[快速检视](../../workflows/quick-review.md)入口。检查 SHMEM 通信精度时，按模块做完整检视。单独使用通用的“精度”筛选只会加载算子精度规则。

按文件确认模块归属。例如，随库样例的启动脚本调用了一个没有通信关键词的结果比较器，检视时应提供脚本路径和调用位置，按 SHMEM-4 检查比较结果和退出码。外部算子仅调用通信接口时，不对它套用库实现规则。

在 `ops/ascendc-code-review` 下运行 `python -m unittest discover -s evals -p test_shmem_review.py`，验证规则读取和选规行为。

## 批量评测

在 `evals/reviewer_bench` 下准备样本。将参考报告放在 `samples/`，按 `01_shmem_pr_<PR号>_<提交SHA前12位>.md` 命名。根据要检视的范围选择一种方式。

- **单次提交**用待检提交的 SHA。首次运行先执行 `git clone --bare https://gitcode.com/cann/shmem.git .repos/shmem.git`，再执行 `python scripts/prepare_bench_data.py --reports-dir samples`。
- **完整 PR** 用目标分支与 PR 的共同提交 SHA。执行 `python scripts/quick_prepare_redline.py --reports-dir samples --repo-url shmem:https://gitcode.com/cann/shmem.git --output manifest.json`，默认取 3 个样本，可用 `--top` 调整。

核对 `manifest.json` 中的 `entries`，再运行 `python scripts/gen_bench_config.py --manifest manifest.json`。批量脚本按源码关键词选择候选条款。没有关键词的辅助函数和未纳入清单的启动脚本，需要在 PR 或文件检视中提供模块归属依据再检查。统计覆盖率时，未检视的文件单列。
