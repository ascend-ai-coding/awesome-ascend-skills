# 公开验收方法与范围

生产脚本使用 Python 3.9+ 标准库。默认公开验收基于独立构造的合成数据、协议测试与静态检查，不附带真实主机的硬件清单、设备规模、连接关系或 I/O 归属。经材料所有者确认公开范围的预览见 [PR 效果示例](../examples/review-preview/README.md)，实测归一化结果与公开规格示意分别说明来源。

## 离线回归

```bash
python3 scripts/validate_skills.py
python3 -m pytest -q skills/base/ascend-dma-diagnose/tests
```

自动检查覆盖计时与字节算术、ACL ABI、pinned/pageable HD 协议、可见设备重排、非连续 ID、多级 PCI 层级、稀疏 socket、IIO 寄存器适配、型号门控 PMU、缺测/单位/缩放、原始哈希、恢复签名、进程退出竞态、容器传输、CPU 策略恢复、占用冲突处置、fleet barrier/取消/校时/窗口交集，以及 HTML/CSV 注入与图结构保真。

各测试中的设备、编号、状态和数值用于触发明确的边界条件。它们不代表某台机器，也不能用于推算实际配置、物理连线或硬件带宽上限。

## 合成样例

从 skill 目录运行：

```bash
python3 scripts/dma.py replay --input examples/synthetic-demo.json --out runs/synthetic-example
python3 scripts/dma.py report --run runs/synthetic-example
```

`synthetic-demo.json` 中的名称、设备关系和数值均从零构造，没有通过真实机器记录改名得到。离线导入不访问 NPU。结果、receipt 与报告保留 `measurement_kind=synthetic_fixture`、`data_origin=synthetic` 和“合成示例、非实测”标记；演示数据不进入真实硬件因果确认。

检查报告时，核对来源标记、输入算术、缺测状态、搜索/折叠交互和原始记录引用。生成的图只用于验证虚构输入与渲染输出的关系；公开预览按 [publication.md](publication.md) 确认披露范围，不能把私有采集图改名后冒充独立合成数据。

## 硬件验收的使用边界

实际运行需要在用户授权的目标环境中独立验收：核对已有 Runtime/API、映射、设备空闲与 CPU 条件；保存命令、版本、原始样本及内容验证。完整报告和原始证据保存在用户私有目录；经明确授权公开的聚合预览不替代完整硬件验收记录。

PMU 自动适配限于文档中的型号与 format；缺少证据时保留 unknown。BIOS/BMC、精确 pinned 页落点、物理交换 ASIC 边界和 CPU 内部硬件上限各需独立证据。样例或测试通过不替代这些硬件验收。

发布前按 [publication.md](publication.md) 检查文件内容和提交历史。
