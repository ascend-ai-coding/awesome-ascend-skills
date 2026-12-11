---
name: ascend-env-doctor
description: 昇腾 NPU 环境一致性体检技能。一次性收集驱动、固件、CANN、torch_npu 版本与环境变量配置，检查版本配套一致性和设备可见性，定位 undefined symbol、device not found、bitfile mismatch 等环境类故障。当用户报环境相关错误、要求检查环境、询问版本配套关系、或新机器交付验收时使用。触发关键词：环境检查、版本配套、驱动版本、CANN 版本、torch_npu 版本、undefined symbol、device not found。
---

# 昇腾 NPU 环境一致性体检

## 功能概述

以只读方式对当前机器做一次环境体检，输出结构化的体检报告：版本清单、配套一致性判断、设备可用性结论和故障定位建议。**只检查，不安装、不修复、不升级**——修复动作交给对应的专用 skill 或用户手动执行。

## 适用场景与边界

**用本 skill：**

- 程序报 `undefined symbol`、`libascendcl.so not found` 等疑似 CANN 配套问题
- `torch.npu.is_available()` 返回 False 或报 device not found
- 新机器 / 新容器交付，验收环境是否可用
- 升级驱动或 CANN 后确认版本状态

**不用本 skill：**

- 需要安装或迁移 torch_npu → 用 `torch_npu` skill
- 想了解某条 npu-smi 命令的详细用法 → 用 `npu-smi` skill
- 硬件压力测试、带宽测试、卡复位 → 用 `ascend-dmi` skill
- AscendC 算子开发环境专项检查 → 用 `ascendc-env-check`（外部同步 skill）

## Quick Start

按顺序执行以下检查，全部命令只读、无副作用。

### 1. 驱动与固件

```bash
# 设备清单与健康状态（正常应列出所有 NPU，Health 列为 OK）
npu-smi info

# 驱动版本
cat /usr/local/Ascend/driver/version.info

# 固件版本（Software Version / Firmware Version 字段）
npu-smi info -t board -i 0
```

### 2. CANN

```bash
# 已安装的 CANN 版本目录
ls /usr/local/Ascend/ascend-toolkit/

# 当前生效版本信息
cat /usr/local/Ascend/ascend-toolkit/latest/ascend_toolkit_install.info

# 环境变量是否指向正确版本
env | grep -i ascend
echo $ASCEND_HOME_PATH
```

### 3. torch_npu

```bash
python -c "
import torch, torch_npu
print('torch      :', torch.__version__)
print('torch_npu  :', torch_npu.__version__)
print('npu available:', torch.npu.is_available())
print('device count :', torch.npu.device_count())
"
```

### 4. 运行时最小验证

```bash
python -c "
import torch, torch_npu
x = torch.randn(2, 3).npu()
y = (x @ x.T).cpu()
print('tensor compute OK:', y.shape)
"
```

## 体检报告模板

汇总以上结果，按此结构输出：

```text
| 检查项         | 结果 |
|---------------|------|
| 驱动版本       | x.x.x |
| 固件版本       | x.x.x |
| CANN 版本      | x.x.RCxxx |
| torch 版本     | x.x.x |
| torch_npu 版本 | x.x.x |
| 设备数量/健康  | 8 卡 / 全部 OK |
| ASCEND_HOME_PATH | /usr/local/Ascend/ascend-toolkit/latest |
| 最小张量运算   | 通过/失败 |
```

**配套一致性判断**：驱动、固件、CANN、torch_npu 四者的配套关系随版本演进变化，不要凭记忆断言具体组合是否兼容。结论给出两种之一：

1. 三方版本号均与官方发布说明一致，且最小张量运算通过 → 环境体检通过
2. 存在版本不一致或运算失败 → 给出失败签名，并引导用户对照官方「CANN 与 torch_npu 版本配套表」（torch_npu 仓库 README / CANN 发行说明）确认后再修复

## 常见故障签名速查

| 现象 | 高概率原因 | 下一步 |
|------|-----------|--------|
| `undefined symbol` / import torch_npu 报错 | torch_npu 与 CANN 版本不配套 | 核对配套表，重装匹配版本 |
| `libascendcl.so not found` | 未 source set_env.sh 或 LD_LIBRARY_PATH 缺失 | `source set_env.sh` 后复测 |
| `is_available()` False / device not found | 驱动未加载、容器未挂载设备、或被可见性变量过滤 | 检查 `npu-smi info`；容器场景确认已挂载设备与 `/usr/local/Ascend/driver`；检查 `ASCEND_RT_VISIBLE_DEVICES` |
| 部分卡可见部分不可见 | `ASCEND_RT_VISIBLE_DEVICES` 设置了子集 | 确认变量取值是否符合预期 |
| 设备 Health 非 OK | 硬件或固件异常 | 引导 `ascend-dmi` 做硬件诊断 |
| 运行报 bitfile / firmware mismatch | 固件与驱动版本不配套 | 升级固件至与驱动配套版本（交由用户或专用工具执行） |

## 容器场景补充

容器内体检时额外确认：

```bash
# 设备是否挂载进容器
ls /dev/davinci* 2>/dev/null

# 驱动目录是否挂载
ls /usr/local/Ascend/driver/version.info
```

容器内没有驱动安装包是正常的（驱动属于宿主机），但必须能看到宿主机驱动目录，否则运行时无法初始化设备。
