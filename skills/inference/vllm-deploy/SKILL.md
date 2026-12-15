---
name: vllm-deploy
description: 在昇腾上部署或迁移 vLLM-Ascend 双机 1P1D 服务时使用。适用于 Prefill 与 Decode 分离启动、Mooncake KV 传输验收、代理排障和 AgentX 压测准备。
---

# vLLM-Ascend 双机 PD 分离部署

将一个 Prefill（P）实例和一个 Decode（D）实例部署到不同的 Linux NPU 容器，代理负责转发请求，Mooncake 负责交接 KV。交付时分别说明服务可用性、KV 传输证据和未验证项。

本技能提供 **Step5 W4A8** 的启动示例。其他模型可复用检查流程，需按实际版本替换模型、并行、算子和连接器参数。单个推理服务的启动与模型发现使用 `vllm-ascend-server`，常规在线压测与并发寻优使用 `vllm-bench-serve`。

## 快速开始

示例请求：“准备双机 1P1D 部署，先检查环境并预览各角色命令，暂不启动。”

1. 读[部署手册](assets/step5-1p1d-deploy/README.md)和[换机与验收清单](references/ascend-pd.md)。确认目标容器、模型、预期并行度、已有服务和本次操作范围。只要求方案或预览时，不改动运行中的服务。
2. 将整个 `assets/step5-1p1d-deploy` 目录复制到对应容器的独立工作目录。每台机器各用一份 `config.local.json`，按[配置模板](assets/step5-1p1d-deploy/config.json)填写本机路径、网卡和两端拓扑。保持两端模型、分词器、层切分、KV 格式、块大小和 Store 地址一致。
3. 在目标容器中从部署目录预览角色命令。缺少必填项时按报错补全。用实际安装版本的帮助信息核对 CLI 参数和插件能力。

```bash
# 在 P 容器执行
python3 deploy.py --config config.local.json preview p0
# 在 D 容器执行
python3 deploy.py --config config.local.json preview d0
```

## 启动与验收

| 阶段 | 操作 | 继续条件 |
| --- | --- | --- |
| 环境 | 核对 NPU 占用、设备映射、运行时、权重和算子依赖，检查监听端口 | 设备和端口可用，实际命令中强制专家均衡关闭 |
| Store | 确认已有 master 身份，或按授权启动新 master | P、D 分别通过 `check-master` |
| 后端 | 分别执行 `preflight p0` 和 `preflight d0`，再在各自容器启动对应角色 | 代理所在容器执行 `wait-backends` 成功 |
| 代理 | 预检并启动 `proxy`，执行 `verify` | 模型列表匹配且推理返回有效内容 |
| KV 交接 | 发送能形成完整 KV 块的新请求，关联 P 和 D 的请求标识 | D 侧有对应的非零传输记录，或隔离请求窗口内存在可归因的传输指标增量 |

若仅通过健康检查和短请求，报告“服务可用，KV 交接待验证”。精度验收需双端关闭模拟采样，并对照已知答案。只有用户要求压测时才按 [AgentX 指南](references/agentx.md)配置负载，先预览命令和检查依赖。

## 记录与恢复

- 在用户指定的本地目录保存配置和运行记录。仅在用户要求复用时更新部署档案，记录模型版本、并行度、配置来源、最近验证范围和日志定位方法。换机时重新检查环境相关字段。
- 预检失败时先报告角色、失败阶段和缺少的条件。启动失败时从该角色的 `active.json` 或启动器返回的日志路径定位本轮错误，不清理其他实例。
- 如需回退，仅停止本次启动且已获授权的角色。先停止代理，再停止 P 和 D，最后确认本次新建的 master 无其他使用者才停止。复用的共享 master 保持运行。
- 提交或分享时排除运行记录、请求内容、凭证、本地配置和压测结果。
