---
name: vllm-deploy
description: 在昇腾 950DT-POD 上使用 vLLM-Ascend 部署或迁移 Step5 W4A8 双机 1P1D 服务时使用。适用于 Prefill 与 Decode 分离启动、Mooncake KV 传输验收、代理排障和 AgentX 多轮压测。
---

# 昇腾 950DT-POD 上的 Step5 W4A8 双机 PD 分离部署与 AgentX 压测

在两台昇腾 950DT-POD 机器的 Linux NPU 容器中分别运行 Step5 W4A8 的 Prefill（P）和 Decode（D）实例。代理负责转发请求，Mooncake 负责交接 KV。模板为 P 端配置 TP4 × PP2，为 D 端配置 TP4 × DP2。

本流程使用 Step 团队量化的 Step5 W4A8 权重。持有 W8A8-MXFP8 权重时，请参考 [vLLM-Ascend 的 Step-5-Preview 部署指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/Step-5-Preview.html)。本模板将 `model_kind` 设为 `w4a8`，仅更换权重路径无法切换量化方案。

迁移到其他模型或硬件前，需重新核对分层、并行度、设备映射、算子和连接器。单个推理服务的启动与模型发现使用 `vllm-ascend-server`，常规在线压测与并发寻优使用 `vllm-bench-serve`。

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
| 共享池复用 | 按 [AgentX 指南](references/agentx.md)复用相同前缀并排除本地缓存命中 | 后续请求有可归因的共享 Store 读取和 KV 复用证据。证据不足时单独标记为待验证 |

若仅通过健康检查和短请求，报告“服务可用，KV 交接待验证”。精度验收需双端关闭模拟采样，并对照已知答案。

## 使用 AgentX 回放 Weka 多轮请求

用户要求压测时，按 [AgentX 指南](references/agentx.md)在压测客户端设置代理地址、模型名、tokenizer 和 P/D 指标地址。只需预览时运行 `bash scripts/agentx-profile.sh --print-command` 即可。

1. 用 `--check` 检查代理、模型、tokenizer 和两端指标。先确认短流式请求能返回预期的用量信息。
2. 用 `run` 通过代理回放多轮会话。分别记录预热、正式发压和收尾阶段，区分会话并发数和实际在途请求数。
3. 报告客户端首字延迟（TTFT）和逐 token 延迟（ITL），结合 P 端实际计算的输入吞吐与 D 端 ITL 排查瓶颈。做 A/B 对比时固定回放参数和缓存条件。

## 记录与恢复

- 在用户指定的本地目录保存配置和运行记录。仅在用户要求复用时更新部署档案，记录模型版本、并行度、配置来源、最近验证范围和日志定位方法。换机时重新检查环境相关字段。
- 预检失败时先报告角色、失败阶段和缺少的条件。启动失败时从该角色的 `active.json` 或启动器返回的日志路径定位本轮错误，不清理其他实例。
- 如需回退，仅停止本次启动且已获授权的角色。先停止代理，再停止 P 和 D，最后确认本次新建的 master 无其他使用者才停止。复用的共享 master 保持运行。
- 提交或分享时排除运行记录、请求内容、凭证、本地配置和压测结果。
