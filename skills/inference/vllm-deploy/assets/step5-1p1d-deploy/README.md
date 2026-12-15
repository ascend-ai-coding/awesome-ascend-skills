# 昇腾 950DT-POD 上的 Step5 W4A8 双机 1P1D 部署

在两台昇腾 950DT-POD 机器上分别准备安装了 vLLM-Ascend 和配套算子的 Linux NPU 容器。P 机运行 Prefill，D 机运行 Decode。代理通常放 P 机，也可以运行在能访问两个后端的容器。Mooncake master 可以复用，或在目标环境单独启动。服务验收后可按 [AgentX 多轮压测指南](../../references/agentx.md)回放请求。

这是一个针对 Step5 W4A8 的示例。启动前需准备 Python 3.10+、Bash、兼容的模型插件及算子环境。代理需 FastAPI、httpx 与 uvicorn。示例会加载本地环境脚本并使用 `--trust-remote-code`，仅使用可信配置、模型及依赖。代理默认在本机监听，仅供受控网络中的部署验证使用。

模板按 P 端 TP4 × PP2、D 端 TP4 × DP2 配置，两端各用 8 张卡。多级 PP 的层数校验针对 92 层模型。部署其他结构前需要调整校验规则、投影布局和连接器兼容项。模板默认开启精度模式、关闭强制路由和自动清理缓存。关闭精度模式后示例将使用 synthetic MTP，输出不可用于精度验收。

无需 NPU 即可检查四个角色的命令渲染和异常配置处理。在此目录执行 `python3 -m unittest test_deploy`。测试使用占位主机名，不连接后端。

## 1. 为每台容器填写配置

把 `assets/step5-1p1d-deploy` 目录复制到每台容器，首次配置时在其父目录执行以下命令。若已有本地配置，保留该文件并核对差异。

```bash
cd step5-1p1d-deploy
cp -n config.json config.local.json
CONFIG=config.local.json
npu-smi info
ip -br addr
```

`config.json` 是模板。待确认的机器参数使用 `null`。端口和调度参数的初始值也在 JSON 中，可按实际部署调整。新开终端执行命令时，先重新设置 `CONFIG`。

| 要配置的内容 | 字段和填写方式 |
| --- | --- |
| 两个后端及代理的地址 | 两边配置应引用同一对后端。填 `p_services[0].ip/rpc_ip`、`d.ips[0]/rpc_ips[0]` 和各角色 `comm_iface`。业务 IP 和 RPC IP 需要能在对应容器绑定。从代理能访问 P、D 的 API。若需限定代理监听地址，修改 `proxy.host`。 |
| 端口和 Store | 配置 P、D 的 `api_port`、`kv_port`、`hccl_base_port`、D 的 `dp_rpc_port` 和 `proxy.port`。使用同一个 `store_master_address`（主机和端口）。新启动 master 时，另检查 `store_master_metrics_port` 是否空闲。 |
| NPU 与并行度 | P 填 `tensor_parallel_size`、`pipeline_parallel_size`、`visible_devices`，使 TP×PP 等于卡号数。P 有多级 PP 时填 `pp_partition`，例如原模型的两级各 46 层可写 `"46,46"`。D 填 `tensor_parallel_size`、`data_parallel_size`、`visible_devices`，使 TP×DP 等于卡号数。卡号是 JSON 整数数组。 |
| 模型和运行时 | 每台容器独立填写 `model_path`、`runtime_env`、`python_bin` 和 `install_root`。两机可以挂载到不同路径，权重和 tokenizer 要一致，同时保持 `served_model_name` 一致。 |
| 源码、算子和库 | 如与 `install_root` 下布局不同，填写 `ascend_source_root`、`vllm_core_root`、`union_env`、`indexer_activate`。可按需配置 `ld_library_prepend`、`env_extra.STEP_KERNEL_NATIVE_HOME`、`env_extra.STEP_KERNEL_NATIVE_PROFILE` 及 `ascend_local_comm_res`。 |
| 调度和验收模式 | 两角色的 `max_num_seqs` 可独立调整。首次试跑沿用 `additional_config_extra={}`。P/D 默认设 `force_eplb=false`。精度验收时，两机同步设 `accuracy=true` 并重启，以禁用 synthetic MTP3 和使用 eager。 |

模型路径和依赖路径按每台实际环境填写。配置中省略的源码和激活脚本路径会从本机 `install_root` 推导，依次为 `code/vllm-ascend`、`code/vllm-core`、`union_env.sh`、`indexer/activate.sh`。若开启 CPU 绑核，分别按本机填写 `cpu_affinity` 下的 `api_cpus`、`core_cpus`、`mc_cpus`、`phase1_cpus` 和 `device_cpus`。

从旧配置迁移时，将 P/D 的 `force_eplb` 都设为 `false`，并清理 `additional_config_extra.enable_force_eplb` 中的覆盖。

按角色生成预览。检查 P、D 的 `--additional-config` 都带有 `enable_force_eplb=false`。预览只渲染命令，启动阶段再加载目标容器环境。

```bash
# P 和代理机
python3 deploy.py --config "$CONFIG" preview p0
python3 deploy.py --config "$CONFIG" preview proxy

# D 机
python3 deploy.py --config "$CONFIG" preview d0
```

## 2. 确定使用哪个 Mooncake master

复用已有 master 时，在它所在机确认监听进程和端口，例如 `ss -lntp`。两机填写同一个地址，再分别执行：

```bash
python3 deploy.py --config "$CONFIG" check-master
```

若需新启动，在配置为 master 地址的容器执行。加载 `runtime_env` 后需要能找到 `mooncake_master`：

```bash
python3 deploy.py --config "$CONFIG" preview master
python3 deploy.py --config "$CONFIG" start master
python3 deploy.py --config "$CONFIG" check-master
```

`check-master` 检查 TCP 连通性。进程身份由 master 所在机确认。P 和 D 均可连接后，继续启动后端。

## 3. 启动 P、D 和代理

启动命令先检查运行环境、地址和依赖。要单独做预检，可把 `start` 换成 `preflight`。

```bash
# P 机
python3 deploy.py --config "$CONFIG" start p0

# D 机
python3 deploy.py --config "$CONFIG" start d0
```

在代理所在容器等待两个后端就绪，再启动代理：

```bash
python3 deploy.py --config "$CONFIG" wait-backends --timeout 1800 &&
  python3 deploy.py --config "$CONFIG" start proxy
```

## 4. 验收和查看日志

代理开始监听后，在其所在容器执行：

```bash
python3 deploy.py --config "$CONFIG" verify
```

它会检查 P、D 的 `/health`、代理的 `/healthcheck` 和 `/v1/models`，并通过代理发一次短推理请求。从其他机器验收时可添加 `--proxy-host <代理实际IP>`。结合 P、D 日志确认本次请求的 KV 交接。配置变更后还需实机验证硬件、并行度及 KV 兼容性。

在对应容器用 `python3 deploy.py status <角色>` 查看运行记录。日志位于 `logs/<角色>/<运行目录>/server.log`，同目录保存生效的 `launch.sh`、`config.json` 和 `command.json`。停止时在对应机器用 `python3 deploy.py stop <角色>`，顺序为代理、P/D、由本次部署启动且已无使用者的 master。默认保留编译缓存。只有显式启用 `clear_cache_before_start` 才会清理当前角色的缓存并保留 `torch-extensions`。

这个包包含启动器、配置模板和预检脚本。权重、CANN/HCCL、vLLM core、Ascend 插件、Mooncake、Indexer、Union OPP 和 Step Kernel 由目标容器提供。

运行目录包含生效配置与命令快照，请限制访问，不在配置或 `env_extra` 中保存密钥。代理改编自 [vLLM 示例](https://github.com/vllm-project/vllm/blob/main/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py)，沿用 [Apache License 2.0](LICENSE.proxy)，增加会话亲和性和跨进程调度，使用静态后端列表。
