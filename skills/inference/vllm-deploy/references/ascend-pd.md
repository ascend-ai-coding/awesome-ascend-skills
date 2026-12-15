# Ascend PD 实机换机与验收

## 迁移与切换

- 在实际启动容器内核对业务 IP、RPC IP 和通信网卡。用两台宿主机的 `ip route get` 检查到对端所走的网卡，再确认容器内可绑定所配地址。分别检查 API、KV、Store 和 metrics 端口。Store 启动后，从 P、D 容器分别验证到同一地址的 TCP 连通性。
- 用模型 safetensors 索引检查所有权重分片和符号链接在两端可读。使用本次生成的启动环境测试实际 Python 的 `ssl`、`acl.rt`、vLLM、Ascend 插件和 Mooncake 导入。覆盖 `PYTHONPATH` 时保留 CANN runtime 已设置的 Python 路径，并核对框架和算子的实际导入位置。
- 替换占卡服务时，以宿主机 `npu-smi info` 的 PID 为起点，通过 `/proc/<PID>/cgroup` 和 `ps -o pid,ppid,pgid,args -p <PID>` 找到容器及服务进程组。环境预检通过后，按已授权范围对该服务组发 TERM，再以 `npu-smi info` 复查卡是否释放。启动目录使用当前运行实例的日志和编译缓存。NFS 清理遇到仍在使用的缓存文件时，可把本次部署的对应缓存目录改名，再让启动器创建新目录。

## 算子与框架兼容

- 为算子 A/B 固定框架、其他算子、模型及启动参数，记录 Indexer 的 Python 绑定、原生 OPP 库和校验值。优先复用已验证的成对产物。先跑一个小型真实 NPU 调用，让 paged 输入覆盖 Decode 路径，并核对进程映射的实际库。
- 遇到 Indexer tiling 或明明传入合法值却收到非法枚举报错时，核对 JIT 编译命令的 include 顺序、`ASCEND_CUSTOM_OPP_PATH`、`LD_LIBRARY_PATH` 和最终映射的库。框架 bootstrap 可能重排 OPP 路径。让指定 Indexer 的头文件和库使用同一 ABI，并在 NPU 初始化前确定生效顺序。
- 如果 MultiConnector 创建子连接器时报 `got multiple values for keyword argument 'engine_id'`，核对连接器配置和本版 vLLM 的参数合并。可尝试先把父连接器的 ID 作为默认值与子配置合并，再把合并后的字典传给构造器，保留子连接器显式的 ID。

## 验收

- 核对 P、D 生效命令中 `--additional-config` 的 `enable_force_eplb=false`。精度验收使用两端的 `accuracy=true` 配置及带预期答案的请求。
- 从 `logs/<角色>/active.json` 定位当前 `server.log`，用同目录的 `launch.sh`、`command.json`、`config.json` 核对生效配置。按权重加载、KV 注册、图捕获和 API 就绪判断启动进度。每次重试检查当前实例的日志。
- P/D 的 `/health` 都返回 200 后启动代理，再核对代理健康状态、模型列表和一次实际推理。验证 KV 交接时使用能形成完整 KV block 的提示词，并比较 Decode 侧 `vllm:mooncake_bytes_transferred_sum` 的前后值。指标缺失或仍为零时，按同一请求 ID 匹配 P 的 KV 交接记录和 D 的 `KV cache transfer` 日志，核对对端 IP 和非零传输字节。`vllm:external_prefix_cache_hits_total` 可作为补充证据。
