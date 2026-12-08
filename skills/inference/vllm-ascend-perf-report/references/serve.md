# vLLM-Ascend 0.26.0（26RR3）服务部署

## 版本说明

“26RR3”按 0.26.0 release 系列理解。公网镜像只有候选版本：

| 镜像 | 说明 |
|------|------|
| `quay.io/ascend/vllm-ascend:v0.26.0rc2` | 0.26.0 最新候选，公网拉取不稳定 |
| `quay.io/ascend/vllm-ascend:v0.26.0rc1` | **本 skill 实测基线**，Qwen3.8-27B-w8a8 已验证 |

国内可用镜像源：

```bash
docker pull quay.nju.edu.cn/ascend/vllm-ascend:v0.26.0rc1   # 已验证；rc2 可替换 tag 但未实测
```

报告元数据必须写明实际使用的镜像 tag，不能只写“26RR3”。

## 官方 A2 启动参数（Qwen3.8-27B-w8a8，TP=2）

来源：vLLM-Ascend 教程 [Qwen3.8-27B](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/Qwen3.8-27B.html) 的 “Atlas 800I A3 / Atlas 800I A2” 小节。官方 A2 示例明确使用 **TP=2**（TP=2/TP=4 的选择是 Atlas 300I Duo 小节，不适用于 A2）。

Docker 设备挂载、驱动目录、`davinci_manager/devmm_svm/hisi_hdc` 与官方 Installation 的 A2 模板一致；`--privileged`、`--shm-size 8g`、`-v /home:/home`、`tee` 日志是为本机实测加的适配。

```bash
docker run -d --name vllm-perf-test \
  --privileged --network host --shm-size 8g \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /home:/home \
  --device /dev/davinci0 --device /dev/davinci1 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1 -e OMP_NUM_THREADS=1 \
  -e HCCL_BUFFSIZE=512 -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  quay.io/ascend/vllm-ascend:v0.26.0rc1 \
  bash --noprofile --norc -c "vllm serve /home/weights/Qwen3.8-27B-w8a8 \
    --host 0.0.0.0 --port 8000 \
    --served-model-name qwen3.8 \
    --quantization ascend \
    --tensor-parallel-size 2 \
    --data-parallel-size 1 \
    --max-num-seqs 32 \
    --max-model-len 262144 \
    --max-num-batched-tokens 16384 \
    --trust-remote-code \
    --allowed-local-media-path / \
    --dtype bfloat16 \
    --reasoning-parser qwen3 \
    --mm-processor-cache-gb 0 \
    --mm-encoder-tp-mode data \
    --mm-processor-cache-type shm \
    --enable-prefix-caching \
    --gpu-memory-utilization 0.85 \
    --speculative-config '{\"method\": \"qwen3_5_mtp\", \"num_speculative_tokens\": 3}' \
    --compilation-config '{\"cudagraph_capture_sizes\": [1,4,8,12,16,20,24,28,32,36,40,44,48,52,56,60,64,68,72,76,80,84,88,92,96,100,104,108,112,116,120,124,128],\"cudagraph_mode\": \"FULL_DECODE_ONLY\"}' \
    --additional-config '{\"enable_cpu_binding\":true}' \
    2>&1 | tee /home/weights/vllm_perf_test.log"
```

官方命令还设置了 `HCCL_OP_EXPANSION_MODE="AIV"`，但文档明确说明“长输入、prefill 为主的负载应去掉，否则会拖慢 prefill”。本 skill 的场景都是 16k~128k 长输入，因此不设置该变量。

关键点：

- `Qwen3.8-27B` 是 `Qwen3_5ForConditionalGeneration` 多模态架构，必须带 `--trust-remote-code`。
- 官方 A2 示例用 `--max-model-len 262144`（模型原生 256k）；本 skill 沿用，128k 场景无需改。
- MTP 投机解码已开启（日志出现 `eagle_head`、`Disabling cascade attention ... speculative decoding`）。
- 图模式为 `FULL_DECODE_ONLY`，启动时捕获 32 个 batch size 的 decode 图；`enable_cpu_binding` 已生效。
- 0.26.0rc1 + TP=2 + 262144 实测：每卡权重约 16.58 GiB，KV cache 约 **879,450 token**，`Maximum concurrency for 262,144 tokens per request: 3.35x`（128k 请求约 6.7 并发）。
- 首轮启动约 226s（含 83s 图编译），日志出现 `Application startup complete` 才算就绪。

## 相对官网的取舍

| 项 | 官网 A2 | 本 skill | 原因 |
|---|---|---|---|
| TP | 2 | 2 | 一致 |
| max-model-len | 262144 | 262144 | 一致 |
| max-num-seqs | 32 | 32 | 一致 |
| MTP / 图模式 / cpu_binding | 开 | 开 | 一致 |
| `HCCL_OP_EXPANSION_MODE` | AIV | 不设置 | 官网注明长输入 prefill 场景应去掉 |
| 镜像 | `-a2` 正式 tag | `v0.26.0rc1` | 公网只有 rc 候选，报告如实标注 |
| 模型来源 | ModelScope id | 本地 `/home/weights/Qwen3.8-27B-w8a8` | 环境已有权重 |

## 健康检查

```bash
curl -s http://127.0.0.1:8000/v1/models
# {"object":"list","data":[{"id":"qwen3.8",...}]}

curl -s http://127.0.0.1:8000/metrics | grep prefix_cache
```

失败时：

```bash
docker logs --tail 100 vllm-perf-test
grep -E "ERROR|Traceback|out of memory" /home/weights/vllm_perf_test.log
```

## 清理

```bash
docker rm -f vllm-perf-test
```
