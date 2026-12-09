# ais_bench 压测执行说明

## 安装（在 vLLM 容器内）

推荐在挂载目录创建持久 venv，容器重建后仍可用：

```bash
python3 -m venv --system-site-packages /home/weights/venv_aisbench
/home/weights/venv_aisbench/bin/pip install \
  -r /home/weights/benchmark/requirements/runtime.txt \
  -i https://pypi.tuna.tsinghua.edu.cn/simple
/home/weights/venv_aisbench/bin/pip install "pyarrow==15.0.2" \
  -i https://pypi.tuna.tsinghua.edu.cn/simple
/home/weights/venv_aisbench/bin/pip install -e /home/weights/benchmark --no-deps \
  -i https://pypi.tuna.tsinghua.edu.cn/simple
/home/weights/venv_aisbench/bin/python3 -c "import ais_bench, openpyxl; print('PASS')"
```

`--system-site-packages` 用于复用镜像内的 transformers/torch；`runtime.txt` 必须装全，否则 `ais_bench` CLI 会缺 `mmengine`、`typer` 等模块。`runtime.txt` 固定 `numpy<2`，最新 `pyarrow` 又要求 `numpy>=2`，必须降级到 `pyarrow==15.0.2`，否则 `import datasets` 直接失败。`aisbench_test.py` 通过 PATH 调用 `ais_bench` 命令，运行时必须把 venv 的 `bin` 加进 PATH（`run_perf_matrix.py` 已处理）。

ais_bench 只支持 Python 3.10/3.11/3.12；vLLM-Ascend 容器自带 3.12，可直接安装。

## aisbench_auto_tools_prefix 配置

`setup_aisbench.py` 会改写 `config.py` 中以下字段：

| 字段 | 取值 |
|------|------|
| `DATASET_PATH` | `<work>/dataset`（需提前创建） |
| `WORK_PATH` | `<benchmark>`（ais_bench 源码目录） |
| `MODEL_NAME` | 服务的 `--served-model-name`，如 `qwen3.8` |
| `MODEL_PATH` | 权重目录，用于加载 tokenizer |
| `HOST_IP` / `HOST_PORT` | `127.0.0.1` / 服务端口 |
| `OUTPUT_DIR` | `<work>/outputs` |
| `POD_INFO` | 默认空，使用 `HOST_IP:HOST_PORT` |

## 数据集生成

工具按需自动生成 GSM8K 格式数据集：

- 普通场景：输入按 `input_len` 重复/截取 GSM8K 文本。
- prefix 场景：前缀 = 一条 GSM8K 数据重复到 `input_len * repeat_rate`，每条请求共享同一前缀，后缀随机；完整输入 = 前缀 + 3 个随机 token + 后缀。
- `repeat_rate 0.9` 表示每条请求前 90% 是共享前缀；首条请求仍会 miss，冷启动命中率上限是 `0.9 × (N-1)/N`。
- `prefix_num` 是前缀种类数；`dp` 是数据并行域数量，需与部署一致，否则某些 dp 域命中率偏低。
- 数据集按 `input_len + data_num` 命名并缓存在 `DATASET_PATH`，重复使用前先确认文件未被旧参数污染。

## 单次压测命令

普通场景：

```bash
python3 aisbench_test.py \
  --input_len 16384 --output_len 1024 --data_num 64 \
  --concurrency 32 --request_rate 0 \
  --npu_num 2
```

prefix cache 场景：

```bash
python3 aisbench_test.py \
  --input_len 131072 --output_len 1024 --data_num 16 \
  --concurrency 4 --request_rate 0 \
  --npu_num 2 \
  --dataset_type prefix_cache \
  --repeat_rate 0.9 --prefix_num 1 --prefix_test --dp 1
```

## 输出与字段陷阱

工具把结果追加到当前目录 `aisbench_result.csv`：

| CSV 列 | 实际含义 |
|--------|----------|
| `current_time` | 本行写入时间 |
| `input_len` | **每请求平均输入 token 数**（含 chat template，如 16384 配置对应 16436） |
| `output_len` | **每请求平均输出 token 数**（如 1024） |
| `total_req` | 总请求数 |
| `max_cc` | 配置的最大并发 |
| `cc` | 实际系统并发 |
| `rr` | 请求频率，0 表示闭环压满 |
| `TTFT avg` / `TTFT P90` | 首 token 延迟（ms） |
| `TPOT avg` / `TPOT SLO_P90` | 每 token 延迟（ms） |
| `E2E_time` | 压测总时长（s） |
| `input_token_throughput` | 输入吞吐（tok/s） |
| `output_throughput` | 输出吞吐（tok/s） |
| `E2E_throughput` | 输入+输出总吞吐（tok/s） |
| `single_E2E_throughput` | 单卡总吞吐（tok/s） |
| `qps` | 请求吞吐 |

`99999` / `9999` 是解析失败的哨兵值，出现即视为无效行，必须查 `aisbench.log`。

## prefix 命中率测量

工具日志里的命中率只打印不回写 CSV，本 skill 用 `/metrics` 差分测量：

```bash
curl -s http://127.0.0.1:8000/metrics | grep -E 'vllm:prefix_cache_(queries|hits)_total'
```

- 压测前记录 `queries` / `hits` 总和；
- 压测后再取一次；
- `实测命中率 = Δhits / Δqueries`（`queries=0` 时记为 0）；
- 配置命中率与实际命中率同时写入报告。

> 冷启动上限：`repeat_rate × (N-1)/N`。N=8 时 90% 前缀的上限是 78.75%，实测 77.89%/78.97% 属正常；N=32 复测为 84.28%/85.45%。详见 `report-spec.md`。

## 结果验证

```bash
tail -1 aisbench_result.csv
# 期望：qps > 0，且 TTFT/TPOT 不是 99999

grep -E "TTFT|TPOT|Total Requests|Throughput" aisbench_all.log | tail -20
```
