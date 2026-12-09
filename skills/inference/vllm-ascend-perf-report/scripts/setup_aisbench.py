#!/usr/bin/env python3
"""写入 aisbench_auto_tools_prefix 的 config.py 并做依赖自检。"""
import argparse
import os
import re
import subprocess
import sys

DEFAULTS = {
    "DATASET_PATH": "/home/weights/perf_report/dataset",
    "WORK_PATH": "/home/weights/benchmark",
    "MODEL_NAME": "qwen3.8",
    "MODEL_PATH": "/home/weights/Qwen3.8-27B-w8a8",
    "HOST_IP": "127.0.0.1",
    "HOST_PORT": "8000",
    "DEFAULT_PERFORMANCE_TEST": "default_perf",
    "OUTPUT_DIR": "/home/weights/perf_report/outputs",
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tool-dir", default="/home/weights/aisbench_auto_tools_prefix")
    p.add_argument("--benchmark-dir", default="/home/weights/benchmark")
    p.add_argument("--dataset-dir", default="/home/weights/perf_report/dataset")
    p.add_argument("--work-dir", default="/home/weights/perf_report")
    p.add_argument("--model-path", default="/home/weights/Qwen3.8-27B-w8a8")
    p.add_argument("--served-name", default="qwen3.8")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", default="8000")
    p.add_argument("--container", default="vllm-perf-test")
    p.add_argument("--python-bin", default="/home/weights/venv_aisbench/bin/python3",
                   help="容器内执行 aisbench 的 Python")
    return p.parse_args()


def update_config(path, values):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    for key, value in values.items():
        replacement = f'{key} = "{value}"'
        pattern = rf"^{re.escape(key)}\s*=.*$"
        text, count = re.subn(pattern, replacement, text, flags=re.M)
        if count == 0:
            text += f"\n{replacement}\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def main():
    args = parse_args()
    failures = []

    for path in [
        os.path.join(args.tool_dir, "aisbench_test.py"),
        os.path.join(args.tool_dir, "config.py"),
        os.path.join(args.tool_dir, "GSM8K.jsonl"),
        os.path.join(args.benchmark_dir, "setup.py"),
    ]:
        if os.path.isfile(path):
            print(f"PASS  {path}")
        else:
            print(f"FAIL  缺失 {path}")
            failures.append(path)

    try:
        os.makedirs(args.dataset_dir, exist_ok=True)
        os.makedirs(os.path.join(args.work_dir, "outputs", "default"), exist_ok=True)
        print(f"PASS  数据集目录 {args.dataset_dir}")
    except OSError as exc:
        print(f"FAIL  创建目录失败: {exc}")
        failures.append(str(exc))

    values = dict(DEFAULTS)
    values.update({
        "DATASET_PATH": args.dataset_dir,
        "WORK_PATH": args.benchmark_dir,
        "MODEL_NAME": args.served_name,
        "MODEL_PATH": args.model_path,
        "HOST_IP": args.host,
        "HOST_PORT": args.port,
        "OUTPUT_DIR": os.path.join(args.work_dir, "outputs", "default"),
    })

    config_path = os.path.join(args.tool_dir, "config.py")
    if os.path.isfile(config_path):
        update_config(config_path, values)
        print(f"PASS  已写入 {config_path}")

    if args.container:
        cmd = (
            f"cd {args.tool_dir} && "
            f"{args.python_bin} -c 'import ais_bench, openpyxl; print(\"PASS deps\")' && "
            "grep -E '^(WORK_PATH|MODEL_NAME|HOST_PORT)' config.py"
        )
        proc = subprocess.run(
            ["docker", "exec", args.container, "bash", "--noprofile", "--norc", "-c", cmd],
            text=True, capture_output=True,
        )
        print((proc.stdout or proc.stderr).strip())
        if proc.returncode != 0:
            failures.append("容器内 ais_bench/openpyxl 自检失败")

    if failures:
        print("\n验证结果: FAIL")
        return 1
    print("\n验证结果: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
