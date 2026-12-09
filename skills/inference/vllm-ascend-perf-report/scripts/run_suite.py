#!/usr/bin/env python3
"""One-click entry for the vLLM-Ascend performance report.

Runs the full chain:
  verify_env.sh -> deploy_vllm.sh -> setup_aisbench.py -> run_perf_matrix.py
  -> generate_excel_report.py

Example:
  python3 scripts/run_suite.py --config assets/scenarios.json --out-dir results

The generated Excel keeps the same layout as the version baseline report:
summary sheet with the 19 required metrics plus raw sweep data.
"""
import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = SKILL_DIR / "scripts"


def parse_args():
    p = argparse.ArgumentParser(
        description="一键完成 vLLM-Ascend 性能压测并生成基线格式 Excel"
    )
    p.add_argument("--config", default=str(SKILL_DIR / "assets" / "scenarios.json"))
    p.add_argument("--out-dir", default="results")
    p.add_argument("--image", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--devices", default=None, help="如 0,1")
    p.add_argument("--tp", type=int, default=None)
    p.add_argument("--dp", type=int, default=None)
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--container", default=None)
    p.add_argument("--served-name", default=None)
    p.add_argument("--max-model-len", type=int, default=None)
    p.add_argument("--max-num-seqs", type=int, default=None)
    p.add_argument("--npu-num", type=int, default=None)
    p.add_argument("--python", default=sys.executable, help="宿主机 Python")
    p.add_argument(
        "--python-bin",
        default=None,
        help="容器内 ais_bench venv Python",
    )
    p.add_argument("--tool-dir", default=None)
    p.add_argument("--benchmark-dir", default=None)
    p.add_argument("--dataset-dir", default=None)
    p.add_argument("--work-dir", default=None)
    p.add_argument("--scenario", action="append", default=None)
    p.add_argument("--concurrency", default=None, help="覆盖 sweep，如 2 或 2,4")
    p.add_argument("--data-num", type=int, default=None)
    p.add_argument("--timeout", type=int, default=7200)
    p.add_argument("--deploy-timeout", type=int, default=1200)
    p.add_argument("--slo-ms", type=float, default=None)
    p.add_argument("--skip-warmup", action="store_true")
    p.add_argument("--skip-verify", action="store_true")
    p.add_argument("--skip-deploy", action="store_true")
    p.add_argument("--skip-setup", action="store_true")
    p.add_argument(
        "--rebuild",
        action="store_true",
        help="不重跑压测，从已有 raw.jsonl 重算汇总并生成 Excel",
    )
    p.add_argument("--no-mtp", action="store_true")
    p.add_argument("--no-graph", action="store_true")
    p.add_argument("--report-out", default=None)
    p.add_argument("--title", default="vLLM-Ascend 推理性能测试报告")
    p.add_argument("--dry-run", action="store_true", help="只打印命令，不执行")
    return p.parse_args()


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve(args, cfg):
    model = cfg.get("model", {})
    deploy = cfg.get("deploy", {})
    defaults = cfg.get("defaults", {})
    slo = cfg.get("slo", {})

    image = args.image or deploy.get("image", "quay.io/ascend/vllm-ascend:v0.26.0rc1")
    model_path = args.model or model.get("path")
    served_name = args.served_name or model.get("served_name", "qwen3.8")
    devices = args.devices or deploy.get("devices", "0,1")
    tp = args.tp if args.tp is not None else deploy.get("tp", 2)
    dp = args.dp if args.dp is not None else deploy.get("dp", 1)
    port = args.port if args.port is not None else deploy.get("port", 8000)
    container = args.container or deploy.get("container", "vllm-perf-test")
    max_model_len = (
        args.max_model_len
        if args.max_model_len is not None
        else deploy.get("max_model_len", 262144)
    )
    max_num_seqs = (
        args.max_num_seqs
        if args.max_num_seqs is not None
        else deploy.get("max_num_seqs", 32)
    )
    npu_num = args.npu_num if args.npu_num is not None else tp * dp
    python_bin = (
        args.python_bin
        or defaults.get("python_bin")
        or "/home/weights/venv_aisbench/bin/python3"
    )
    tool_dir = args.tool_dir or "/home/weights/aisbench_auto_tools_prefix"
    benchmark_dir = args.benchmark_dir or "/home/weights/benchmark"
    dataset_dir = args.dataset_dir or "/home/weights/perf_report/dataset"
    work_dir = args.work_dir or "/home/weights/perf_report"
    slo_ms = args.slo_ms if args.slo_ms is not None else slo.get("max", 20)

    out_dir = Path(args.out_dir).expanduser().resolve()
    report_out = (
        Path(args.report_out).expanduser().resolve()
        if args.report_out
        else out_dir / "vllm_ascend_perf_report.xlsx"
    )

    return {
        "image": image,
        "model": model_path,
        "served_name": served_name,
        "devices": devices,
        "tp": tp,
        "dp": dp,
        "port": port,
        "container": container,
        "max_model_len": max_model_len,
        "max_num_seqs": max_num_seqs,
        "npu_num": npu_num,
        "python_bin": python_bin,
        "tool_dir": tool_dir,
        "benchmark_dir": benchmark_dir,
        "dataset_dir": dataset_dir,
        "work_dir": work_dir,
        "slo_ms": slo_ms,
        "out_dir": out_dir,
        "report_out": report_out,
        "config": str(Path(args.config).expanduser().resolve()),
    }


def step(name, cmd, dry_run):
    print(f"\n==> {name}")
    print(f"$ {shlex.join(cmd)}")
    if dry_run:
        return
    result = subprocess.run(cmd, cwd=str(SKILL_DIR))
    if result.returncode != 0:
        print(f"FAIL  {name} (exit {result.returncode})")
        sys.exit(result.returncode)


def can_import(python, module):
    try:
        return (
            subprocess.run(
                [python, "-c", f"import {module}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ).returncode
            == 0
        )
    except OSError:
        return False


def main():
    args = parse_args()
    cfg = load_config(args.config)
    r = resolve(args, cfg)

    if not r["model"]:
        print("FAIL  配置中缺少 model.path，请用 --model 指定")
        return 2

    if not args.dry_run:
        r["out_dir"].mkdir(parents=True, exist_ok=True)
        r["report_out"].parent.mkdir(parents=True, exist_ok=True)

    if args.rebuild:
        args.skip_verify = True
        args.skip_deploy = True
        args.skip_setup = True

    verify = [
        "bash",
        str(SCRIPTS_DIR / "verify_env.sh"),
        "--image", r["image"],
        "--model", r["model"],
        "--tool-dir", r["tool_dir"],
        "--container", r["container"],
        "--port", str(r["port"]),
        "--python-bin", r["python_bin"],
    ]

    deploy = [
        "bash",
        str(SCRIPTS_DIR / "deploy_vllm.sh"),
        "--image", r["image"],
        "--model", r["model"],
        "--devices", r["devices"],
        "--tp", str(r["tp"]),
        "--dp", str(r["dp"]),
        "--port", str(r["port"]),
        "--container", r["container"],
        "--served-name", r["served_name"],
        "--max-model-len", str(r["max_model_len"]),
        "--max-num-seqs", str(r["max_num_seqs"]),
        "--timeout", str(args.deploy_timeout),
    ]
    if args.no_mtp:
        deploy.append("--no-mtp")
    if args.no_graph:
        deploy.append("--no-graph")

    setup = [
        args.python,
        str(SCRIPTS_DIR / "setup_aisbench.py"),
        "--tool-dir", r["tool_dir"],
        "--benchmark-dir", r["benchmark_dir"],
        "--dataset-dir", r["dataset_dir"],
        "--work-dir", r["work_dir"],
        "--model-path", r["model"],
        "--served-name", r["served_name"],
        "--port", str(r["port"]),
        "--container", r["container"],
        "--python-bin", r["python_bin"],
    ]

    matrix = [
        args.python,
        str(SCRIPTS_DIR / "run_perf_matrix.py"),
        "--config", r["config"],
        "--container", r["container"],
        "--python-bin", r["python_bin"],
        "--tool-dir", r["tool_dir"],
        "--out-dir", str(r["out_dir"]),
        "--npu-num", str(r["npu_num"]),
        "--port", str(r["port"]),
        "--image", r["image"],
        "--timeout", str(args.timeout),
        "--slo-ms", str(r["slo_ms"]),
    ]
    for scenario in args.scenario or []:
        matrix.extend(["--scenario", scenario])
    if args.concurrency:
        matrix.extend(["--concurrency", str(args.concurrency)])
    if args.data_num is not None:
        matrix.extend(["--data-num", str(args.data_num)])
    if args.skip_warmup:
        matrix.append("--skip-warmup")
    if args.rebuild:
        matrix.append("--rebuild")

    report_python = [args.python]
    if not args.dry_run and not can_import(args.python, "openpyxl"):
        print("提示: 宿主机 Python 缺少 openpyxl，改用容器内 Python 生成报告")
        report_python = ["docker", "exec", r["container"], r["python_bin"]]

    report = report_python + [
        str(SCRIPTS_DIR / "generate_excel_report.py"),
        "--summary", str(r["out_dir"] / "summary.json"),
        "--raw", str(r["out_dir"] / "raw.jsonl"),
        "--out", str(r["report_out"]),
        "--title", args.title,
    ]

    if not args.skip_verify:
        step("1/5 环境验收", verify, args.dry_run)
    if not args.skip_deploy:
        step("2/5 部署 vLLM-Ascend 服务", deploy, args.dry_run)
    if not args.skip_setup:
        step("3/5 配置 AISBench", setup, args.dry_run)
    step("4/5 执行性能场景矩阵", matrix, args.dry_run)
    step("5/5 生成 Excel 报告", report, args.dry_run)

    if args.dry_run:
        print("\nDRY-RUN 完成：以上命令未执行")
        return 0

    print("\nPASS  性能测试完成")
    print(f"Excel:   {r['report_out']}")
    print(f"Summary: {r['out_dir'] / 'summary.json'}")
    print(f"Raw:     {r['out_dir'] / 'raw.jsonl'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
