#!/usr/bin/env python3
"""按场景矩阵执行 aisbench 并发扫描，按 TPOT SLO 选点并汇总结果。"""
import argparse
import csv
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import time
import urllib.request
from datetime import datetime

SENTINEL = {9999, 99999}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="assets/scenarios.json")
    p.add_argument("--container", default="vllm-perf-test",
                   help="为空则直接在宿主机执行")
    p.add_argument("--python-bin", default=None,
                   help="执行 aisbench 的 Python，默认取 scenarios.json defaults.python_bin")
    p.add_argument("--tool-dir", default="/home/weights/aisbench_auto_tools_prefix")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--npu-num", type=int, default=2)
    p.add_argument("--port", default="8000")
    p.add_argument("--scenario", action="append", default=None)
    p.add_argument("--concurrency", default=None,
                   help="逗号分隔的并发点，覆盖场景 sweep，用于单点复测，如 2 或 1,2")
    p.add_argument("--data-num", type=int, default=None)
    p.add_argument("--timeout", type=int, default=7200)
    p.add_argument("--slo-ms", type=float, default=None)
    p.add_argument("--image", default=None, help="写入报告元数据的镜像 tag")
    p.add_argument("--skip-warmup", action="store_true")
    p.add_argument("--keep-dataset", action="store_true",
                   help="复用已有数据集（默认每个并发点重建，避免 prefix cache 跨轮命中污染）")
    p.add_argument("--rebuild", action="store_true",
                   help="不重跑压测，仅从已有 raw.jsonl + 日志重算汇总")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def fnum(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def metrics_snapshot(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except Exception:
        return None
    queries = hits = 0.0
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name = line.split("{", 1)[0].strip()
        parts = line.rsplit(None, 1)
        if len(parts) != 2:
            continue
        value = fnum(parts[1])
        if value is None:
            continue
        if name == "vllm:prefix_cache_queries_total":
            queries += value
        elif name == "vllm:prefix_cache_hits_total":
            hits += value
    return {"queries": queries, "hits": hits}


def config_value(tool_dir, key):
    path = os.path.join(tool_dir, "config.py")
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith(f"{key} ="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def fresh_dataset(scenario, data_num, tool_dir):
    """删除普通场景的缓存数据集，强制重新随机生成，避免跨并发点 prefix 命中。"""
    if scenario.get("prefix_cache"):
        return
    dataset_dir = config_value(tool_dir, "DATASET_PATH")
    model_path = config_value(tool_dir, "MODEL_PATH")
    if not dataset_dir or not model_path:
        return
    base_name = os.path.basename(os.path.normpath(model_path))
    path = os.path.join(dataset_dir, f"GSM8K-in{scenario['input_len']}-num{data_num}-{base_name}.jsonl")
    if os.path.isfile(path):
        os.remove(path)
        print(f"  已清理旧数据集 {os.path.basename(path)}")


def last_csv_row(path):
    if not os.path.isfile(path):
        return None
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows[-1] if rows else None


def build_bench_args(scenario, concurrency, data_num, request_rate, npu_num, python_bin):
    args = [
        python_bin, "aisbench_test.py",
        "--input_len", str(scenario["input_len"]),
        "--output_len", str(scenario["output_len"]),
        "--data_num", str(data_num),
        "--concurrency", str(concurrency),
        "--request_rate", str(request_rate),
        "--npu_num", str(npu_num),
    ]
    if scenario.get("prefix_cache"):
        args += [
            "--dataset_type", "prefix_cache",
            "--repeat_rate", str(scenario.get("repeat_rate", 0.9)),
            "--prefix_num", str(scenario.get("prefix_num", 1)),
            "--dp", str(scenario.get("dp", 1)),
        ]
        if scenario.get("prefix_test", True):
            args.append("--prefix_test")
    return args


def run_once(bench_args, log_path, tool_dir, container, timeout, dry_run, python_bin=None):
    if dry_run:
        print("DRY-RUN:", " ".join(shlex.quote(a) for a in bench_args))
        return 0
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    # aisbench_test.py 会调用 ais_bench CLI，必须把 venv/bin 放进 PATH
    prefix = ""
    if python_bin:
        prefix = f"export PATH={shlex.quote(os.path.dirname(python_bin))}:$PATH; "
    inner = prefix + f"cd {shlex.quote(tool_dir)} && " + " ".join(shlex.quote(a) for a in bench_args)
    inner += f" > {shlex.quote(log_path)} 2>&1"
    if container:
        cmd = ["docker", "exec", container, "bash", "--noprofile", "--norc", "-c", inner]
        proc = subprocess.run(cmd, timeout=timeout)
    else:
        proc = subprocess.run(inner, shell=True, timeout=timeout)
    return proc.returncode


def to_record(scenario, concurrency, row, before, after, args, log_path):
    def val(key):
        return fnum(row.get(key)) if row else None

    total_req = val("total_req") or 0
    # 注意：csv 的 input_len / output_len 是每条请求的平均长度（含 chat template），不是总量
    len_in = val("input_len")
    len_out = val("output_len")
    tpot_avg = val("TPOT avg")
    status = "ok"
    if row is None or tpot_avg is None or tpot_avg in SENTINEL or (val("qps") or 0) in SENTINEL:
        status = "invalid"

    hit_rate = None
    if before and after:
        dq = after["queries"] - before["queries"]
        dh = after["hits"] - before["hits"]
        if dq > 0:
            hit_rate = round(dh / dq * 100, 2)

    return {
        "scenario_id": scenario["id"],
        "context": scenario["context"],
        "concurrency": concurrency,
        "configured_hit_rate": round(scenario.get("repeat_rate", 0) * 100, 1)
        if scenario.get("prefix_cache") else 0.0,
        "measured_hit_rate": hit_rate,
        "total_req": int(total_req),
        "avg_input": round(len_in) if len_in else 0,
        "avg_output": round(len_out) if len_out else 0,
        "max_cc": int(val("max_cc") or concurrency),
        "cc": val("cc") or concurrency,
        "rr": val("rr") or 0,
        "ttft_avg": val("TTFT avg"),
        "ttft_p90": val("TTFT P90"),
        "tpot_avg": tpot_avg,
        "tpot_p90": val("TPOT SLO_P90"),
        "e2e_s": val("E2E_time"),
        "input_tp": val("input_token_throughput"),
        "output_tp": val("output_throughput"),
        "e2e_tp": val("E2E_throughput"),
        "single_input_tp": round(val("input_token_throughput") / args.npu_num, 2)
        if val("input_token_throughput") is not None else None,
        "single_e2e_tp": val("single_E2E_throughput"),
        "qps": val("qps"),
        "status": status,
        "slo_ok": bool(status == "ok" and tpot_avg is not None and tpot_avg <= args.slo_ms),
        "log": log_path,
    }


def parse_log_lengths(log_path):
    """从单次压测日志中取最后一段 Benchmark 统计的 InputTokens / OutputTokens（每请求平均）。"""
    if not log_path or not os.path.isfile(log_path):
        return None, None
    len_in = len_out = None
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if "InputTokens" in line:
                nums = re.findall(r"\d+\.\d+", line)
                if nums:
                    len_in = float(nums[0])
            elif "OutputTokens" in line:
                nums = re.findall(r"\d+\.\d+", line)
                if nums:
                    len_out = float(nums[0])
    return len_in, len_out


def rebuild(args):
    """不重跑压测，修正/重算 raw.jsonl 与 summary.json。"""
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    slo_ms = args.slo_ms if args.slo_ms is not None else float(cfg["slo"]["max"])

    raw_path = os.path.join(args.out_dir, "raw.jsonl")
    if not os.path.isfile(raw_path):
        print("未找到 raw.jsonl:", raw_path)
        return 2
    with open(raw_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    for record in records:
        len_in, len_out = parse_log_lengths(record.get("log"))
        if len_in is not None:
            record["avg_input"] = round(len_in)
        if len_out is not None:
            record["avg_output"] = round(len_out)
        record["slo_ok"] = bool(
            record.get("status") == "ok"
            and record.get("tpot_avg") is not None
            and record["tpot_avg"] <= slo_ms
        )

    groups = {}
    for record in records:
        groups.setdefault(record["scenario_id"], []).append(record)

    summary_rows = []
    for scenario in cfg["scenarios"]:
        recs = groups.get(scenario["id"])
        if not recs:
            continue
        valid = [r for r in recs if r["status"] == "ok" and r["tpot_avg"] is not None]
        ok_rows = [r for r in valid if r["tpot_avg"] <= slo_ms]
        if ok_rows:
            selected = max(ok_rows, key=lambda r: (r["max_cc"], r["qps"] or 0))
        elif valid:
            selected = min(valid, key=lambda r: r["max_cc"])
        else:
            selected = dict(recs[0], status="invalid")
        summary_rows.append({
            "scenario_id": scenario["id"],
            "context": scenario["context"],
            "selected": selected,
            "sweep": recs,
            "slo_met": bool(ok_rows),
        })

    summary_path = os.path.join(args.out_dir, "summary.json")
    metadata = {}
    if os.path.isfile(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            metadata = json.load(f).get("metadata", {})
    metadata["slo_ms"] = slo_ms

    with open(raw_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"metadata": metadata, "scenarios": summary_rows}, f,
                  ensure_ascii=False, indent=2)
    print("已重建:", raw_path, summary_path)
    return 0


def main():
    args = parse_args()
    if args.rebuild:
        return rebuild(args)
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    slo_ms = args.slo_ms if args.slo_ms is not None else float(cfg["slo"]["max"])
    args.slo_ms = slo_ms
    request_rate = cfg.get("defaults", {}).get("request_rate", 0)
    warmup = cfg.get("defaults", {}).get("warmup", True) and not args.skip_warmup
    python_bin = args.python_bin or cfg.get("defaults", {}).get("python_bin", "python3")
    deploy = cfg.get("deploy", {})

    scenarios = cfg["scenarios"]
    if args.scenario:
        wanted = set(args.scenario)
        scenarios = [s for s in scenarios if s["id"] in wanted]
        if not scenarios:
            print("未找到指定场景:", ",".join(args.scenario))
            return 2

    if args.concurrency:
        points = [int(x) for x in args.concurrency.split(",") if x.strip()]
        scenarios = [dict(s, sweep=points) for s in scenarios]

    os.makedirs(args.out_dir, exist_ok=True)
    log_dir = os.path.join(args.out_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    csv_path = os.path.join(args.tool_dir, "aisbench_result.csv")

    raw_path = os.path.join(args.out_dir, "raw.jsonl")
    raw_records = []
    summary_rows = []

    for scenario in scenarios:
        print(f"\n=== 场景 {scenario['id']} ({scenario['context']}) ===")
        data_num = args.data_num or scenario.get("data_num", cfg.get("defaults", {}).get("data_num", 32))

        if warmup:
            if not args.keep_dataset:
                fresh_dataset(scenario, 2, args.tool_dir)
            wargs = build_bench_args(scenario, min(scenario["sweep"]), 2, request_rate,
                                     args.npu_num, python_bin)
            wlog = os.path.join(log_dir, f"{scenario['id']}_warmup.log")
            print("预热:", " ".join(wargs[:8]), "...")
            try:
                run_once(wargs, wlog, args.tool_dir, args.container, args.timeout,
                         args.dry_run, python_bin)
            except subprocess.TimeoutExpired:
                print("WARN 预热超时")

        records = []
        for concurrency in scenario["sweep"]:
            bench_args = build_bench_args(scenario, concurrency, data_num, request_rate,
                                          args.npu_num, python_bin)
            log_path = os.path.join(log_dir, f"{scenario['id']}_cc{concurrency}.log")
            print(f"  cc={concurrency}: ", end="", flush=True)
            if not args.keep_dataset:
                fresh_dataset(scenario, data_num, args.tool_dir)
            before = metrics_snapshot(args.port)
            started = time.time()
            try:
                code = run_once(bench_args, log_path, args.tool_dir, args.container,
                                args.timeout, args.dry_run, python_bin)
            except subprocess.TimeoutExpired:
                code = 124
                print("TIMEOUT", end=" ")
            after = metrics_snapshot(args.port)
            row = None if (args.dry_run or code != 0) else last_csv_row(csv_path)
            record = to_record(scenario, concurrency, row, before, after, args, log_path)
            record["exit_code"] = code
            if code != 0 and record["status"] == "ok":
                record["status"] = "error"
                record["slo_ok"] = False
            record["elapsed_s"] = round(time.time() - started, 1)
            records.append(record)
            raw_records.append(record)
            print(f"qps={record['qps']} tpot_avg={record['tpot_avg']} "
                  f"ttft_avg={record['ttft_avg']} hit={record['measured_hit_rate']} "
                  f"status={record['status']}")

        valid = [r for r in records if r["status"] == "ok" and r["tpot_avg"] is not None]
        ok_rows = [r for r in valid if r["tpot_avg"] <= slo_ms]
        if ok_rows:
            selected = max(ok_rows, key=lambda r: (r["max_cc"], r["qps"] or 0))
        elif valid:
            selected = min(valid, key=lambda r: r["max_cc"])
        else:
            selected = records[0]
            selected["status"] = "invalid"

        summary_rows.append({
            "scenario_id": scenario["id"],
            "context": scenario["context"],
            "selected": selected,
            "sweep": records,
            "slo_met": bool(ok_rows),
        })
        print(f"  -> 选点: cc={selected['max_cc']} tpot_avg={selected['tpot_avg']} "
              f"slo_met={bool(ok_rows)}")

    metadata = {
        "tested_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "hostname": socket.gethostname(),
        "image": args.image or deploy.get("image", ""),
        "model": cfg["model"]["path"],
        "served_name": cfg["model"]["served_name"],
        "quantization": cfg["model"].get("quantization", ""),
        "npu_num": args.npu_num,
        "deploy_shape": f"单机 TP={deploy.get('tp', '?')} / {args.npu_num} 卡",
        "npu": "910B3 64GB",
        "max_model_len": deploy.get("max_model_len"),
        "max_num_seqs": deploy.get("max_num_seqs"),
        "prefix_caching": deploy.get("enable_prefix_caching", True),
        "slo_ms": slo_ms,
        "port": args.port,
    }

    with open(raw_path, "w", encoding="utf-8") as f:
        for record in raw_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary_path = os.path.join(args.out_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"metadata": metadata, "scenarios": summary_rows}, f,
                  ensure_ascii=False, indent=2)

    print(f"\n原始数据: {raw_path}")
    print(f"汇总结果: {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
