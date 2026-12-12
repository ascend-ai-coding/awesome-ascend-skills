#!/usr/bin/env python3
"""HCCL Test Result Parser - parse HCCL Test output into a summary table.

Supports both output layouts seen in the field:
  * pipe-delimited tables (CANN 9.x / Ascend950 / A5), e.g.
        data_size(Bytes): | aveg_time(us): | alg_bandwidth(GB/s): | check_result:
        1024              | 62.36          | 0.01642              | success
  * whitespace-delimited tables (older releases), e.g.
        8192 125.3 0.065 success

A NULL check_result means verification was disabled (-c 0) or overflowed; it is
NOT a pass. Failed rows are counted and reported. Exit codes:
  0 parsed, 1 no results found, 2 input error.

Usage:
  ./parse-hccl-result.py output.log
  cat output.log | ./parse-hccl-result.py
  ./parse-hccl-result.py output.log -f markdown
"""

import re
import sys
import argparse
from typing import List, Dict


PIPE_ROW = re.compile(
    r"^\s*(\d+)\s*\|\s*(\d+(?:\.\d+)?)\s*\|\s*(\d+(?:\.\d+)?)\s*\|\s*"
    r"(success|failed|NULL)\s*$",
    re.I | re.M,
)
SPACE_ROW = re.compile(
    r"^\s*(\d+)\s+(\d+\.?\d*)\s+(\d+\.?\d*)\s+(success|failed|NULL)\b",
    re.I | re.M,
)
LABEL_VALUE = re.compile(
    r"^\s*(data_size|aveg_time|avg_time|alg_bandwidth|check_result)\s*[:=]\s*"
    r"([0-9.]+|success|failed|NULL)\s*$",
    re.I | re.M,
)


def parse_hccl_output(content: str) -> List[Dict]:
    """Prefer table rows; fall back to label-value records if no table exists."""
    results = []
    for pattern in (PIPE_ROW, SPACE_ROW):
        for match in pattern.finditer(content):
            check = match.group(4)
            results.append(
                {
                    "data_size": int(match.group(1)),
                    "avg_time": float(match.group(2)),
                    "alg_bandwidth": float(match.group(3)),
                    "check_result": "NULL" if check.upper() == "NULL" else check.lower(),
                }
            )
        if results:
            return results

    labels = {
        m.group(1).lower(): m.group(2)
        for m in LABEL_VALUE.finditer(content)
    }
    if "data_size" in labels and "alg_bandwidth" in labels:
        check = labels.get("check_result", "NULL")
        results.append(
            {
                "data_size": int(float(labels["data_size"])),
                "avg_time": float(labels.get("aveg_time", labels.get("avg_time", 0))),
                "alg_bandwidth": float(labels["alg_bandwidth"]),
                "check_result": "NULL" if check.upper() == "NULL" else check.lower(),
            }
        )
    return results


def verdict(results: List[Dict]) -> Dict:
    failed = [r for r in results if r["check_result"] == "failed"]
    nulls = [r for r in results if r["check_result"] == "NULL"]
    return {
        "total": len(results),
        "success": len(results) - len(failed) - len(nulls),
        "failed": len(failed),
        "null": len(nulls),
        # NULL is pending, never a pass. A failed row is a hard failure.
        "passed": not failed and not nulls,
    }


def format_size(size_bytes: int) -> str:
    value = float(size_bytes)
    for unit in ["B", "KB", "MB", "GB"]:
        if value < 1024:
            return f"{value:.1f}{unit}"
        value /= 1024
    return f"{value:.1f}TB"


def print_markdown_table(results: List[Dict]) -> None:
    v = verdict(results)
    print("| Data Size | Avg Time (us) | Bandwidth (GB/s) | Check Result |")
    print("|-----------|---------------|------------------|--------------|")
    for r in results:
        print(
            f"| {format_size(r['data_size']):>9} | {r['avg_time']:>13.2f} | "
            f"{r['alg_bandwidth']:>16.4f} | {r['check_result']:>12} |"
        )
    bandwidths = [r["alg_bandwidth"] for r in results]
    print()
    print(f"**Total Tests:** {v['total']}")
    print(f"**Success / Failed / NULL:** {v['success']} / {v['failed']} / {v['null']}")
    print(f"**Average Bandwidth:** {sum(bandwidths) / len(bandwidths):.4f} GB/s")
    print(f"**Max Bandwidth:** {max(bandwidths):.4f} GB/s")
    print(f"**Min Bandwidth:** {min(bandwidths):.4f} GB/s")
    print(f"**Execution Verdict:** {'PASS' if v['passed'] else 'PENDING / CHECK'}")
    print()
    print("> `success` only means the data check passed. Bandwidth qualification "
          "requires a site baseline; `NULL` is never counted as a pass.")


def print_summary_table(results: List[Dict]) -> None:
    v = verdict(results)
    print("-" * 70)
    print(f"{'Data Size':>12} {'Time (us)':>12} {'BW (GB/s)':>12} {'Check':>10}")
    print("-" * 70)
    for r in results:
        print(
            f"{format_size(r['data_size']):>12} {r['avg_time']:>12.2f} "
            f"{r['alg_bandwidth']:>12.4f} {r['check_result']:>10}"
        )
    bandwidths = [r["alg_bandwidth"] for r in results]
    print("-" * 70)
    print(
        f"Total: {v['total']} tests | Success/Failed/NULL: "
        f"{v['success']}/{v['failed']}/{v['null']} | "
        f"Avg BW: {sum(bandwidths) / len(bandwidths):.4f} GB/s | "
        f"Max: {max(bandwidths):.4f} GB/s"
    )
    print(f"Execution Verdict: {'PASS' if v['passed'] else 'PENDING / CHECK'}")
    print("> NULL means verification was disabled or overflowed; it is not a pass.")


def main():
    parser = argparse.ArgumentParser(
        description="Parse HCCL Test output and generate a summary table"
    )
    parser.add_argument(
        "file", nargs="?", help="HCCL test output file (default: stdin)"
    )
    parser.add_argument(
        "--format", "-f", choices=["table", "markdown"], default="table",
        help="Output format (default: table)",
    )
    parser.add_argument(
        "--sort", "-s", choices=["size", "bandwidth", "time"], default="size",
        help="Sort by column (default: size)",
    )
    parser.add_argument(
        "--json", action="store_true", help="Emit machine-readable JSON",
    )

    args = parser.parse_args()

    if args.file:
        try:
            with open(args.file, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
        except OSError as exc:
            print(f"Error: cannot read {args.file}: {exc}", file=sys.stderr)
            return 2
    else:
        content = sys.stdin.read()

    results = parse_hccl_output(content)
    if not results:
        # A silent success here used to mask a parser/output mismatch in the field.
        print("No HCCL test results found in input.", file=sys.stderr)
        return 1

    sort_key = "avg_time" if args.sort == "time" else (
        "alg_bandwidth" if args.sort == "bandwidth" else "data_size"
    )
    results.sort(key=lambda x: x[sort_key], reverse=args.sort == "bandwidth")

    if args.json:
        import json
        print(json.dumps({"rows": results, "verdict": verdict(results)}, indent=2))
    elif args.format == "markdown":
        print_markdown_table(results)
    else:
        print_summary_table(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
