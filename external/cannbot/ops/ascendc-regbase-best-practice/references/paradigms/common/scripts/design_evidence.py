# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Run RegBase checks in memory or recompute evidence embedded in Markdown."""

import argparse
import importlib
import json
from pathlib import Path
import re
import sys

# This entry must not write caches even when the caller forgets python -B.
sys.dont_write_bytecode = True

# Load local tools only after disabling caches: callers may omit python -B.
allocate = importlib.import_module("allocate")
liveness = importlib.import_module("liveness")
physical_p = importlib.import_module("physical_p")
spec_validation = importlib.import_module("spec_validation")

SCHEMA = "regbase-design-evidence-v1"
BLOCK = re.compile(r"^```regbase-evidence[ \t]*\n(.*?)^```[ \t]*$", re.M | re.S)


def check_spec(spec, fields):
    if not isinstance(spec, dict) or not isinstance(spec.get("steps"), list) or not spec["steps"]:
        raise ValueError("each dag/alloc requires a nonempty steps list")
    for key in ("pinned", "exclusive_branches"):
        if key not in spec or not isinstance(spec[key], list):
            raise ValueError(f"declare {key} explicitly (use [] when empty)")
    if not all(isinstance(name, str) for name in spec["pinned"]):
        raise ValueError("pinned must contain tensor names")
    ids = []
    for step in spec["steps"]:
        if not isinstance(step, dict) or not isinstance(step.get("id"), str):
            raise ValueError("each step requires a string id")
        ids.append(step["id"])
        for field in fields:
            if not isinstance(step.get(field), list) or not all(
                isinstance(value, str) for value in step[field]
            ):
                raise ValueError(f"{step['id']}: {field} must be a list of names")
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate step ids")
    for branch in spec["exclusive_branches"]:
        if not isinstance(branch, list) or not all(isinstance(s, str) and s in ids for s in branch):
            raise ValueError("branch must contain existing step ids")
    spec_validation.validate_branches(spec)
    spec_validation.validate_producers(spec, fields[1])


def calculate(request):
    if not isinstance(request, dict) or not isinstance(request.get("case"), str) or not request["case"]:
        raise ValueError("request requires a nonempty case (phase/dtype/branch identity)")
    dag, alloc = request["dag"], request["alloc"]
    check_spec(dag, ("inputs", "outputs"))
    check_spec(alloc, ("reads", "writes"))
    for key in ("inputs", "outputs"):
        if not isinstance(alloc.get(key), list) or not all(isinstance(x, str) for x in alloc[key]):
            raise ValueError(f"alloc.{key} must explicitly declare I/O for the lower-bound check")
    value, step, trace, _ = liveness.analyze(dag)
    slots, order, count, pinned, _ = allocate.allocate(alloc)
    flow = allocate.build_flow(alloc, slots, pinned)
    # Use the same validated variants as the standalone physical calculator.
    variants = []
    for peak, peak_step, physical_trace, warnings in physical_p.analyze_variants(flow):
        variants.append({"P": peak, "peak_step": peak_step, "trace": physical_trace,
                         "warnings": warnings})
    peak = max(v["P"] for v in variants)
    lower = physical_p.lower_bound_check(flow, peak)
    status = "failed" if any(v["warnings"] for v in variants) else (
        "needs_review" if lower["triggered"] else "passed"
    )
    return {
        "schema": SCHEMA,
        "input": request,
        "result": {
            "status": status,
            "baseline": {"P_baseline": value, "peak_step": step, "trace": trace},
            "allocation": {"slots": count, "tensor_to_slot": slots, "slot_order": order},
            "flow": flow,
            "physical": {"P": peak, "variants": variants, "lower_bound_check": lower},
        },
    }


def exit_status(evidence):
    statuses = [item["result"]["status"] for item in evidence]
    return 1 if "failed" in statuses else 3 if "needs_review" in statuses else 0


def verify_document(text):
    blocks = BLOCK.findall(text)
    if not blocks:
        raise ValueError("no regbase-evidence blocks found")
    if len(blocks) != len(re.findall(r"^```regbase-evidence\b", text, re.M)):
        raise ValueError("unclosed or malformed evidence block")
    evidence, cases = [], set()
    for block in blocks:
        saved = json.loads(block)
        if not isinstance(saved, dict) or saved.get("schema") != SCHEMA:
            raise ValueError("unsupported evidence schema")
        current = calculate(saved["input"])
        case = current["input"]["case"]
        if case in cases:
            raise ValueError(f"duplicate evidence case: {case}")
        cases.add(case)
        if saved != current:
            raise ValueError(f"evidence differs from recomputation: {case}")
        evidence.append(current)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path, help="read-only recomputation of Markdown evidence")
    args = parser.parse_args()
    try:
        if args.verify:
            evidence = verify_document(args.verify.read_text(encoding="utf-8"))
            print(json.dumps({"recomputed": len(evidence),
                              "cases": [e["input"]["case"] for e in evidence],
                              "statuses": [e["result"]["status"] for e in evidence]}, ensure_ascii=False))
        else:
            evidence = [calculate(json.load(sys.stdin))]
            print("```regbase-evidence")
            print(json.dumps(evidence[0], ensure_ascii=False, indent=2))
            print("```")
        return exit_status(evidence)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
