#!/usr/bin/env python3
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#
# ----------------------------------------------------------------------------------------------------------
"""
check_round_artifacts.py — Pre-refine artifact validation for LINGXI evolution.

Checks each parallel variant's artifacts before refine, producing a structured
JSON report. Designed to run between "collect results" (4.3.3) and "refine" (4.4.1).

Checks performed per variant:
  1. Kernel file existence: at least one .cpp or .h file in the kernel directory
  2. Kernel file change detection: diff against shared baseline (detects no-op copies)
  3. evaluation_results.json completeness: file exists + required fields present
  4. Build artifact check: .so or custom_opp directory exists (confirms compilation ran)

Usage:
  python3 community/ops/ascendc-evolution-world-model/scripts/check_round_artifacts.py \
    --results-dir output/{op_name}_evo_{ts}/round_{r} \
    --shared-dir output/{op_name}_evo_{ts}/shared \
    --parallel-map '{"0":"n1","1":"n2","2":"x0"}' \
    --op-name {op_name} \
    [--mode lingxi|ops]

Output: JSON to stdout with per-variant check results + overall summary.
Exit code: 0 always (non-blocking), warnings/failures reported in JSON.
"""

import argparse
import filecmp
import glob
import json
import os
import sys
import logging

from evaluation_contract import normalize_eval_result

LOGGER = logging.getLogger(__name__)

# 数据输出专用 logger：CLI 结果走 stdout（agent 调用协议通道），
# 与 LOGGER（stderr 进度/警告）分离，避免 lint G.LOG.02 误报 print。
DATA_LOGGER = logging.getLogger(f"{__name__}.data")
_DATA_HANDLER = logging.StreamHandler(sys.stdout)
_DATA_HANDLER.setFormatter(logging.Formatter("%(message)s"))
DATA_LOGGER.addHandler(_DATA_HANDLER)
DATA_LOGGER.propagate = False
DATA_LOGGER.setLevel(logging.INFO)


_KERNEL_EXTS = ("cpp", "h")


def _find_kernel_files(variant_dir, op_name, mode):
    """Find kernel source files (.cpp/.h) in a variant directory.

    Many AscendC kernels are header-only templates living entirely in .h files,
    so scanning only .cpp produced false "kernel_unchanged" issues on operators
    like rms_norm (main body in rms_norm.h / rms_norm_base.h).
    """
    if mode == "ops":
        base_patterns = [
            os.path.join(variant_dir, "modified_files", "op_kernel", "*.{ext}"),
            os.path.join(variant_dir, "modified_files", "op_kernel", "**", "*.{ext}"),
        ]
    elif mode == "source-specialized":
        # 自定义多 kernel AscendC（build.sh + cann_bench + ctypes .so）：kernel
        # 布局不定，散落在 kernel/ / op_kernel/ / src/ 或变体根。
        base_patterns = [
            os.path.join(variant_dir, "kernel", "*.{ext}"),
            os.path.join(variant_dir, "kernel", "**", "*.{ext}"),
            os.path.join(variant_dir, "op_kernel", "*.{ext}"),
            os.path.join(variant_dir, "op_kernel", "**", "*.{ext}"),
            os.path.join(variant_dir, "src", "*.{ext}"),
            os.path.join(variant_dir, "src", "**", "*.{ext}"),
            os.path.join(variant_dir, "*.{ext}"),
        ]
    else:
        # TileLang flow: kernel files in kernel/ directory
        # Also check legacy DSL path for backward compatibility
        base_patterns = [
            os.path.join(variant_dir, "kernel", "*.{ext}"),
            os.path.join(variant_dir, "kernel", "**", "*.{ext}"),
            os.path.join(variant_dir, f"{op_name}Custom", "op_kernel", "*.{ext}"),
            os.path.join(variant_dir, f"{op_name}Custom", "op_kernel", "**", "*.{ext}"),
        ]
    files = []
    for pat in base_patterns:
        for ext in _KERNEL_EXTS:
            files.extend(glob.glob(pat.format(ext=ext), recursive=True))
    return sorted(set(files))


def _find_shared_kernels(shared_dir, op_name, mode):
    """Find baseline kernel source files (.cpp/.h) in shared directory."""
    if mode == "ops":
        base_patterns = [
            os.path.join(shared_dir, "original", "op_kernel", "*.{ext}"),
            os.path.join(shared_dir, "original", "op_kernel", "**", "*.{ext}"),
        ]
    elif mode == "source-specialized":
        base_patterns = [
            os.path.join(shared_dir, "kernel", "*.{ext}"),
            os.path.join(shared_dir, "kernel", "**", "*.{ext}"),
            os.path.join(shared_dir, "op_kernel", "*.{ext}"),
            os.path.join(shared_dir, "op_kernel", "**", "*.{ext}"),
            os.path.join(shared_dir, "src", "*.{ext}"),
            os.path.join(shared_dir, "src", "**", "*.{ext}"),
            os.path.join(shared_dir, "*.{ext}"),
        ]
    else:
        # TileLang flow: kernel files in kernel/ directory
        # Also check legacy DSL path for backward compatibility
        base_patterns = [
            os.path.join(shared_dir, "kernel", "*.{ext}"),
            os.path.join(shared_dir, "kernel", "**", "*.{ext}"),
            os.path.join(shared_dir, f"{op_name}Custom", "op_kernel", "*.{ext}"),
            os.path.join(shared_dir, f"{op_name}Custom", "op_kernel", "**", "*.{ext}"),
        ]
    files = []
    for pat in base_patterns:
        for ext in _KERNEL_EXTS:
            files.extend(glob.glob(pat.format(ext=ext), recursive=True))
    return sorted(set(files))


def _check_kernel_changed(kernel_files, shared_dir, op_name, mode):
    """Compare kernel files against shared baseline to detect no-op copies."""
    shared_kernels = _find_shared_kernels(shared_dir, op_name, mode)
    if not shared_kernels:
        return {"changed": True, "reason": "no_shared_baseline"}

    shared_by_name = {os.path.basename(sp): sp for sp in shared_kernels}

    compared = 0
    for kf in kernel_files:
        shared_path = shared_by_name.get(os.path.basename(kf))
        if shared_path and os.path.isfile(shared_path):
            compared += 1
            if not filecmp.cmp(kf, shared_path, shallow=False):
                return {"changed": True, "reason": "files_differ"}

    if compared == 0:
        return {"changed": True, "reason": "no_matching_baseline"}
    return {"changed": False, "reason": "all_identical_to_baseline"}


def _read_timing_method(variant_dir):
    """读取 performance.json 的 timing_method（口径审计用）；缺失/解析失败返回 None。

    quick 口径写 "msprof.quick.Task_Duration[.batch]"，compare 口径写
    "msprof.op_summary.Task_Duration"——两者绝对值不可比，混口径即失真。
    """
    perf_path = os.path.join(variant_dir, "performance.json")
    if not os.path.isfile(perf_path):
        return None
    try:
        with open(perf_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None
    tm = data.get("timing_method")
    return tm if isinstance(tm, str) else None


def _check_eval_json(variant_dir):
    """Check evaluation_results.json existence and field completeness."""
    eval_path = os.path.join(variant_dir, "evaluation_results.json")
    if not os.path.isfile(eval_path):
        return {"exists": False, "valid": False, "reason": "file_not_found"}

    try:
        with open(eval_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        return {"exists": True, "valid": False, "reason": f"parse_error: {e}"}

    result = normalize_eval_result(data)
    if result is None:
        return {"exists": True, "valid": False, "reason": "invalid_evaluation_result"}
    comp = {
        "compilation_success": result["compile"],
        "precision_passed": result["precision"],
        "speedup": result["speedup"],
    }

    # Pipeline presence (profiling evidence for wm_ops.refine). Under the
    # single quick-batch caliber, routine evaluations legitimately have no
    # pipeline: partials write {"pipeline": null, "pipeline_mode":
    # "quick-batch"} — compare 瓶颈数据 only exists for W1/W2/W3 deep-dived
    # parents. Not fatal either way — msprof can legitimately fail or be
    # skipped when compilation/precision fail. Only report a warning signal
    # so downstream diagnose can tell "no evidence" apart from "evidence
    # says nothing interesting".
    evolved = data.get("evolved") if isinstance(data.get("evolved"), dict) else {}
    pipeline = evolved.get("pipeline") if isinstance(evolved, dict) else None
    pipeline_missing = not (isinstance(pipeline, dict) and pipeline)
    # quick 口径（quick-batch / 旧 quick）：timing 证据就是 performance.json
    # 的 Task_Duration，pipeline 缺失属预期常态；仅 compare 口径（W1/W2/W3
    # 深采）才要求 pipeline 落盘。
    quick_mode = (
        evolved.get("pipeline_mode") in ("quick", "quick-batch")
        or (evolved.get("pipeline") is None and evolved.get("profile_mode") == "quick")
        or data.get("profile_mode") == "quick"
        or data.get("profiling_mode") == "quick"
    )
    # 口径审计：timing_method 必须与口径声明一致（quick 口径 ↔ msprof.quick.*；
    # 历史 compare 绝对值与 quick 不可比，混口径会让跨轮 score 失真）。
    # performance.json 缺失/字段缺失时留 None（评估可能合理失败，只报告不强判）。
    timing_method = _read_timing_method(variant_dir)
    src_timing = bool(timing_method and timing_method.startswith("cann_bench."))
    timing_caliber_consistent = (
        timing_method is None
        or src_timing
        or quick_mode == timing_method.startswith("msprof.quick.")
    )

    # Only flag missing when compilation+precision both passed — otherwise
    # skipping msprof is expected behavior. Quick caliber is exempt by design
    # (pipeline is W1/W2/W3-only deep-dive evidence, not routine output).
    # source-specialized（cann_bench.* 口径）走自定义 harness，本就不产 msprof
    # pipeline 产物，同样豁免，避免误报 pipeline_missing。
    compile_ok = bool(comp.get("compilation_success"))
    precision_ok = bool(comp.get("precision_passed"))
    pipeline_should_exist = (
        compile_ok and precision_ok and not quick_mode and not src_timing
    )

    return {
        "exists": True,
        "valid": True,
        "reason": "ok",
        "compilation_success": compile_ok,
        "precision_passed": precision_ok,
        "speedup": comp.get("speedup"),
        "pipeline_present": not pipeline_missing,
        "pipeline_expected": pipeline_should_exist,
        "quick_mode": quick_mode,
        "timing_method": timing_method,
        "timing_caliber_consistent": timing_caliber_consistent,
    }


def _check_implementation_review(variant_dir):
    """Check the mandatory reviewer implementation-review block.

    只做产物层检查（块存在性/verdict/证据文件），数值复核归 wm_ops.refine
    （它会从 performance.json / shape_results 重算 gate2/gate3）。
    """
    eval_path = os.path.join(variant_dir, "evaluation_results.json")
    try:
        with open(eval_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return {"present": False, "overall": None, "issues": []}

    block = data.get("implementation_review")
    if not isinstance(block, dict) or not block:
        return {
            "present": False,
            "overall": None,
            "issues": ["implementation_review_missing"],
        }

    issues = []
    overall = str(block.get("overall") or "missing")
    reviewer = str(block.get("reviewer") or "")
    if overall not in ("accept", "accept_unverified"):
        issues.append("implementation_review_rejected")
    if overall == "accept_unverified":
        issues.append("implementation_review_unverified")
    if not reviewer:
        issues.append("implementation_review_rejected(reviewer_missing)")
    elif overall == "accept" and "claude" not in reviewer.lower():
        issues.append("implementation_review_rejected(reviewer_not_claude)")

    for gate_key, label in (
        ("gate1", "review_gate1_fail"),
        ("gate2", "review_gate2_fail"),
        ("gate3", "review_gate3_fail"),
    ):
        gate = block.get(gate_key) if isinstance(block.get(gate_key), dict) else {}
        if gate.get("verdict") != "pass":
            issues.append(label)

    evidence_path = block.get("evidence_path")
    if overall in ("accept", "accept_unverified"):
        if not isinstance(evidence_path, str) or not evidence_path:
            issues.append("implementation_review_evidence_missing")
        elif not os.path.isfile(os.path.join(variant_dir, evidence_path)):
            issues.append("implementation_review_evidence_missing")
        feedback = block.get("feedback")
        per_case = feedback.get("per_case") if isinstance(feedback, dict) else None
        by_case_path = (
            feedback.get("by_case_table_path") if isinstance(feedback, dict) else None
        )
        has_by_case = bool(isinstance(per_case, list) and per_case)
        if (
            not has_by_case
            and isinstance(by_case_path, str)
            and by_case_path
            and os.path.isfile(os.path.join(variant_dir, by_case_path))
        ):
            has_by_case = True
        if not isinstance(feedback, dict) or not has_by_case:
            issues.append("implementation_review_feedback_missing")

    return {
        "present": True,
        "overall": overall,
        "reviewer": reviewer,
        "gate1": (block.get("gate1") or {}).get("verdict"),
        "gate2": (block.get("gate2") or {}).get("verdict"),
        "gate3": (block.get("gate3") or {}).get("verdict"),
        "issues": issues,
    }


def _check_param_sweep_snapshots(variant_dir):
    """Check param_sweep snapshot dirs against the declared block (Phase 2.0).

    evaluation_results.json 顶层 param_sweep 块声明 rounds_executed=k 时，
    param_sweep/config_0..config_{k}/ 快照目录应齐全（config_0 = 初始配置，
    config_1..k = M 次调整；失败配置也有快照——kernel/ + params.json +
    失败日志，无 performance.json）。best_config_index 指向的目录必须存在。
    块缺失 → present=False，不报 issue（declared 轮数告警归 wm_ops refine）。
    """
    eval_path = os.path.join(variant_dir, "evaluation_results.json")
    try:
        with open(eval_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return {"present": False}
    sweep = data.get("param_sweep")
    if not isinstance(sweep, dict):
        return {"present": False}

    executed = sweep.get("rounds_executed")
    if not isinstance(executed, int) or executed < 0:
        return {
            "present": True,
            "rounds_executed": executed,
            "missing": [],
            "best_dir_ok": True,
            "note": "rounds_executed 非法，快照核对跳过",
        }

    # config_0..config_{rounds_executed} 共 executed+1 个快照目录
    missing = [
        f"config_{i}"
        for i in range(executed + 1)
        if not os.path.isdir(os.path.join(variant_dir, "param_sweep", f"config_{i}"))
    ]
    best_idx = sweep.get("best_config_index")
    best_dir_ok = True
    if isinstance(best_idx, int) and best_idx >= 0:
        best_dir_ok = os.path.isdir(
            os.path.join(variant_dir, "param_sweep", f"config_{best_idx}")
        )

    return {
        "present": True,
        "rounds_executed": executed,
        "missing": missing,
        "best_dir_ok": best_dir_ok,
    }


def _find_build_artifacts(variant_dir, op_name, mode):
    """Find compiled .so files or custom_opp directories."""
    artifacts = []
    if mode == "ops":
        for so in glob.glob(os.path.join(variant_dir, "**", "*.so"), recursive=True):
            artifacts.append(so)
    else:
        # TileLang flow: .so can be anywhere in the variant dir
        for so in glob.glob(os.path.join(variant_dir, "**", "*.so"), recursive=True):
            artifacts.append(so)
        # Legacy DSL path
        build_out = os.path.join(variant_dir, f"{op_name}Custom", "build_out")
        if os.path.isdir(build_out):
            for so in glob.glob(os.path.join(build_out, "**", "*.so"), recursive=True):
                artifacts.append(so)
        for d in glob.glob(os.path.join(variant_dir, "custom_opp_*")):
            if os.path.isdir(d):
                artifacts.append(d)
    return sorted(set(artifacts))


def check_variant(variant_dir, shared_dir, op_name, mode):
    """Run all checks on a single variant directory."""
    result = {"variant_dir": variant_dir, "checks": {}, "status": "ok", "issues": []}

    # 1. Kernel file existence
    kernel_files = _find_kernel_files(variant_dir, op_name, mode)
    result["checks"]["kernel_exists"] = {
        "found": len(kernel_files) > 0,
        "count": len(kernel_files),
        "files": [os.path.basename(f) for f in kernel_files[:5]],
    }

    # 2. Kernel file change detection
    if kernel_files:
        result["checks"]["kernel_changed"] = _check_kernel_changed(
            kernel_files, shared_dir, op_name, mode
        )
    else:
        result["checks"]["kernel_changed"] = {
            "changed": False,
            "reason": "no_kernel_files",
        }

    # 3. evaluation_results.json completeness
    result["checks"]["eval_json"] = _check_eval_json(variant_dir)

    # 3a. 实现审查门禁块（review-implementation）
    result["checks"]["implementation_review"] = _check_implementation_review(
        variant_dir
    )

    # 3b. param_sweep 快照核对（Phase 2.0 产物；块缺失不报，归 refine 告警）
    result["checks"]["param_sweep"] = _check_param_sweep_snapshots(variant_dir)

    # 4. Build artifact check
    build_artifacts = _find_build_artifacts(variant_dir, op_name, mode)
    result["checks"]["build_artifacts"] = {
        "found": len(build_artifacts) > 0,
        "count": len(build_artifacts),
    }

    # Determine issues
    if not result["checks"]["kernel_exists"]["found"]:
        result["issues"].append("no_kernel_files")
    if not result["checks"]["kernel_changed"].get("changed", False):
        result["issues"].append("kernel_unchanged")
    if not result["checks"]["eval_json"].get("valid", False):
        result["issues"].append("eval_invalid")
    # 实现审查门禁：编译+精度通过的候选必须带 reviewer 三门禁证据；失败候选
    # 不要求（审查只面向成功实现）。
    review_check = result["checks"].get("implementation_review") or {}
    if (
        result["checks"]["eval_json"].get("valid", False)
        and result["checks"]["eval_json"].get("compilation_success")
        and result["checks"]["eval_json"].get("precision_passed")
    ):
        result["issues"].extend(review_check.get("issues") or [])
    # Pipeline was expected (compare 口径 + compile+precision both ok) but not
    # written — profiling_insight will be empty this round, decision tree
    # degrades. quick 口径 pipeline 缺失属预期，不在此列。
    if result["checks"]["eval_json"].get("pipeline_expected") and not result["checks"][
        "eval_json"
    ].get("pipeline_present"):
        result["issues"].append("pipeline_missing")
    # 口径不一致：声明 quick 但 timing_method 是 compare（或反之）——跨轮
    # score 会失真，必须在 refine 前暴露（历史 compare 绝对值 ~4× 虚高）。
    if result["checks"]["eval_json"].get("valid") and not result["checks"][
        "eval_json"
    ].get("timing_caliber_consistent", True):
        result["issues"].append("timing_caliber_mismatch")
    # param_sweep 快照缺失：声明 rounds_executed=k>0 但 config_0..config_k
    # 快照目录不齐 / best_config_index 指向的目录不存在——扫描历史不可追溯。
    ps_check = result["checks"].get("param_sweep") or {}
    if ps_check.get("present") and (
        ps_check.get("missing") or not ps_check.get("best_dir_ok", True)
    ):
        result["issues"].append("param_sweep_snapshot_missing")
    if not result["checks"]["build_artifacts"]["found"]:
        result["issues"].append("no_build_artifacts")

    if result["issues"]:
        result["status"] = "fail" if "no_kernel_files" in result["issues"] else "warn"

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Pre-refine artifact validation for LINGXI evolution rounds."
    )
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--shared-dir", required=True)
    parser.add_argument(
        "--parallel-map", required=True, help='JSON: {"0":"n1","1":"n2","2":"x0"}'
    )
    parser.add_argument("--op-name", required=True)
    parser.add_argument(
        "--mode", default="lingxi", choices=["lingxi", "ops", "source-specialized"]
    )
    args = parser.parse_args()

    parallel_map = json.loads(args.parallel_map)
    results = []
    fail_count = 0
    warn_count = 0

    for p_idx_str, node_id in sorted(parallel_map.items()):
        p_idx = int(p_idx_str)
        variant_dir = os.path.join(args.results_dir, f"parallel_{p_idx}")

        if not os.path.isdir(variant_dir):
            results.append(
                {
                    "parallel_index": p_idx,
                    "node_id": node_id,
                    "status": "fail",
                    "issues": ["variant_dir_missing"],
                    "checks": {},
                }
            )
            fail_count += 1
            continue

        check = check_variant(variant_dir, args.shared_dir, args.op_name, args.mode)
        check["parallel_index"] = p_idx
        check["node_id"] = node_id
        results.append(check)

        if check["status"] == "fail":
            fail_count += 1
        elif check["status"] == "warn":
            warn_count += 1

    report = {
        "total": len(parallel_map),
        "ok": len(parallel_map) - fail_count - warn_count,
        "warn": warn_count,
        "fail": fail_count,
        "variants": results,
    }

    DATA_LOGGER.info("%s", json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
