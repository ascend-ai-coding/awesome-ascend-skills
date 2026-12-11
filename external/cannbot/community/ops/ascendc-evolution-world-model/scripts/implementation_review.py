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
implementation_review.py — Deterministic evidence builder for the reviewer
implementation-review gate (门禁 1/2/3).

Reviewer（evo-reviewer，Claude 子 Agent）在亲自完成构建/精度/性能测量后运行本
脚本，从**原始测量产物**生成可复核证据（语义门禁1由 reviewer 裁决，数值门禁
由脚本给定，避免任何一方自造指标）：

  门禁 1 — idea 是否真正落到代码：对比修改前/后的代码树，输出 changed files /
           diff 行数 / 是否仅注释格式改动（semantic 「idea→code」判定仍归 reviewer）。
  门禁 2 — 相对修改前是否事实性提速：同卡、同 quick-batch 口径的 before/after
           配对比较，给出 geomean/mean 提升、显著性门槛（含 CV 噪声修正）与
           pass/fail/inconclusive 判定。
  门禁 3 — by-case 提速是否健康：逐 case 比值分布、improved/regressed 计数、
           主导 case 的节省占比、剔除主导 case 后的 geomean，识别「单个 case
           拉高平均」的伪提升。

支持的评估来源：
  --mode lingxi：performance.json（quick-batch）before/after 两份，per_case 行含
                 ref_us / asc_us / speedup。
  --mode ops   ：evaluate_ops_direct.py 的 evaluation_results.json，按
                 shape_results.target / generalization 的 evolved_time_us /
                 cv_pct 逐 shape 比较；父变体 eval 存在时（--before-eval-results）
                 以父变体同卡 evolved 时间为「修改前」锚点，否则用 baseline。

快速测量纪律（与 ops-profiling skill 对齐）：
  * 常规审查只复用 quick-batch 产物（一次 msprof 批量采全部 case）；
  * 修改前快照用 `--impl=asc` 快速采集 asc-only（审查只需要 before/after kernel 时间）；
  * 只有边际提升（落在显著性门槛内）才建议 `--repeats=3` 复测一次；
  * compare / compare-batch 不属于审查门禁（仅 W1/W2/W3 瓶颈深采白名单）。

Usage:
  python3 implementation_review.py --mode lingxi \
      --variant-dir output/{op}_evo_{ts}/round_1/parallel_0 \
      --before-performance output/.../parallel_0/review/before/performance.json \
      --idea-file output/.../parallel_0/review/idea.md \
      --output output/.../parallel_0/review/evidence.json

Exit codes:
  0  确定性门禁 1/2/3 全部通过
  2  确定性门禁未通过（evidence JSON 仍写出，供 reviewer 消费）
  3  证据缺失/口径不可比（必须先补测或修产物）
"""

import argparse
import difflib
import json
import logging
import math
import os
import re
import statistics
import sys

LOGGER = logging.getLogger(__name__)

DATA_LOGGER = logging.getLogger(f"{__name__}.data")
_DATA_HANDLER = logging.StreamHandler(sys.stdout)
_DATA_HANDLER.setFormatter(logging.Formatter("%(message)s"))
DATA_LOGGER.addHandler(_DATA_HANDLER)
DATA_LOGGER.propagate = False
DATA_LOGGER.setLevel(logging.INFO)

DEFAULT_GAIN_PCT = 2.0
DEFAULT_MIN_IMPROVED_FRACTION = 0.3
DEFAULT_DOMINANT_SHARE = 0.7
DEFAULT_SEVERE_REGRESSION_RATIO = 0.90
DEFAULT_Z_SCORE = 1.96
DEFAULT_IMPL_TRIALS = 50  # evaluate_ops_direct.py 单 shape 默认 trials

_CODE_EXTS = (
    ".c",
    ".cc",
    ".cpp",
    ".cxx",
    ".h",
    ".hh",
    ".hpp",
    ".hxx",
    ".py",
    ".cmake",
    ".asc",
    ".inc",
)
# 目录/文件名黑名单：构建产物、测量产物、审查自身产物都不参与「代码改动」判定。
_DIFF_IGNORE_DIRS = {
    "review",
    "build",
    "build_out",
    ".git",
    "__pycache__",
    "profiling",
    "PROF_GROUP",
    "param_sweep",
    "node_modules",
}
_DIFF_IGNORE_NAMES = {
    "performance.json",
    "performance.log",
    "perf_report.md",
    "evaluation_results.json",
    "implementation_note.txt",
    "code_changes.json",
}
_DIFF_IGNORE_EXTS = (".so", ".o", ".a", ".bin", ".prof", ".log", ".bak")


class ReviewEvidenceError(Exception):
    """证据缺失或口径不可比（exit 3）。"""


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------


def _load_json(path):
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise ReviewEvidenceError(f"无法读取 JSON {path}: {exc}") from exc


def _safe_float(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def _geomean(values):
    vals = [float(v) for v in values if _safe_float(v) is not None and float(v) > 0]
    if not vals:
        return None
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def _round(value, digits=4):
    return round(float(value), digits) if value is not None else None


def _clip_text(text, max_chars):
    if text is None:
        return ""
    text = str(text)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n... [truncated, total {len(text)} chars]"


def _read_text(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


# ---------------------------------------------------------------------------
# 数据集标准化：统一为 rows = [{id, group, before_us, after_us, cv_pct, ...}]
# ---------------------------------------------------------------------------


def _extract_perf_rows(report):
    """performance.json -> per-case rows（跳过 skipped / 无有效 asc 时间的行）。"""
    rows = []
    for raw in report.get("per_case") or []:
        if not isinstance(raw, dict) or raw.get("skipped"):
            continue
        asc = _safe_float(raw.get("asc_us"))
        if asc is None or asc <= 0:
            continue
        ref = _safe_float(raw.get("ref_us"))
        rows.append(
            {
                "id": f"case:{raw.get('case')}",
                "case": raw.get("case"),
                "shape": raw.get("shape"),
                "dtype": raw.get("dtype"),
                "group": "all",
                "ref_us": ref,
                "speedup_vs_ref": _safe_float(raw.get("speedup")),
                "asc_us": asc,
            }
        )
    return rows


def _perf_metadata(report, source):
    return {
        "source": source,
        "timing_method": report.get("timing_method"),
        "profile_mode": report.get("profiling_mode"),
        "device_id": report.get("device_id"),
        "warmup": report.get("warmup"),
        "repeats": report.get("repeats"),
        "n_cases_total": report.get("n_cases_total"),
        "n_cases_valid": report.get("n_cases_valid"),
        "asc_mode": report.get("asc_mode"),
    }


def _speedup_stats(report):
    return {
        "geomean_speedup": _safe_float(report.get("geomean_speedup")),
        "mean_speedup": _safe_float(report.get("mean_speedup")),
        "median_speedup": _safe_float(report.get("median_speedup")),
        "min_speedup": _safe_float(report.get("min_speedup")),
        "max_speedup": _safe_float(report.get("max_speedup")),
        "n_cases_valid": report.get("n_cases_valid"),
        "n_cases_total": report.get("n_cases_total"),
    }


def _build_lingxi_dataset(
    before_path, after_path, expected_cases, timing_prefix="msprof.quick."
):
    before = _load_json(before_path)
    after = _load_json(after_path)
    if before is None:
        raise ReviewEvidenceError(
            f"缺少修改前性能证据: {before_path}"
            "（先按门禁规程在同卡执行 quick-batch --impl=asc 快照测量）"
        )
    if after is None:
        raise ReviewEvidenceError(f"缺少候选性能证据: {after_path}")

    before_rows = {r["id"]: r for r in _extract_perf_rows(before)}
    after_rows = _extract_perf_rows(after)
    if not after_rows:
        raise ReviewEvidenceError("候选 performance.json 没有有效的 per_case asc 时间")

    expected = expected_cases
    if expected is None:
        expected = after.get("n_cases_total")
    total_cases = after.get("n_cases_total") or len(after_rows)
    if isinstance(expected, int) and expected > 0 and total_cases < expected:
        raise ReviewEvidenceError(
            f"case 子集评估无效: performance.json n_cases_total={total_cases} < "
            f"全量 {expected}"
        )

    rows = []
    missing_before = []
    for ar in after_rows:
        br = before_rows.get(ar["id"])
        if br is None or br.get("asc_us") is None:
            missing_before.append(ar["id"])
            continue
        rows.append(
            {
                "id": ar["id"],
                "case": ar.get("case"),
                "shape": ar.get("shape"),
                "dtype": ar.get("dtype"),
                "group": "all",
                "before_us": br["asc_us"],
                "after_us": ar["asc_us"],
                "ref_us": ar.get("ref_us"),
                "speedup_vs_ref": ar.get("speedup_vs_ref"),
                "cv_pct": None,
            }
        )
    if missing_before:
        raise ReviewEvidenceError(
            f"修改前快照缺少 {len(missing_before)} 个候选 case 的 asc 时间"
            f"（如 {missing_before[:3]}）；before/after 必须跑同一全量 case 集"
        )
    if not rows:
        raise ReviewEvidenceError("before/after 没有可配对的有效 case")

    before_meta = _perf_metadata(before, before_path)
    after_meta = _perf_metadata(after, after_path)
    meta = {
        "mode": "lingxi",
        "before": before_meta,
        "after": after_meta,
        "measurement_mode": "quick-batch",
        "n_cases": len(rows),
        "trials_per_case": after.get("repeats") or 1,
    }
    caliber_issues = []
    btm = str(before_meta.get("timing_method") or "")
    atm = str(after_meta.get("timing_method") or "")
    if not atm.startswith(timing_prefix):
        caliber_issues.append(
            f"候选计时口径不是 {timing_prefix}: timing_method={atm or 'missing'}"
        )
    if btm and atm and btm != atm:
        caliber_issues.append(f"before/after timing_method 不一致: {btm} != {atm}")
    bdev = before_meta.get("device_id")
    adev = after_meta.get("device_id")
    if bdev is not None and adev is not None and bdev != adev:
        caliber_issues.append(f"before/after 跨卡比较: device {bdev} != {adev}")
    bw, aw = before_meta.get("warmup"), after_meta.get("warmup")
    br_, ar_ = before_meta.get("repeats"), after_meta.get("repeats")
    caliber_warnings = []
    if bw is not None and aw is not None and bw != aw:
        caliber_warnings.append(f"warmup 不一致: before={bw}, after={aw}")
    if br_ is not None and ar_ is not None and br_ != ar_:
        caliber_warnings.append(f"repeats 不一致: before={br_}, after={ar_}")

    return {
        "rows": rows,
        "meta": meta,
        "candidate_stats": _speedup_stats(after),
        "before_stats": _speedup_stats(before),
        "caliber_issues": caliber_issues,
        "caliber_warnings": caliber_warnings,
    }


def _shape_row(entry, group, before_key="baseline_time_us"):
    before_us = _safe_float(entry.get(before_key))
    after_us = _safe_float(entry.get("evolved_time_us"))
    baseline_us = _safe_float(entry.get("baseline_time_us"))
    if before_us is None or before_us <= 0 or after_us is None or after_us <= 0:
        return None
    return {
        "id": f"shape:{group}:{entry.get('name')}",
        "case": entry.get("name"),
        "shape": entry.get("name"),
        "dtype": None,
        "group": group,
        "before_us": before_us,
        "after_us": after_us,
        "baseline_us": baseline_us,
        "ref_us": None,
        "speedup_vs_ref": _safe_float(entry.get("speedup")),
        "cv_pct": _safe_float(entry.get("cv_pct")),
    }


def _build_ops_dataset(eval_path, trials, before_eval_results=None):
    result = _load_json(eval_path)
    if result is None:
        raise ReviewEvidenceError(f"缺少 ops 评估结果: {eval_path}")
    shape_results = result.get("shape_results") or {}
    rows = []
    for group in ("target", "generalization"):
        for entry in shape_results.get(group) or []:
            row = _shape_row(entry, group)
            if row is not None:
                rows.append(row)
    if not rows:
        raise ReviewEvidenceError(
            "evaluation_results.json 没有有效的 shape_results baseline/evolved 时间"
        )

    # 门禁 2 的「修改前」：父变体存在时用父变体的 evolved_time_us（同一 session
    # 绑定卡上测得），而不是永远对比原始 baseline——否则父节点已取得的收益会被
    # 重复计入本轮 idea，且看不出子节点相对父节点的退化。根节点（无父）保持
    # baseline_time_us。
    before_source = "baseline"
    if before_eval_results:
        parent = _load_json(before_eval_results)
        if parent is None:
            raise ReviewEvidenceError(
                f"缺少父变体评估结果（门禁2 修改前锚点）: {before_eval_results}"
            )
        parent_rows = {}
        for group in ("target", "generalization"):
            for entry in (parent.get("shape_results") or {}).get(group) or []:
                row = _shape_row(entry, group, before_key="evolved_time_us")
                if row is not None:
                    parent_rows[(group, row["case"])] = row
        missing = []
        for row in rows:
            key = (row["group"], row["case"])
            parent_row = parent_rows.get(key)
            if parent_row is None:
                missing.append(f"{row['group']}:{row['case']}")
                continue
            row["before_us"] = parent_row["before_us"]
        if missing:
            raise ReviewEvidenceError(
                f"父变体评估缺少 {len(missing)} 个 shape 的 evolved 时间"
                f"（如 {missing[:3]}），无法计算修改前锚点"
            )
        before_source = before_eval_results

    target_rows = [r for r in rows if r["group"] == "target"]
    aggregate = result.get("aggregate") or {}
    stat_rows = target_rows or rows
    baseline_ratios = [
        r["baseline_us"] / r["after_us"]
        for r in stat_rows
        if r.get("baseline_us") and r["baseline_us"] > 0 and r["after_us"] > 0
    ]
    derived_geomean = _geomean(baseline_ratios)
    candidate_stats = {
        "geomean_speedup": _safe_float(aggregate.get("target_geo_mean_speedup"))
        or _round(derived_geomean),
        "mean_speedup": _round(statistics.mean(baseline_ratios))
        if baseline_ratios
        else None,
        "median_speedup": _round(statistics.median(baseline_ratios))
        if baseline_ratios
        else None,
        "min_speedup": _safe_float(aggregate.get("target_min_speedup"))
        or (_round(min(baseline_ratios)) if baseline_ratios else None),
        "max_speedup": _safe_float(aggregate.get("target_max_speedup"))
        or (_round(max(baseline_ratios)) if baseline_ratios else None),
        "n_cases_valid": len(stat_rows),
        "n_cases_total": len(rows),
    }
    meta = {
        "mode": "ops",
        "eval_backend": result.get("eval_backend"),
        "device_id": result.get("device_id"),
        "shapes_mode": result.get("shapes_mode"),
        "gating": result.get("gating"),
        "measurement_mode": "evaluate_ops_direct",
        "n_cases": len(rows),
        "n_target_shapes": len(target_rows),
        "trials_per_case": trials,
        "eval_results": eval_path,
        "before_source": before_source,
    }
    caliber_issues = []
    if not result.get("eval_backend"):
        caliber_issues.append(
            "evaluation_results.json 缺少 eval_backend，无法确认测量口径"
        )
    return {
        "rows": rows,
        "meta": meta,
        "candidate_stats": candidate_stats,
        "before_stats": None,
        "caliber_issues": caliber_issues,
        "caliber_warnings": [],
    }


# ---------------------------------------------------------------------------
# 门禁 2：事实性提速 + 显著性门槛
# ---------------------------------------------------------------------------


def _compute_gate2(
    rows, meta, candidate_stats, caliber_issues, caliber_warnings, gain_pct, z_score
):
    stat_rows = [r for r in rows if r["group"] == "target"] or rows
    ratios = [(r["before_us"] / r["after_us"]) for r in stat_rows if r["after_us"] > 0]
    gm = _geomean(ratios)
    mean = statistics.mean(ratios) if ratios else None
    median = statistics.median(ratios) if ratios else None
    improvement_pct = (gm - 1.0) * 100.0 if gm is not None else None

    cvs = []
    for r in stat_rows:
        cv = _safe_float(r.get("cv_pct"))
        if cv is not None and cv >= 0:
            cvs.append(cv)
    trials = meta.get("trials_per_case") or 1
    sig_margin_pct = 0.0
    noise_basis = "none"
    if cvs:
        if len(cvs) >= 2:
            se_pct = math.sqrt(sum(float(c) ** 2 for c in cvs)) / len(cvs)
            noise_basis = f"per-case CV（n={len(cvs)}）"
        else:
            se_pct = float(cvs[0]) / math.sqrt(max(1, trials))
            noise_basis = f"单 case CV/{max(1, trials)} trials"
        sig_margin_pct = z_score * se_pct
    required_pct = max(gain_pct, sig_margin_pct)

    reasons = []
    if caliber_issues:
        reasons.extend(caliber_issues)
        verdict = "fail"
    elif improvement_pct is None:
        reasons.append("没有可配对的有效 before/after 数据")
        verdict = "fail"
    elif improvement_pct <= 0:
        reasons.append(f"相对修改前无提速（geomean {improvement_pct:.2f}%）")
        verdict = "fail"
    elif len(stat_rows) == 1 and not cvs and trials < 2:
        reasons.append(
            "数据集只有 1 个 case 且 repeats<2；单次测量无法排除随机波动，"
            "需用 quick-batch --repeats=3 复测"
        )
        verdict = "inconclusive"
    elif (
        meta.get("mode") == "lingxi"
        and not cvs
        and trials < 2
        and improvement_pct < 5.0
    ):
        reasons.append(
            f"单次 quick-batch 测量（repeats={trials}）且提升 {improvement_pct:.2f}% "
            "< 5%，不足以排除随机波动；需用 quick-batch --repeats=3 复测确认"
        )
        verdict = "inconclusive"
    elif improvement_pct >= required_pct:
        verdict = "pass"
    else:
        reasons.append(
            f"提升 {improvement_pct:.2f}% 未越过显著性门槛 {required_pct:.2f}%"
            f"（gain_threshold={gain_pct:.1f}%, noise={sig_margin_pct:.2f}%）"
        )
        verdict = "inconclusive"

    confidence = "low"
    if verdict == "pass":
        confidence = (
            "high" if improvement_pct >= max(required_pct * 2.0, 5.0) else "medium"
        )

    return {
        "verdict": verdict,
        "confidence": confidence,
        "geomean_ratio_vs_before": _round(gm),
        "mean_ratio_vs_before": _round(mean),
        "median_ratio_vs_before": _round(median),
        "improvement_pct": _round(improvement_pct, 2),
        "gain_threshold_pct": gain_pct,
        "significance_margin_pct": _round(sig_margin_pct, 2),
        "required_pct": _round(required_pct, 2),
        "noise_basis": noise_basis,
        "n_stat_rows": len(stat_rows),
        "candidate_stats": candidate_stats,
        "reasons": reasons,
        "caliber_warnings": caliber_warnings,
    }


# ---------------------------------------------------------------------------
# 门禁 3：by-case 分布 / 单 case 拉动检测
# ---------------------------------------------------------------------------


def _compute_gate3(
    rows,
    gain_pct,
    min_improved_fraction,
    dominant_share_threshold,
    severe_regression_ratio,
):
    thresholds = {
        "improved_ratio": 1.0 + gain_pct / 100.0,
        "regressed_ratio": 1.0 - gain_pct / 100.0,
    }
    enriched = []
    for row in rows:
        ratio = row["before_us"] / row["after_us"] if row["after_us"] > 0 else None
        if ratio is None:
            continue
        if ratio >= thresholds["improved_ratio"]:
            status = "improved"
        elif ratio <= thresholds["regressed_ratio"]:
            status = "regressed"
        else:
            status = "flat"
        enriched.append(
            {
                **row,
                "ratio": ratio,
                "delta_us": row["before_us"] - row["after_us"],
                "status": status,
            }
        )
    if not enriched:
        return {
            "verdict": "fail",
            "reasons": ["没有可计算的 per-case 比值"],
            "per_case": [],
            "n_cases": 0,
        }

    n = len(enriched)
    improved = [r for r in enriched if r["status"] == "improved"]
    regressed = [r for r in enriched if r["status"] == "regressed"]
    flat = [r for r in enriched if r["status"] == "flat"]

    savings = [max(0.0, r["delta_us"]) for r in enriched]
    total_saving = sum(savings)
    dominant = max(enriched, key=lambda r: max(0.0, r["delta_us"]))
    dominant_saving = max(0.0, dominant["delta_us"])
    dominant_share = (dominant_saving / total_saving) if total_saving > 0 else 0.0
    others = [r for r in enriched if r["id"] != dominant["id"]]
    gm_excl = _geomean([r["before_us"] / r["after_us"] for r in others])
    gm_all = _geomean([r["before_us"] / r["after_us"] for r in enriched])
    worst = min(enriched, key=lambda r: r["ratio"])

    reasons = []
    if n == 1:
        if enriched[0]["ratio"] > 1.0:
            verdict = "pass"
            reasons.append(
                "dataset_single_case: 用例集只有 1 个 case，无 by-case 分布可判"
            )
        else:
            verdict = "fail"
            reasons.append("single_case_no_improvement")
    else:
        if not improved:
            reasons.append("no_case_improved: 没有任何 case 越过提升门槛")
        if dominant_share >= dominant_share_threshold and (
            gm_excl is None or gm_excl < thresholds["improved_ratio"]
        ):
            reasons.append(
                f"single_case_driven: 主导 case {dominant['id']} 占正向收益 "
                f"{dominant_share:.0%}，剔除后 geomean={gm_excl or 1.0:.3f}x"
            )
        if len(improved) / n < min_improved_fraction and (
            gm_excl is None or gm_excl < thresholds["improved_ratio"]
        ):
            reasons.append(f"minority_cases_only: 仅 {len(improved)}/{n} case 提升")
        if worst["ratio"] < severe_regression_ratio:
            reasons.append(
                f"severe_case_regression: {worst['id']} 回退到 {worst['ratio']:.3f}x"
                f"（< {severe_regression_ratio:.2f}）"
            )
        gen_regressed = [r for r in regressed if r["group"] == "generalization"]
        if gen_regressed:
            reasons.append(
                "generalization_regression: "
                + ", ".join(f"{r['id']}={r['ratio']:.3f}x" for r in gen_regressed[:5])
            )
        verdict = "fail" if reasons else "pass"

    return {
        "verdict": verdict,
        "reasons": reasons,
        "n_cases": n,
        "n_improved": len(improved),
        "n_regressed": len(regressed),
        "n_flat": len(flat),
        "improved_fraction": _round(len(improved) / n),
        "geomean_ratio": _round(gm_all),
        "geomean_ratio_excl_dominant": _round(gm_excl),
        "dominant_case": dominant["id"],
        "dominant_case_share": _round(dominant_share),
        "dominant_case_ratio": _round(dominant["ratio"]),
        "worst_case": worst["id"],
        "worst_ratio": _round(worst["ratio"]),
        "thresholds": {
            "gain_threshold_pct": gain_pct,
            "min_improved_fraction": min_improved_fraction,
            "dominant_share_threshold": dominant_share_threshold,
            "severe_regression_ratio": severe_regression_ratio,
        },
        "per_case": sorted(enriched, key=lambda r: r["ratio"], reverse=True),
    }


# ---------------------------------------------------------------------------
# 门禁 1：代码是否有实质改动（semantic idea→code 由 reviewer 判定）
# ---------------------------------------------------------------------------


def _strip_code_noise(text, ext):
    """去掉注释与空白，用于识别「仅注释/格式」改动。"""
    if ext in (".py",):
        text = re.sub(r"#.*", "", text)
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return re.sub(r"\s+", "", text)


def _iter_code_files(root):
    if not os.path.isdir(root):
        return {}
    found = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _DIFF_IGNORE_DIRS)
        for name in sorted(filenames):
            lower = name.lower()
            if name in _DIFF_IGNORE_NAMES or lower.endswith(_DIFF_IGNORE_EXTS):
                continue
            ext = os.path.splitext(name)[1].lower()
            if ext not in _CODE_EXTS:
                continue
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, root).replace("\\", "/")
            found[rel] = full
    return found


def _compute_gate1(before_dir, after_dir, diff_output=None, partial_after_tree=False):
    """对比修改前/后代码树。

    partial_after_tree=True（ops 的 modified_files/）：after 目录只包含改动文件，
    不能把 before 中未出现在 after 的文件当成删除——只比较 after 中存在的文件。
    """
    before_files = _iter_code_files(before_dir)
    after_files = _iter_code_files(after_dir)
    if not before_files:
        # ops 路径的 modified_files 只含改动文件，修改前目录应有原始代码；
        # 两者任一为空都说明快照证据不完整。
        missing_before = True
    else:
        missing_before = False

    changed = []
    patch_chunks = []
    compare_paths = (
        sorted(after_files)
        if partial_after_tree
        else sorted(set(before_files) | set(after_files))
    )
    for rel in compare_paths:
        bpath = before_files.get(rel)
        apath = after_files.get(rel)
        before_text = _read_text(bpath) if bpath else ""
        after_text = _read_text(apath) if apath else ""
        if before_text == after_text:
            continue
        ext = os.path.splitext(rel)[1].lower()
        cosmetic = _strip_code_noise(before_text, ext) == _strip_code_noise(
            after_text, ext
        )
        diff_lines = list(
            difflib.unified_diff(
                before_text.splitlines(),
                after_text.splitlines(),
                fromfile=f"before/{rel}",
                tofile=f"after/{rel}",
                lineterm="",
            )
        )
        added = sum(
            1
            for line in diff_lines
            if line.startswith("+") and not line.startswith("+++")
        )
        removed = sum(
            1
            for line in diff_lines
            if line.startswith("-") and not line.startswith("---")
        )
        changed.append(
            {
                "path": rel,
                "added_lines": added,
                "removed_lines": removed,
                "cosmetic_only": cosmetic,
            }
        )
        patch_chunks.extend(diff_lines)

    if diff_output and patch_chunks:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(diff_output)), exist_ok=True)
            with open(diff_output, "w", encoding="utf-8") as f:
                f.write("\n".join(patch_chunks) + "\n")
        except OSError:
            LOGGER.warning("无法写入 diff 文件: %s", diff_output)

    meaningful = [c for c in changed if not c["cosmetic_only"]]
    reasons = []
    if missing_before:
        reasons.append(f"修改前代码快照缺失或为空: {before_dir}")
    if not changed:
        reasons.append("未检测到任何代码改动（kernel_unchanged）")
    elif not meaningful:
        reasons.append("改动仅涉及注释/空白格式（cosmetic_only）")
    verdict = "fail" if reasons else "pass"

    return {
        "verdict": verdict,
        "changed_files": changed,
        "changed_file_count": len(changed),
        "meaningful_changed_file_count": len(meaningful),
        "added_lines": sum(c["added_lines"] for c in changed),
        "removed_lines": sum(c["removed_lines"] for c in changed),
        "cosmetic_only": bool(changed) and not meaningful,
        "diff_path": diff_output,
        "semantic_verified": False,
        "reasons": reasons,
        "diff_excerpt": _clip_text("\n".join(patch_chunks), 12000),
    }


# ---------------------------------------------------------------------------
# 反馈：平均/geomean/by-case 测量（reviewer → worker 的统一格式）
# ---------------------------------------------------------------------------


def _compact_case_table(rows, max_rows=80):
    if not rows:
        return "（无）"
    ordered = sorted(rows, key=lambda r: r.get("ratio") or 0.0, reverse=True)
    if len(ordered) > max_rows:
        half_rows = max_rows // 2
        head = ordered[:half_rows]
        tail_start = len(ordered) - half_rows
        tail = ordered[tail_start:]
        selected = head + tail
        omitted = len(ordered) - len(selected)
    else:
        selected = ordered
        omitted = 0
    lines = [
        "| id | group | before_us | after_us | speedup_vs_before | status | cv% |",
        "|---|---|---:|---:|---:|---|---:|",
    ]
    for r in selected:
        cv = r.get("cv_pct")
        lines.append(
            f"| {r.get('id')} | {r.get('group')} | {r['before_us']:.2f} | "
            f"{r['after_us']:.2f} | {r.get('ratio', 0):.3f}x | {r.get('status')} | "
            f"{'' if cv is None else f'{cv:.2f}'} |"
        )
    if omitted:
        lines.append(
            f"\n（表内省略 {omitted} 行；完整 by-case 数据见 evidence.rows / by_case_table.md）"
        )
    return "\n".join(lines)


def _auto_required_actions(gate1, gate2, gate3):
    actions = []
    if gate1["verdict"] != "pass":
        actions.append(
            "门禁1未过：让 idea 的核心机制在实际代码 diff 中有可指认的落地"
            "（禁止仅格式/注释/无关常量改动）"
        )
    if gate2["verdict"] == "fail":
        actions.append(
            "门禁2失败：相对修改前没有事实性提速；重新设计实现，不要用随机波动解释"
        )
    elif gate2["verdict"] == "inconclusive":
        actions.append(
            "门禁2不确定：在同卡用 `--quick-batch --repeats=3` 复测一次，"
            "仍不越过显著性门槛则不得计入 best"
        )
    if gate3["verdict"] != "pass":
        actions.append(
            "门禁3失败：按 by-case 表修正——扩大有效 case 覆盖、"
            "消除严重回退，或明确声明 shape 特化边界并重新评估"
            f"（原因: {'; '.join(gate3.get('reasons') or [])}）"
        )
    return actions


def _build_feedback(gate1, gate2, gate3, rows, meta, candidate_stats):
    ratio_rows = []
    for r in rows:
        ratio = r["before_us"] / r["after_us"] if r["after_us"] > 0 else None
        ratio_rows.append(
            {
                **{
                    "id": r["id"],
                    "group": r["group"],
                    "before_us": r["before_us"],
                    "after_us": r["after_us"],
                    "cv_pct": r.get("cv_pct"),
                },
                "ratio": ratio,
            }
        )
    # 复用 gate3 的 per_case（带 status）作为完整反馈；没有 gate3 行时退回裸比值。
    per_case = gate3.get("per_case") or ratio_rows
    return {
        "avg_speedup": candidate_stats.get("mean_speedup"),
        "geomean_speedup": candidate_stats.get("geomean_speedup"),
        "median_speedup": candidate_stats.get("median_speedup"),
        "min_speedup": candidate_stats.get("min_speedup"),
        "max_speedup": candidate_stats.get("max_speedup"),
        "vs_before_geomean_ratio": gate2.get("geomean_ratio_vs_before"),
        "vs_before_mean_ratio": gate2.get("mean_ratio_vs_before"),
        "vs_before_improvement_pct": gate2.get("improvement_pct"),
        "measurement": meta,
        "per_case": per_case,
        "per_case_summary": {
            "n_cases": gate3.get("n_cases"),
            "n_improved": gate3.get("n_improved"),
            "n_regressed": gate3.get("n_regressed"),
            "n_flat": gate3.get("n_flat"),
            "improved_fraction": gate3.get("improved_fraction"),
            "dominant_case": gate3.get("dominant_case"),
            "dominant_case_share": gate3.get("dominant_case_share"),
            "geomean_ratio_excl_dominant": gate3.get("geomean_ratio_excl_dominant"),
            "worst_case": gate3.get("worst_case"),
            "worst_ratio": gate3.get("worst_ratio"),
        },
        "required_actions": _auto_required_actions(gate1, gate2, gate3),
    }


def _render_feedback_md(report, by_case_path=None):
    fb = report["feedback"]
    meta = fb["measurement"]
    g2, g3 = report["gate2"], report["gate3"]
    lines = [
        "# Reviewer 测量反馈（门禁 1/2/3 证据）",
        "",
        f"- Reviewer: {report.get('reviewer', 'claude（待裁决）')}",
        f"- 测量口径: {meta.get('measurement_mode')} | "
        f"before={meta.get('before', {}).get('timing_method') or meta.get('eval_backend')} | "
        f"after={meta.get('after', {}).get('timing_method') or meta.get('eval_backend')} | "
        f"device={meta.get('after', {}).get('device_id', meta.get('device_id', 'N/A'))} | "
        f"warmup={meta.get('after', {}).get('warmup', 'N/A')} | "
        f"repeats/trials={meta.get('after', {}).get('repeats', meta.get('trials_per_case'))} | "
        f"cases={meta.get('n_cases')} | eval_backend={meta.get('eval_backend', 'N/A')}",
        f"- 平均速度（vs PyTorch）: mean={fb.get('avg_speedup')}x | "
        f"geomean={fb.get('geomean_speedup')}x | median={fb.get('median_speedup')}x",
        f"- 相对修改前: geomean={fb.get('vs_before_geomean_ratio')}x "
        f"({fb.get('vs_before_improvement_pct')}%) | mean={fb.get('vs_before_mean_ratio')}x | "
        f"显著性门槛>{g2.get('required_pct')}%",
        f"- By-case: improved={g3.get('n_improved')} / flat={g3.get('n_flat')} / "
        f"regressed={g3.get('n_regressed')} | 主导 case={g3.get('dominant_case')} "
        f"({g3.get('dominant_case_share')}) | 剔除主导后 geomean="
        f"{g3.get('geomean_ratio_excl_dominant')}x | worst={g3.get('worst_case')} "
        f"{g3.get('worst_ratio')}x",
        f"- 门禁判定: gate1={report['gate1']['verdict']} | gate2={g2['verdict']} | "
        f"gate3={g3['verdict']}",
        "",
        "## By-case 测量",
        "",
        _compact_case_table(g3.get("per_case") or []),
    ]
    if by_case_path:
        lines.extend(["", f"完整表: `{by_case_path}`"])
    actions = fb.get("required_actions") or []
    lines.extend(["", "## Reviewer → worker 必须动作", ""])
    if actions:
        lines.extend(f"{i}. {a}" for i, a in enumerate(actions, 1))
    else:
        lines.append("无（三门禁通过）")
    return "\n".join(lines)


def _write_by_case_table(report, path):
    rows = report.get("gate3", {}).get("per_case") or []
    lines = [
        "| id | group | before_us | after_us | speedup_vs_before | status | cv% |",
        "|---|---|---:|---:|---:|---|---:|",
    ]
    for r in rows:
        cv = r.get("cv_pct")
        lines.append(
            f"| {r.get('id')} | {r.get('group')} | {r['before_us']:.4f} | "
            f"{r['after_us']:.4f} | {r.get('ratio', 0):.4f}x | {r.get('status')} | "
            f"{'' if cv is None else f'{cv:.4f}'} |"
        )
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    except OSError:
        LOGGER.warning("无法写入 by-case 表: %s", path)


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def build_review_report(
    variant_dir,
    mode="lingxi",
    before_performance=None,
    eval_results=None,
    before_eval_results=None,
    before_code_dir=None,
    after_code_dir=None,
    idea_text="",
    implementation_note="",
    expected_cases=None,
    gain_pct=DEFAULT_GAIN_PCT,
    min_improved_fraction=DEFAULT_MIN_IMPROVED_FRACTION,
    dominant_share_threshold=DEFAULT_DOMINANT_SHARE,
    severe_regression_ratio=DEFAULT_SEVERE_REGRESSION_RATIO,
    z_score=DEFAULT_Z_SCORE,
    impl_trials=DEFAULT_IMPL_TRIALS,
    diff_output=None,
    write_by_case=True,
):
    """构建 review evidence（不调用外部 reviewer；语义门禁1由 reviewer 裁决）。"""
    variant_dir = os.path.abspath(variant_dir)

    if mode in ("lingxi", "source-specialized"):
        before_performance = before_performance or os.path.join(
            variant_dir, "review", "before", "performance.json"
        )
        eval_results = eval_results or os.path.join(variant_dir, "performance.json")
        before_code_dir = before_code_dir or os.path.join(
            variant_dir, "review", "before"
        )
        after_code_dir = after_code_dir or variant_dir
        # source-specialized（自定义多 kernel AscendC，build.sh + cann_bench +
        # ctypes .so）产出的 performance.json 与 quick-batch 同构，仅 timing_method
        # 前缀不同（cann_bench.* 而非 msprof.quick.*）。
        timing_prefix = (
            "cann_bench." if mode == "source-specialized" else "msprof.quick."
        )
        dataset = _build_lingxi_dataset(
            before_performance,
            eval_results,
            expected_cases,
            timing_prefix=timing_prefix,
        )
    elif mode == "ops":
        eval_results = eval_results or os.path.join(
            variant_dir, "evaluation_results.json"
        )
        # variant_dir = EVO_DIR/round_{r}/parallel_{p} → 上两级才是 EVO_DIR
        evo_dir = os.path.dirname(os.path.dirname(variant_dir))
        snapshot_dir = os.path.join(variant_dir, "review", "before")
        before_code_dir = before_code_dir or (
            snapshot_dir
            if os.path.isdir(snapshot_dir)
            else os.path.join(evo_dir, "shared", "original")
        )
        after_code_dir = after_code_dir or os.path.join(variant_dir, "modified_files")
        dataset = _build_ops_dataset(
            eval_results, impl_trials, before_eval_results=before_eval_results
        )
    else:
        raise ReviewEvidenceError(f"未知 mode: {mode}")

    diff_output = diff_output or os.path.join(variant_dir, "review", "code_diff.patch")
    gate1 = _compute_gate1(
        before_code_dir, after_code_dir, diff_output, partial_after_tree=(mode == "ops")
    )
    gate2 = _compute_gate2(
        dataset["rows"],
        dataset["meta"],
        dataset["candidate_stats"],
        dataset["caliber_issues"],
        dataset["caliber_warnings"],
        gain_pct,
        z_score,
    )
    gate3 = _compute_gate3(
        dataset["rows"],
        gain_pct,
        min_improved_fraction,
        dominant_share_threshold,
        severe_regression_ratio,
    )
    feedback = _build_feedback(
        gate1,
        gate2,
        gate3,
        dataset["rows"],
        dataset["meta"],
        dataset["candidate_stats"],
    )
    deterministic_pass = all(g["verdict"] == "pass" for g in (gate1, gate2, gate3))

    report = {
        "schema_version": 1,
        "mode": mode,
        "variant_dir": variant_dir,
        "idea": {
            "text": _clip_text(idea_text, 6000),
            "length": len(idea_text or ""),
        },
        "implementation_note": _clip_text(implementation_note, 6000),
        "measurement": dataset["meta"],
        "candidate_stats": dataset["candidate_stats"],
        "before_stats": dataset["before_stats"],
        "rows": dataset["rows"],
        "gate1": gate1,
        "gate2": gate2,
        "gate3": gate3,
        "deterministic_overall": "pass" if deterministic_pass else "fail",
        "feedback": feedback,
    }

    if write_by_case:
        by_case_path = os.path.join(variant_dir, "review", "by_case_table.md")
        _write_by_case_table(report, by_case_path)
        feedback["by_case_table_path"] = by_case_path
    return report


def _serialize_report(report):
    """去掉超大内部字段（完整 precedence 保留在 by_case_table.md）。"""
    out = dict(report)
    gate3 = dict(report.get("gate3") or {})
    gate3["per_case"] = [
        {k: v for k, v in row.items() if k != "rows"}
        for row in (gate3.get("per_case") or [])
    ]
    out["gate3"] = gate3
    gate1 = dict(report.get("gate1") or {})
    gate1.pop("diff_excerpt", None)
    out["gate1"] = gate1
    return out


def recompute_review_gates(
    variant_dir, mode="lingxi", expected_cases=None, before_eval_results=None
):
    """refine 复核用：从磁盘原始产物重算确定性门禁（不信上报文本里的数字）。

    Returns dict {gate1, gate2, gate3, deterministic_overall}。
    Raises ReviewEvidenceError（证据缺失/口径不可比）。
    """
    report = build_review_report(
        variant_dir=variant_dir,
        mode=mode,
        expected_cases=expected_cases,
        before_eval_results=before_eval_results,
        write_by_case=False,
        diff_output=None,
    )
    return {
        "gate1": report["gate1"],
        "gate2": report["gate2"],
        "gate3": report["gate3"],
        "deterministic_overall": report["deterministic_overall"],
    }


def write_eval_review_block(
    eval_results_path,
    report,
    reviewer="claude",
    overall=None,
    reviewed_phase="final",
    gate1_verdict=None,
    gate1_evidence=None,
    reviewer_raw_path=None,
    evidence_path=None,
):
    """把证据确定性写入 evaluation_results.json 顶层 implementation_review 块。

    - gate2/gate3/feedback 一律取自 report（reviewer 不得手填数字）；
    - gate1 语义 verdict 由 reviewer 传入（门禁1 的 idea→code 映射无法脚本化）；
    - overall=accept 仅在确定性门禁全 pass 且语义 gate1=pass 时成立，否则降级 reject。
    """
    deterministic = report.get("deterministic_overall")
    semantic_gate1 = gate1_verdict or report["gate1"]["verdict"]
    effective_overall = overall or (
        "accept" if deterministic == "pass" and semantic_gate1 == "pass" else "reject"
    )
    if effective_overall in ("accept", "accept_unverified") and (
        deterministic != "pass" or semantic_gate1 != "pass"
    ):
        effective_overall = "reject"
    if effective_overall == "accept_unverified" and not reviewer.startswith("fallback"):
        effective_overall = "reject"

    variant_dir = os.path.abspath(report.get("variant_dir") or "")

    def _rel(path):
        if not path:
            return None
        abspath = os.path.abspath(path)
        try:
            rel = os.path.relpath(abspath, variant_dir)
        except ValueError:
            return abspath
        return abspath if rel.startswith("..") else rel.replace(os.sep, "/")

    gate1 = dict(report.get("gate1") or {})
    gate1["deterministic_verdict"] = gate1.get("verdict")
    gate1["verdict"] = semantic_gate1
    if isinstance(gate1_evidence, dict):
        gate1.update(gate1_evidence)

    block = {
        "schema_version": 1,
        "reviewer": reviewer,
        "overall": effective_overall,
        "reviewed_phase": reviewed_phase,
        "gate1": gate1,
        "gate2": report["gate2"],
        "gate3": report["gate3"],
        "feedback": report["feedback"],
        "evidence_path": _rel(evidence_path),
    }
    raw_rel = _rel(reviewer_raw_path)
    if raw_rel:
        block["reviewer_raw_path"] = raw_rel

    with open(eval_results_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    data["implementation_review"] = block
    tmp = eval_results_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, eval_results_path)
    return block


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Build deterministic evidence for the reviewer "
        "implementation-review gate (门禁 1/2/3)."
    )
    parser.add_argument(
        "--mode", default="lingxi", choices=["lingxi", "ops", "source-specialized"]
    )
    parser.add_argument("--variant-dir", required=True)
    parser.add_argument(
        "--before-performance",
        default=None,
        help="lingxi: 修改前 quick-batch performance.json",
    )
    parser.add_argument(
        "--eval-results",
        default=None,
        help="ops: evaluation_results.json；lingxi: 候选 performance.json",
    )
    parser.add_argument(
        "--before-eval-results",
        default=None,
        help="ops 门禁2 修改前锚点：父变体 evaluation_results.json"
        "（根节点不传，默认对比原始 baseline）",
    )
    parser.add_argument("--before-code-dir", default=None)
    parser.add_argument("--after-code-dir", default=None)
    parser.add_argument("--idea-file", default=None)
    parser.add_argument("--implementation-note", default=None)
    parser.add_argument(
        "--output", default=None, help="默认 <variant>/review/evidence.json"
    )
    parser.add_argument(
        "--feedback-md", default=None, help="默认 <variant>/review/review_feedback.md"
    )
    parser.add_argument("--expected-cases", type=int, default=None)
    parser.add_argument("--gain-threshold-pct", type=float, default=DEFAULT_GAIN_PCT)
    parser.add_argument(
        "--min-improved-fraction", type=float, default=DEFAULT_MIN_IMPROVED_FRACTION
    )
    parser.add_argument(
        "--dominant-share-threshold", type=float, default=DEFAULT_DOMINANT_SHARE
    )
    parser.add_argument(
        "--severe-regression-ratio", type=float, default=DEFAULT_SEVERE_REGRESSION_RATIO
    )
    parser.add_argument("--z-score", type=float, default=DEFAULT_Z_SCORE)
    parser.add_argument(
        "--impl-trials",
        type=int,
        default=DEFAULT_IMPL_TRIALS,
        help="ops 单 shape 评估的 trials 数（默认 50）",
    )
    parser.add_argument(
        "--write-eval-block",
        nargs="?",
        const="__auto__",
        default=None,
        metavar="EVAL_JSON",
        help="把证据确定性写入 evaluation_results.json 顶层 "
        "implementation_review 块（缺省路径 <variant>/"
        "evaluation_results.json）",
    )
    parser.add_argument(
        "--reviewer",
        default="claude",
        help="implementation_review.reviewer 标签（默认 claude）",
    )
    parser.add_argument(
        "--overall",
        default=None,
        choices=["accept", "reject", "revise", "accept_unverified"],
        help="reviewer 语义结论；accept 需确定性三门禁全 pass",
    )
    parser.add_argument("--reviewed-phase", default="final")
    parser.add_argument(
        "--gate1-verdict",
        default=None,
        choices=["pass", "fail"],
        help="reviewer 对门禁1（idea→code）的语义裁决",
    )
    parser.add_argument(
        "--gate1-evidence",
        default=None,
        help="JSON 文件：{idea_to_code:[...], issues:[...]}",
    )
    parser.add_argument(
        "--reviewer-raw",
        default=None,
        help="reviewer 原始裁决 JSON 路径（写入 reviewer_raw_path）",
    )
    args = parser.parse_args(argv)

    variant_dir = os.path.abspath(args.variant_dir)
    output = args.output or os.path.join(variant_dir, "review", "evidence.json")
    feedback_md = args.feedback_md or os.path.join(
        variant_dir, "review", "review_feedback.md"
    )

    idea_text = _read_text(args.idea_file) if args.idea_file else ""
    note_text = _read_text(args.implementation_note) if args.implementation_note else ""

    try:
        report = build_review_report(
            variant_dir=variant_dir,
            mode=args.mode,
            before_performance=args.before_performance,
            eval_results=args.eval_results,
            before_eval_results=args.before_eval_results,
            before_code_dir=args.before_code_dir,
            after_code_dir=args.after_code_dir,
            idea_text=idea_text,
            implementation_note=note_text,
            expected_cases=args.expected_cases,
            gain_pct=args.gain_threshold_pct,
            min_improved_fraction=args.min_improved_fraction,
            dominant_share_threshold=args.dominant_share_threshold,
            severe_regression_ratio=args.severe_regression_ratio,
            z_score=args.z_score,
            impl_trials=args.impl_trials,
        )
    except ReviewEvidenceError as exc:
        payload = {
            "schema_version": 1,
            "mode": args.mode,
            "variant_dir": variant_dir,
            "error": str(exc),
            "deterministic_overall": "evidence_error",
        }
        os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
        with open(output, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        LOGGER.error("REVIEW_EVIDENCE_ERROR: %s", exc)
        return 3

    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    report["reviewer"] = args.reviewer
    with open(output, "w", encoding="utf-8") as f:
        json.dump(_serialize_report(report), f, ensure_ascii=False, indent=2)
    os.makedirs(os.path.dirname(os.path.abspath(feedback_md)), exist_ok=True)
    with open(feedback_md, "w", encoding="utf-8") as f:
        f.write(
            _render_feedback_md(report, report["feedback"].get("by_case_table_path"))
        )

    if args.write_eval_block is not None:
        eval_path = (
            os.path.join(variant_dir, "evaluation_results.json")
            if args.write_eval_block == "__auto__"
            else os.path.abspath(args.write_eval_block)
        )
        gate1_evidence = None
        if args.gate1_evidence:
            with open(args.gate1_evidence, "r", encoding="utf-8") as f:
                gate1_evidence = json.load(f)
        try:
            write_eval_review_block(
                eval_path,
                report,
                reviewer=args.reviewer,
                overall=args.overall,
                reviewed_phase=args.reviewed_phase,
                gate1_verdict=args.gate1_verdict,
                gate1_evidence=gate1_evidence,
                reviewer_raw_path=args.reviewer_raw,
                evidence_path=output,
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            LOGGER.error("write-eval-block failed: %s", exc)
            return 2

    DATA_LOGGER.info(
        "%s",
        json.dumps(
            {
                "deterministic_overall": report["deterministic_overall"],
                "gate1": report["gate1"]["verdict"],
                "gate2": report["gate2"]["verdict"],
                "gate3": report["gate3"]["verdict"],
                "gate2_improvement_pct": report["gate2"]["improvement_pct"],
                "gate2_required_pct": report["gate2"]["required_pct"],
                "dominant_case_share": report["gate3"]["dominant_case_share"],
                "n_improved": report["gate3"]["n_improved"],
                "n_cases": report["gate3"]["n_cases"],
                "feedback_md": feedback_md,
                "evidence_json": output,
            },
            ensure_ascii=False,
        ),
    )

    return 0 if report["deterministic_overall"] == "pass" else 2


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    sys.exit(main())
