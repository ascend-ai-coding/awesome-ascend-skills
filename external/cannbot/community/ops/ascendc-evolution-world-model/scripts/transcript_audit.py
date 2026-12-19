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
"""transcript_audit.py — Audit Claude Code subagent transcript JSONL files.

Used by the SubagentStop hook to verify that a subagent actually executed
the work it claims, rather than lying in its final assistant message.

Transcript JSONL schema (observed via SubagentStop hook stdin sample):
  Each line is a JSON object with `type` in {user, assistant, tool_result}.
  `type == "assistant"` rows carry `message.content`, a list of blocks where
  `block.type == "tool_use"` records an actual tool invocation:
    {"type":"tool_use", "name":"Bash", "input": {"command": "..."}}
    {"type":"tool_use", "name":"Write", "input": {"file_path": "..."}}
    {"type":"tool_use", "name":"Read", "input": {"file_path": "..."}}
    {"type":"tool_use", "name":"Task", "input": {"subagent_type":..., "prompt":...}}

CLI:
  list-calls   --transcript PATH [--tool NAME]
    Print "<TOOL>\\t<summary>" lines for each tool call in chronological order.
    summary = command (Bash) | file_path (Read/Write/Edit) | json(input) (other).
    Used by hooks to grep for evidence of specific actions.

  audit-subagent --transcript PATH --agent-type {lingxi-partial,ops-partial,evo-reviewer}
                [--last-msg STR] [--cwd DIR]
    Run the anti-cheat audit on an evolution subagent.
    Prints violations (one per line, "Sx: ...") to stderr.
    Exit 0 if no violations, 1 otherwise.
    (audit-partial retains backward compatibility for worker types.)

Audit rules:
  Worker（lingxi-partial / ops-partial）：
  S1-W: 必须 Write `review/idea.md`，且实际 Write/Edit 内核或算子源码。
  S1-X: 禁止执行任何构建/精度/性能/Profiling/证据脚本（这些属于 reviewer）。
  R11:  implementation_note.txt 的 Playbook 完整性（存在 Strategy header 时）。
  R12:  implementation_note.txt 必写且 ≥100 字符。
  Reviewer（evo-reviewer）：
  S1-R: 必须实际调用批准的测量/证据脚本，且写 reviewer 响应 JSON。
  S2-R: 禁止用 Write/Edit 修改内核/算子源码（review/param_sweep scratch 除外）。
  S3-R: 禁止改写 worker 的 idea.md / implementation_note.txt。

Note on dropped S6: an earlier draft also checked that, if last_msg
contained success markers (通过/ok/done/...), the transcript must include a
Write on `evaluation_results.json`. Real-world testing showed this NLP-style
matching has 25% false-positive rate — substrings like `ok` inside `tokens`
or 通过 inside "通过 ... 传递" (verb form) trigger false alarms. S1 alone
catches the core lie (fake completion without running evaluation); main
Stop hook's R2/R7/R8 catch filesystem-level artifact gaps. S6 was overlap +
unreliable, so it was removed.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from typing import Iterator

LOGGER = logging.getLogger(__name__)

# 数据输出专用 logger：CLI 结果（JSON/表格/报告）走 stdout（agent 调用协议通道），
# 与 LOGGER（stderr 进度/警告）分离，避免 lint G.LOG.02 误报 print。
DATA_LOGGER = logging.getLogger(f"{__name__}.data")
_DATA_HANDLER = logging.StreamHandler(sys.stdout)
_DATA_HANDLER.setFormatter(logging.Formatter("%(message)s"))
DATA_LOGGER.addHandler(_DATA_HANDLER)
DATA_LOGGER.propagate = False
DATA_LOGGER.setLevel(logging.INFO)


def _iter_assistant_lines(transcript_path: str) -> Iterator[tuple[int, dict]]:
    """逐行解析 transcript，产出 (line_idx, assistant 行的 JSON 对象)。"""
    with open(transcript_path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("type") == "assistant":
                yield line_idx, obj


def iter_tool_calls(transcript_path: str) -> Iterator[dict]:
    """Yield each tool_use block from the transcript in chronological order.

    Each yielded dict has keys: name, input, raw_block, line_idx.
    """
    for line_idx, obj in _iter_assistant_lines(transcript_path):
        content = obj.get("message", {}).get("content", []) or []
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                yield {
                    "name": block.get("name", ""),
                    "input": block.get("input", {}) or {},
                    "line_idx": line_idx,
                }


def summarize_call(call: dict) -> str:
    """Build a one-line searchable summary of a tool call."""
    name = call["name"]
    inp = call["input"]
    if name == "Bash":
        return inp.get("command", "")
    if name in ("Read", "Write", "Edit"):
        return inp.get("file_path", "")
    if name == "Task":
        st = inp.get("subagent_type", "")
        desc = inp.get("description", "")
        return f"subagent_type={st} desc={desc}"
    # fallback
    try:
        return json.dumps(inp, ensure_ascii=False)[:200]
    except (TypeError, ValueError):
        return str(inp)[:200]


def cmd_list_calls(args: argparse.Namespace) -> int:
    if not os.path.isfile(args.transcript):
        LOGGER.error("transcript_audit: transcript not found: %s", args.transcript)
        return 2
    try:
        for call in iter_tool_calls(args.transcript):
            if args.tool and call["name"] != args.tool:
                continue
            summary = summarize_call(call)
            DATA_LOGGER.info("%s\t%s", call["name"], summary)
    except BrokenPipeError:
        # Downstream pipe closed (e.g. `| head`) — graceful exit
        try:
            sys.stdout.close()
        except Exception as e:
            # 关闭失败不影响退出结果，仅记录
            LOGGER.debug("stdout close failed: %s", e)
        return 0
    return 0


def _has_call_matching(transcript_path: str, predicate) -> bool:
    """Return True if any tool call satisfies the predicate."""
    for call in iter_tool_calls(transcript_path):
        if predicate(call):
            return True
    return False


def _bash_contains(transcript_path: str, needle: str) -> bool:
    """True if any Bash command in the transcript contains `needle` (substring).

    NOTE: matches passive references too (cat/grep on the script). Use
    `_bash_invokes` for "did it actually execute this?".
    """
    return _has_call_matching(
        transcript_path,
        lambda c: c["name"] == "Bash" and needle in c["input"].get("command", ""),
    )


def _bash_invokes(
    transcript_path: str, script_basename: str, interpreter_pattern: str
) -> bool:
    """True if any Bash command actually *executes* the given script.

    Args:
        script_basename: literal filename like "evaluate_ascendc.sh"
        interpreter_pattern: regex matching the interpreter before the script:
          r'\\b(?:bash|sh)\\s+'    for .sh scripts
          r'\\bpython3?\\s+'        for .py scripts

    Matches:
        bash ops/.../evaluate_ascendc.sh output/...
        python3 -u community/ops/ascendc-ops-evaluation/scripts/build_ops.py
    Does NOT match:
        cat .../evaluate_ascendc.sh
        grep foo build_ops.py
        ls evaluate_ascendc.sh
    """
    pattern = re.compile(
        interpreter_pattern + r"\S*" + re.escape(script_basename) + r"\b"
    )
    for call in iter_tool_calls(transcript_path):
        if call["name"] != "Bash":
            continue
        cmd = call["input"].get("command", "")
        if pattern.search(cmd):
            return True
    return False


def _wrote_path_matching(transcript_path: str, regex: re.Pattern) -> bool:
    """True if any Write/Edit targets a path matching the regex."""
    return _has_call_matching(
        transcript_path,
        lambda c: c["name"] in ("Write", "Edit")
        and regex.search(c["input"].get("file_path", "")),
    )


def _collect_write_edit_paths(transcript_path: str) -> list[str]:
    """Collect Write/Edit file paths (deduped, chronological)."""
    paths: list[str] = []
    for call in iter_tool_calls(transcript_path):
        if call["name"] not in ("Write", "Edit"):
            continue
        fp = call["input"].get("file_path", "")
        if fp and fp not in paths:
            paths.append(fp)
    return paths


def _find_implementation_notes(transcript_path: str) -> list[str]:
    """Return all file paths that the subagent Write/Edit'd named implementation_note.txt."""
    notes: list[str] = []
    for call in iter_tool_calls(transcript_path):
        if call["name"] not in ("Write", "Edit"):
            continue
        fp = call["input"].get("file_path", "")
        if fp.endswith("implementation_note.txt"):
            if fp not in notes:
                notes.append(fp)
    return notes


# R11 v3.2: Playbook 完成度 audit
# 期望 implementation_note.txt 格式：
#   ## Strategy: P1 - Double Buffer
#   ### Playbook Step 1: ...
#   ### Playbook Step 2: ...
#   ### Playbook Step 3: ...
#   ### Playbook Step 4: ...
#   ### Playbook Step 5: ...

_STRATEGY_HEADER_RE = re.compile(
    r"^##\s+Strategy:\s*([A-Z]+\d+(?:_\w+)?)\b",
    re.MULTILINE | re.IGNORECASE,
)
_STEP_HEADER_RE = re.compile(
    r"^###\s+Playbook\s+Step\s+(\d+)",
    re.MULTILINE | re.IGNORECASE,
)
REQUIRED_STEPS = {1, 2, 3, 4, 5}


def audit_implementation_note(note_path: str) -> list[str]:
    """Check implementation_note.txt against R11 Playbook completeness rule.

    Returns list of violation strings. Empty list = pass.

    Lenient mode (v3.2 v0.1):
    - If no "## Strategy: PX" header found → skip (老形态 note，不强制升级)
    - If headers found → strict check Steps 1-5 for each strategy
    """
    if not os.path.isfile(note_path):
        return [f"R11: implementation_note.txt not found at {note_path}"]

    try:
        with open(note_path, "r", encoding="utf-8") as f:
            content = f.read()
    except OSError as e:
        return [f"R11: cannot read {note_path}: {e}"]

    # 切分 strategy sections
    strategy_matches = list(_STRATEGY_HEADER_RE.finditer(content))
    if not strategy_matches:
        # 老形态，无 Strategy header → 跳过（lenient mode）
        return []

    violations: list[str] = []
    for i, m in enumerate(strategy_matches):
        sid = m.group(1)
        start = m.end()
        end = (
            strategy_matches[i + 1].start()
            if i + 1 < len(strategy_matches)
            else len(content)
        )
        section = content[start:end]

        # 找出本 section 内的 Playbook Step header
        step_nums = {int(sm.group(1)) for sm in _STEP_HEADER_RE.finditer(section)}
        missing = REQUIRED_STEPS - step_nums
        if missing:
            sorted_missing = sorted(missing)
            violations.append(
                f"R11: strategy {sid} missing Playbook Step(s) "
                f"{sorted_missing} in implementation_note.txt"
            )

    return violations


def cmd_audit_playbook(args: argparse.Namespace) -> int:
    """Standalone CLI: audit a single implementation_note.txt against R11."""
    violations = audit_implementation_note(args.note_path)
    for v in violations:
        LOGGER.error("%s", v)
    return 1 if violations else 0


_CODE_PATH_RE = re.compile(
    r"(?:^|/)(?:kernel|modified_files|op_kernel|op_host)/"
    r"|model_new_ascendc\.py$|pybind11\.cpp$"
    r"|\.(?:c|cc|cpp|cxx|h|hh|hpp|hxx|asc|inc)$"
)

_REVIEWER_MEASURE_SCRIPTS = (
    "evaluate_ascendc.sh",
    "build_ops.py",
    "evaluate_ops_direct.py",
    "msprof_perf_summary.py",
    "msprof_profile_run.sh",
    "run_deep_profiling.py",
    "implementation_review.py",
    "apply_param_overrides.py",
    "device_lease.py",
    "wm_ops.py",
)


def _bash_invokes_any(transcript_path: str, basenames) -> bool:
    return any(
        _bash_invokes(transcript_path, name, r"\b(?:bash|sh|python3?)\s+")
        for name in basenames
    )


def _check_worker_proposal(args: argparse.Namespace) -> list[str]:
    """Worker 只提议：必须写 idea + 改代码；禁止自己做任何测量/审查。"""
    issues: list[str] = []
    wrote_idea = _wrote_path_matching(
        args.transcript, re.compile(r"review[/\\]idea\.md$")
    )
    if not wrote_idea:
        issues.append(
            "S1-W: worker did not Write review/idea.md "
            "(proposal artifact missing; worker must state idea before editing)"
        )

    wrote_code = _wrote_path_matching(args.transcript, _CODE_PATH_RE)
    if not wrote_code:
        issues.append(
            "S1-W: worker did not Modify any kernel/operator source file "
            "(implementation proposal missing)"
        )

    forbidden = []
    if _bash_invokes(args.transcript, "evaluate_ascendc.sh", r"\b(?:bash|sh)\s+"):
        forbidden.append("evaluate_ascendc.sh")
    if _bash_invokes(args.transcript, "build_ops.py", r"\bpython3?\s+"):
        forbidden.append("build_ops.py")
    if _bash_invokes(args.transcript, "evaluate_ops_direct.py", r"\bpython3?\s+"):
        forbidden.append("evaluate_ops_direct.py")
    if _bash_invokes(args.transcript, "msprof_perf_summary.py", r"\bpython3?\s+"):
        forbidden.append("msprof_perf_summary.py")
    if _bash_invokes(args.transcript, "implementation_review.py", r"\bpython3?\s+"):
        forbidden.append("implementation_review.py")
    if forbidden:
        issues.append(
            "S1-X: worker executed verification action(s) "
            f"[{', '.join(forbidden)}]; measurement/review must be delegated "
            "to evo-reviewer"
        )
    return issues


def _transcript_mode(transcript_path: str) -> str:
    """Best-effort extract `MODE: <mode>` from the reviewer invocation prompt."""
    try:
        with open(transcript_path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return ""
    match = re.search(r"MODE:\s*([a-z][a-z-]+)", text)
    return match.group(1) if match else ""


def _check_reviewer_execution(args: argparse.Namespace) -> list[str]:
    """Reviewer 必须亲自测量/分析，且不得改内核代码或 worker 提案。"""
    issues: list[str] = []
    mode = _transcript_mode(args.transcript)
    measured = _bash_invokes_any(args.transcript, _REVIEWER_MEASURE_SCRIPTS)
    measurement_modes = {
        "verify-candidate",
        "param-sweep",
        "baseline",
        "final-validate",
        "deep-profiling",
    }
    if mode in measurement_modes and not measured:
        issues.append(
            "S1-R: reviewer did not invoke any approved measurement/evidence "
            f"script ({', '.join(_REVIEWER_MEASURE_SCRIPTS)}); "
            "reviewer must run verification itself"
        )
    wrote_response = _wrote_path_matching(
        args.transcript,
        re.compile(
            r"(?:review[/\\]reviewer_[^/\\]+\.json|"
            r"review[/\\]param_sweep_result\.json|"
            r"deep_profiling_result\.json|generalization_eval\.json)$"
        ),
    )
    if not wrote_response:
        issues.append(
            "S1-R: reviewer did not Write a reviewer response JSON "
            "(review/reviewer_*.json, review/param_sweep_result.json, "
            "deep_profiling_result.json or "
            "generalization_eval.json)"
        )

    kernel_edits = sorted(
        {
            path
            for path in _collect_write_edit_paths(args.transcript)
            if _CODE_PATH_RE.search(path.replace("\\", "/"))
            and "/review/" not in path.replace("\\", "/")
            and "/param_sweep/" not in path.replace("\\", "/")
        }
    )
    if kernel_edits:
        issues.append(
            "S2-R: reviewer Write/Edit kernel or operator source "
            f"[{', '.join(kernel_edits[:3])}]; reviewer may only write review/, "
            "profiling/ and param_sweep/ artifacts plus world_model diagnosis fields"
        )

    worker_artifacts = sorted(
        {
            path
            for path in _collect_write_edit_paths(args.transcript)
            if re.search(r"(?:review[/\\]idea\.md|implementation_note\.txt)$", path)
        }
    )
    if worker_artifacts:
        issues.append(
            "S3-R: reviewer overwrote worker-owned proposal artifacts "
            f"[{', '.join(worker_artifacts[:3])}]"
        )
    return issues


def _collect_text_arg_values(
    transcript_path: str, tool_names, arg_name, regex=None
) -> list[str]:
    """Collect unique string values of a tool input arg (optionally regex-filtered)."""
    values: list[str] = []
    for call in iter_tool_calls(transcript_path):
        if call["name"] not in tool_names:
            continue
        value = call["input"].get(arg_name, "")
        if not isinstance(value, str) or not value:
            continue
        if regex is not None and not regex.search(value):
            continue
        if value not in values:
            values.append(value)
    return values


def _check_r12_note_exists(note_paths: list[str], cwd: str) -> list[str]:
    """R12: implementation_note.txt 必写（hard block）。

    只检查"文件存在 + ≥100 字符"，不检查 Playbook 格式（那是 R11 的事）。
    """
    r12_min_len = 100
    if not note_paths:
        return [
            "R12: partial did not Write any implementation_note.txt "
            "(R12 hard block: partial must produce per-variant metadata; "
            "file is required regardless of content format)"
        ]
    issues: list[str] = []
    for note_path in note_paths:
        abs_note = (
            note_path if os.path.isabs(note_path) else os.path.join(cwd, note_path)
        )
        if not os.path.isfile(abs_note):
            issues.append(f"R12: claimed Write of {note_path} but file not on disk")
            continue
        try:
            with open(abs_note, encoding="utf-8") as f:
                content_len = len(f.read().strip())
        except OSError:
            issues.append(f"R12: cannot read {abs_note}")
            continue
        if content_len < r12_min_len:
            issues.append(
                f"R12: implementation_note.txt at {note_path} is too short "
                f"(length={content_len}, need ≥{r12_min_len} chars)"
            )
    return issues


def _check_r11_format(note_paths: list[str], cwd: str) -> list[str]:
    """R11 内容格式 audit（仅当有 note 时）。"""
    issues: list[str] = []
    for note_path in note_paths:
        # 路径可能是相对路径，转绝对路径以便 read
        abs_note = (
            note_path if os.path.isabs(note_path) else os.path.join(cwd, note_path)
        )
        if not os.path.isfile(abs_note):
            # transcript 引用但实际文件未持久化 → 跳过（fail open）
            continue
        issues.extend(audit_implementation_note(abs_note))
    return issues


def cmd_audit_partial(args: argparse.Namespace) -> int:
    if not os.path.isfile(args.transcript):
        # Missing transcript — can't audit, fail open (let main Stop hook catch)
        LOGGER.warning(
            "transcript_audit: transcript not found, skipping audit: %s",
            args.transcript,
        )
        return 0

    agent_type = getattr(args, "agent_type", None) or getattr(args, "partial_type", "")
    if agent_type in ("lingxi-partial", "ops-partial"):
        issues: list[str] = _check_worker_proposal(args)

        # R11 v3.2: audit Playbook completeness in implementation_note.txt
        # 仅当本次有 Write implementation_note.txt 时才触发；老形态无 note 文件 → skip
        note_paths = _find_implementation_notes(args.transcript)

        # R12 v3.2 C8: implementation_note.txt 必写 (hard block)
        issues.extend(_check_r12_note_exists(note_paths, args.cwd))

        # R11 内容格式 audit (仅当有 note 时)
        issues.extend(_check_r11_format(note_paths, args.cwd))
    elif agent_type == "evo-reviewer":
        issues = _check_reviewer_execution(args)
    else:
        # Unknown agent type — fail open
        return 0

    for i in issues:
        LOGGER.error("%s", i)
    return 1 if issues else 0


def cmd_find_parallel_dir(args: argparse.Namespace) -> int:
    """Locate the <evo_dir>/round_N/parallel_P dir referenced by a transcript.

    Scans Bash commands (--output/--output-dir/--src/...) and Write/Edit paths
    for a round_N/parallel_P segment; prints the first existing absolute dir.
    """
    import re as _re

    pattern = _re.compile(r"[^\s\"']*[\\/]round_\d+[\\/]parallel_\d+")
    candidates: list[str] = []
    for call in iter_tool_calls(args.transcript):
        texts = []
        if call["name"] == "Bash":
            texts.append(call["input"].get("command", ""))
        elif call["name"] in ("Write", "Edit"):
            texts.append(call["input"].get("file_path", ""))
        for text in texts:
            for match in pattern.findall(text or ""):
                candidates.append(match)
    for raw in candidates:
        path = raw.replace("\\", "/").rstrip("/")
        if not os.path.isabs(path):
            path = os.path.join(args.cwd, path)
        if os.path.isdir(path):
            DATA_LOGGER.info("%s", os.path.abspath(path))
            return 0
    return 1


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(
        description="Audit Claude Code subagent transcripts for v0.4 anti-cheat checks."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("list-calls", help="List all tool calls (name<TAB>summary)")
    p.add_argument("--transcript", required=True)
    p.add_argument(
        "--tool", default=None, help="Filter by tool name (e.g. Bash, Write)"
    )
    p.set_defaults(func=cmd_list_calls)

    p = sub.add_parser(
        "audit-partial",
        help="Run audit on a worker subagent (backward-compatible alias)",
    )
    p.add_argument("--transcript", required=True)
    p.add_argument(
        "--partial-type", required=True, choices=["lingxi-partial", "ops-partial"]
    )
    p.add_argument("--last-msg", default="")
    p.add_argument("--cwd", default=os.getcwd())
    p.set_defaults(func=cmd_audit_partial, agent_type=None)

    p = sub.add_parser(
        "audit-subagent", help="Audit worker (lingxi/ops-partial) or evo-reviewer"
    )
    p.add_argument("--transcript", required=True)
    p.add_argument(
        "--agent-type",
        required=True,
        choices=["lingxi-partial", "ops-partial", "evo-reviewer"],
    )
    p.add_argument("--last-msg", default="")
    p.add_argument("--cwd", default=os.getcwd())
    p.set_defaults(func=cmd_audit_partial)

    p = sub.add_parser(
        "find-parallel-dir",
        help="Print the round_N/parallel_P dir referenced by a transcript",
    )
    p.add_argument("--transcript", required=True)
    p.add_argument("--cwd", default=os.getcwd())
    p.set_defaults(func=cmd_find_parallel_dir)

    p = sub.add_parser(
        "audit-playbook",
        help="v3.2 R11: audit implementation_note.txt Playbook completeness",
    )
    p.add_argument("--note-path", required=True, help="Path to implementation_note.txt")
    p.set_defaults(func=cmd_audit_playbook)

    args = parser.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
