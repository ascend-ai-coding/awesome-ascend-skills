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
"""knowledge_eval.py — lingxi evo 知识卡片召回/使用评估。

输入：
  - query 事件日志（knowledge_events.py 写入的 JSONL）
  - 可选的 Claude/lingxi transcript（JSONL），用于提取 agent 实际 Read 的卡片

输出：
  - baseline 召回：agent 读到的卡片是否在该 query 的精确过滤结果 top-k 内
  - expanded 召回：同一 query 加 ``--recall-expand`` 后，读到的卡片是否在并集结果内
  - 每个 query / card 的明细与汇总

用法：
  python3 knowledge_eval.py report --event-log /path/events.jsonl \
      --transcript /path/run.log --replay --out /path/report.md
  python3 knowledge_eval.py record-use --event-log /path/events.jsonl \
      --query-id <id> --card X185 --action used --reason "..."
  python3 knowledge_eval.py record-outcome --event-log /path/events.jsonl \
      --round 1 --variant parallel_0 --speedup 1.23 --precision-passed
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    import yaml
except Exception:  # pragma: no cover
    yaml = None

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
from knowledge_events import (  # noqa: E402
    append_event,
    load_events,
    make_card_use_event,
    make_outcome_event,
)

try:  # local staging is optional: Lint/query paths must work without it
    from knowledge_local import stage_failures as _stage_failures
except Exception:  # pragma: no cover
    _stage_failures = None

CARD_PATH_RE = re.compile(
    r"(?:"
    r"cards/([padr])(\d+)[a-z0-9_]*\.md"
    r"|discovered/disc_x(\d+)\.md"
    r"|failure_patterns/f(\d+)[a-z0-9_]*\.md"
    r"|runbooks/performance/([padr])(\d+)[a-z0-9_]*\.md"
    r")",
    re.IGNORECASE,
)
QUERY_SCRIPT = (
    SCRIPTS_DIR.parent.parent / "ascendc-evolution-knowledge" / "scripts" / "query.py"
)
STRATEGY_QUERY_SCRIPT = SCRIPTS_DIR / "query_strategies.py"


def card_key(path_or_id: str | None) -> str | None:
    if not path_or_id:
        return None
    text = str(path_or_id)
    match = CARD_PATH_RE.search(text)
    if match:
        if match.group(1):
            return f"{match.group(1).upper()}{int(match.group(2))}"
        if match.group(3):
            return f"X{int(match.group(3))}"
        if match.group(4):
            return f"F{int(match.group(4))}"
        if match.group(5):
            return f"{match.group(5).upper()}{int(match.group(6))}"
    match = re.fullmatch(r"\s*([PADXRF])\s*0*(\d+)\s*", text, re.IGNORECASE)
    if match:
        return f"{match.group(1).upper()}{int(match.group(2))}"
    return None


def _ts(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def parse_transcript(path: Path) -> list[dict[str, Any]]:
    """从 Claude/lingxi JSONL 中提取 Read/Bash 触达的卡片。"""
    reads: list[dict[str, Any]] = []
    if not path or not path.exists():
        return reads
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        ts = _ts(row.get("timestamp") or row.get("ts")) or time.time()
        message = row.get("message") or {}
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict) or item.get("type") != "tool_use":
                continue
            name = item.get("name")
            payload = item.get("input") or {}
            if name == "Read":
                card_path = payload.get("file_path") or payload.get("path")
                key = card_key(card_path)
                if key:
                    reads.append(
                        {
                            "key": key,
                            "path": card_path,
                            "ts": ts,
                            "tool": "Read",
                            "source": "transcript",
                        }
                    )
            elif name == "Bash":
                command = str(payload.get("command") or "")
                for match in CARD_PATH_RE.finditer(command):
                    key = card_key(match.group(0))
                    if key:
                        reads.append(
                            {
                                "key": key,
                                "path": match.group(0),
                                "ts": ts,
                                "tool": "Bash",
                                "source": "transcript",
                            }
                        )
    # 合并同一 (key, ts) 的重复触达
    dedup: dict[tuple[str, int], dict[str, Any]] = {}
    for read in reads:
        dedup[(read["key"], int(read["ts"]))] = read
    return sorted(dedup.values(), key=lambda item: item["ts"])


def query_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    queries = [event for event in events if event.get("event") == "query"]
    queries.sort(key=lambda event: float(event.get("ts") or 0))
    return queries


def _result_ids(event: dict[str, Any], include_expanded: bool = True) -> set[str]:
    ids: set[str] = set()
    declared = event.get("expanded_ids" if include_expanded else "baseline_ids")
    if isinstance(declared, list):
        for value in declared:
            key = card_key(value)
            if key:
                ids.add(key)
        if ids:
            return ids
    for item in event.get("results") or []:
        if not isinstance(item, dict):
            continue
        if not include_expanded and item.get("source") == "expanded":
            continue
        key = card_key(item.get("id")) or card_key(item.get("doc_path"))
        if key:
            ids.add(key)
    return ids


def _replay(
    event: dict[str, Any],
    *,
    query_script: Path,
    limit: int,
    timeout: int = 60,
) -> set[str] | None:
    raw_args = [str(item) for item in event.get("args") or []]
    args: list[str] = []
    skip_next = False
    for item in raw_args:
        if skip_next:
            skip_next = False
            continue
        if item == "--event-log":
            skip_next = True
            continue
        if item in ("--no-event-log", "--recall-expand"):
            continue
        args.append(item)
    if not args:
        return None
    index_path = event.get("index_path")
    command = [sys.executable, str(query_script), *args]
    if query_script.name == "query.py":
        command.extend(["--recall-expand", "--limit", str(limit), "--no-event-log"])
        if index_path:
            command.extend(["--index-path", str(index_path)])
    else:
        command.append("--no-event-log")
    env = dict(os.environ)
    env["CANNBOT_KNOWLEDGE_EVENT_LOG"] = ""
    try:
        completed = subprocess.run(
            command,
            check=False,
            text=True,
            capture_output=True,
            timeout=timeout,
            env=env,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError:
        return None
    ids: set[str] = set()
    if isinstance(payload.get("results"), list):
        for item in payload["results"]:
            key = card_key(item.get("id")) or card_key(item.get("path"))
            if key:
                ids.add(key)
    if isinstance(payload.get("matched"), list):
        for item in payload["matched"]:
            key = card_key(item)
            if key:
                ids.add(key)
    return ids


def _match_query(
    read: dict[str, Any], queries: list[dict[str, Any]], window_s: float
) -> dict[str, Any] | None:
    if read.get("query_id"):
        for query in queries:
            if query.get("query_id") == read["query_id"]:
                return query
        return None
    candidates = [
        query
        for query in queries
        if float(query.get("ts") or 0) <= read["ts"]
        and read["ts"] - float(query.get("ts") or 0) <= window_s
    ]
    if not candidates:
        return None

    def rank(query: dict[str, Any]) -> tuple[int, float]:
        """优先同 session / round / variant"""
        same = 0
        for key in ("session_id", "round", "variant"):
            if read.get(key) and query.get(key) and read.get(key) == query.get(key):
                same += 1
        return same, float(query.get("ts") or 0)

    return max(candidates, key=rank)


def _guess_project(event_log: str | Path) -> Path:
    """Walk up from the event log to the project that owns ``.cannbot/``."""
    current = Path(event_log).expanduser().resolve().parent
    for path in (current, *current.parents):
        if (path / ".cannbot").is_dir():
            return path
    return current


def _discover_transcripts(
    args: argparse.Namespace, since_ts: float | None = None
) -> list[Path]:
    """Resolve transcript JSONL files without requiring a hand-typed path.

    The 79 session passed ``$EVO_DIR/run.log`` which did not exist, so the
    recall report silently reported ``card_reads=0``.  Look at explicit
    ``--transcript`` / ``--transcript-dir`` first, then the event-log
    directory (``run.log`` and sibling ``*.jsonl``).
    """
    paths: list[Path] = []
    for item in getattr(args, "transcript", None) or []:
        paths.append(Path(item))
    for directory in getattr(args, "transcript_dir", None) or []:
        base = Path(directory)
        if base.is_dir():
            # ~/.claude/projects is two levels deep (<project>/<session>.jsonl).
            paths.extend(sorted(base.glob("**/*.jsonl")))
    event_log = getattr(args, "event_log", None)
    if event_log:
        base = Path(event_log).parent
        for name in ("run.log", "transcript.jsonl", "session.jsonl"):
            candidate = base / name
            if candidate.is_file():
                paths.append(candidate)
        for candidate in sorted(base.glob("*.jsonl")):
            if candidate.name != Path(event_log).name:
                paths.append(candidate)
    seen: set[str] = set()
    unique: list[Path] = []
    for path in paths:
        key = str(path.resolve())
        if key in seen or not path.is_file():
            continue
        if since_ts is not None:
            try:
                # One hour of slack before the first query: the transcript
                # file's mtime is its last write, not its start.
                if path.stat().st_mtime < since_ts - 3600:
                    continue
            except OSError:
                continue
        seen.add(key)
        unique.append(path)
    return unique


def finalize(args: argparse.Namespace) -> int:
    """Close the record loop: transcript reads -> card_use events -> report.

    This is the automated form of the old manual sequence:
      knowledge_eval.py record-use ...   (once per card read)
      knowledge_eval.py record-outcome ...
      knowledge_eval.py report ...
    It is idempotent: a read that already has a card_use event at the same
    timestamp is not emitted twice.
    """
    events = load_events(args.event_log)
    existing: set[tuple[str, int]] = set()
    for event in events:
        if event.get("event") != "card_use":
            continue
        key = card_key(event.get("card"))
        if key:
            existing.add((key, int(float(event.get("ts") or 0))))

    emitted = 0
    event_ts = [
        float(event.get("ts"))
        for event in events
        if event.get("event") == "query" and event.get("ts") is not None
    ]
    since_ts = min(event_ts) if event_ts else None
    transcripts = _discover_transcripts(args, since_ts)
    for path in transcripts:
        for read in parse_transcript(path):
            dedup_key = (read["key"], int(read["ts"]))
            if dedup_key in existing:
                continue
            event = make_card_use_event(
                query_id=read.get("query_id"),
                card=read.get("path") or read["key"],
                action="read",
                reason=f"transcript:{path.name}",
                extra={
                    # Preserve the transcript timestamp so report() can
                    # de-duplicate the synthesized card_use against the
                    # transcript read instead of counting both.
                    "ts": read["ts"],
                    "session_id": args.session_id,
                    "round": args.round,
                    "variant": args.variant,
                    "agent_role": "transcript",
                },
            )
            append_event(args.event_log, event)
            existing.add(dedup_key)
            emitted += 1

    outcome_emitted = False
    if args.speedup is not None or args.precision_passed or args.accepted:
        event = make_outcome_event(
            session_id=args.session_id,
            round_value=args.round,
            variant=args.variant,
            precision_passed=args.precision_passed,
            speedup=args.speedup,
            baseline=args.baseline,
            device=args.device,
            accepted=args.accepted,
            strategy_ids=args.strategy_id or [],
        )
        append_event(args.event_log, event)
        outcome_emitted = True

    staged_failures: list[dict[str, Any]] = []
    if getattr(args, "stage_failures", False):
        if _stage_failures is None:
            print(
                "[WARN] knowledge_local.stage_failures unavailable; skip",
                file=sys.stderr,
            )
        elif not getattr(args, "evo_dir", None):
            print("[WARN] --stage-failures requires --evo-dir; skip", file=sys.stderr)
        else:
            project = args.project or _guess_project(args.event_log)
            staged_failures = _stage_failures(
                project,
                args.evo_dir,
                op=args.op or "",
                include_notes=not getattr(args, "no_notes", False),
            )

    # The report reads the same event log; pass the resolved transcript list
    # explicitly so it does not have to discover them twice.
    args.transcript = [str(path) for path in transcripts]
    args.transcript_dir = []
    print(
        json.dumps(
            {
                "event_log": str(args.event_log),
                "transcript_files": len(transcripts),
                "card_use_emitted": emitted,
                "outcome_emitted": outcome_emitted,
                "staged_failures": len(staged_failures),
            },
            ensure_ascii=False,
        )
    )
    return report(args)


def report(args: argparse.Namespace) -> int:
    events = load_events(args.event_log)
    queries = query_events(events)
    gold = [card_key(item) for item in (args.gold or "").split(",") if item.strip()]
    gold = [item for item in gold if item]
    query_gold: list[dict[str, Any]] = []
    gold_baseline_hits = 0
    gold_expanded_hits = 0
    for query in queries:
        baseline_ids = _result_ids(query, include_expanded=False)
        expanded_ids = _result_ids(query, include_expanded=True)
        baseline_hit = [item for item in gold if item in baseline_ids]
        expanded_hit = [item for item in gold if item in expanded_ids]
        gold_baseline_hits += len(baseline_hit)
        gold_expanded_hits += len(expanded_hit)
        if gold:
            query_gold.append(
                {
                    "query_id": query.get("query_id"),
                    "args": query.get("args"),
                    "baseline_hits": baseline_hit,
                    "expanded_hits": expanded_hit,
                }
            )
    query_ts = []
    for query in queries:
        if query.get("ts") is not None:
            query_ts.append(float(query.get("ts")))
    transcripts = _discover_transcripts(args, min(query_ts) if query_ts else None)
    reads: list[dict[str, Any]] = []
    for transcript in transcripts:
        reads.extend(parse_transcript(transcript))
    for event in events:
        if event.get("event") != "card_use":
            continue
        if event.get("action") not in ("read", "used"):
            continue
        reads.append(
            {
                "key": card_key(event.get("card")),
                "path": event.get("card"),
                "ts": float(event.get("ts") or time.time()),
                "query_id": event.get("query_id"),
                "tool": "record-use",
                "source": "card_use",
                "session_id": event.get("session_id"),
                "round": event.get("round"),
                "variant": event.get("variant"),
            }
        )
    reads = [read for read in reads if read.get("key")]
    # A read may arrive twice: once from the transcript and once as the
    # synthesized card_use event (finalize).  Keep one row per (card, second).
    deduped: dict[tuple[str, int], dict[str, Any]] = {}
    for read in reads:
        deduped.setdefault((read["key"], int(read["ts"])), read)
    reads = sorted(deduped.values(), key=lambda item: item["ts"])

    rows: list[dict[str, Any]] = []
    expanded_cache: dict[str, set[str] | None] = {}
    for read in reads:
        query = _match_query(read, queries, args.window_min * 60.0)
        if query is None:
            rows.append(
                {**read, "query_id": None, "baseline_hit": False, "expanded_hit": None}
            )
            continue
        baseline_ids = _result_ids(query, include_expanded=False)
        expanded_ids: set[str] | None = None
        if args.replay:
            qid = str(query.get("query_id"))
            if qid not in expanded_cache:
                expanded_cache[qid] = _replay(
                    query,
                    query_script=args.query_script,
                    limit=args.limit,
                )
            expanded_ids = expanded_cache[qid]
        rows.append(
            {
                **read,
                "query_id": query.get("query_id"),
                "query_args": query.get("args"),
                "baseline_count": query.get("baseline_count"),
                "expanded_count": query.get("expanded_count"),
                "baseline_hit": read["key"] in baseline_ids,
                "expanded_hit": (
                    read["key"] in expanded_ids if expanded_ids is not None else None
                ),
            }
        )

    matched = [row for row in rows if row.get("query_id")]
    baseline_hits = sum(1 for row in matched if row.get("baseline_hit"))
    expanded_evaluated = [row for row in matched if row.get("expanded_hit") is not None]
    expanded_hits = sum(1 for row in expanded_evaluated if row.get("expanded_hit"))
    summary = {
        "event_log": str(args.event_log),
        "queries": len(queries),
        "transcript_files": len(transcripts),
        "card_use_events": sum(
            1 for event in events if event.get("event") == "card_use"
        ),
        "retrieval": "NO-EVIDENCE" if not reads else "OK",
        "card_reads": len(rows),
        "matched_reads": len(matched),
        "baseline_hits": baseline_hits,
        "baseline_recall": round(baseline_hits / len(matched), 4) if matched else None,
        "expanded_hits": expanded_hits if expanded_evaluated else None,
        "expanded_recall": (
            round(expanded_hits / len(expanded_evaluated), 4)
            if expanded_evaluated
            else None
        ),
        "delta": (
            round((expanded_hits - baseline_hits) / len(matched), 4)
            if expanded_evaluated and matched
            else None
        ),
        "window_min": args.window_min,
        "limit": args.limit,
        "gold": gold,
        "gold_baseline_hits": gold_baseline_hits if gold else None,
        "gold_expanded_hits": gold_expanded_hits if gold else None,
        "gold_baseline_recall": (
            round(gold_baseline_hits / (len(gold) * len(queries)), 4)
            if gold and queries
            else None
        ),
        "gold_expanded_recall": (
            round(gold_expanded_hits / (len(gold) * len(queries)), 4)
            if gold and queries
            else None
        ),
        "gold_delta": (
            round(
                (gold_expanded_hits - gold_baseline_hits) / (len(gold) * len(queries)),
                4,
            )
            if gold and queries
            else None
        ),
        "query_gold": query_gold,
    }

    lines = ["# lingxi evo knowledge recall report", ""]
    for key, value in summary.items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    if matched:
        lines.append("| card | query_id | baseline_hit | expanded_hit | source |")
        lines.append("|---|---|---|---|---|")
        for row in matched:
            lines.append(
                f"| {row['key']} | {str(row.get('query_id'))[:12]} | "
                f"{row.get('baseline_hit')} | {row.get('expanded_hit')} | {row.get('source')} |"
            )
    output = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).write_text(output, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not args.out:
        print(output)
    return 0


def record_use(args: argparse.Namespace) -> int:
    event = make_card_use_event(
        query_id=args.query_id,
        card=args.card,
        action=args.action,
        reason=args.reason or "",
        strategy_id=args.strategy_id,
        extra={
            "session_id": args.session_id,
            "round": args.round,
            "variant": args.variant,
            "agent_role": args.agent_role,
        },
    )
    append_event(args.event_log, event)
    print(json.dumps({"event_id": event["event_id"], "event": "card_use"}))
    return 0


def record_outcome(args: argparse.Namespace) -> int:
    event = make_outcome_event(
        session_id=args.session_id,
        round_value=args.round,
        variant=args.variant,
        precision_passed=args.precision_passed,
        speedup=args.speedup,
        baseline=args.baseline,
        device=args.device,
        accepted=args.accepted,
        strategy_ids=args.strategy_id or [],
    )
    append_event(args.event_log, event)
    print(json.dumps({"event_id": event["event_id"], "event": "outcome"}))
    return 0


def _run_query_for_case(
    query_script: Path, query: str, sig: list[str] | None, limit: int
):
    command = [
        sys.executable,
        str(query_script),
        "--query",
        query,
        "--recall-expand",
        "--limit",
        str(limit),
        "--no-event-log",
    ]
    if sig:
        command.extend(["--sig", ",".join(sig)])
    try:
        completed = subprocess.run(
            command, check=False, text=True, capture_output=True, timeout=60
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError:
        return None


def suite(args: argparse.Namespace) -> int:
    """读取 gold 用例 YAML，逐算子跑 baseline / no-sig / sig 三档召回。"""
    if yaml is None:
        print("PyYAML is required for suite", file=sys.stderr)
        return 2
    data = yaml.safe_load(Path(args.cases).read_text(encoding="utf-8"))
    cases = data.get("cases") if isinstance(data, dict) else None
    if not isinstance(cases, list):
        print("cases file must contain a 'cases' list", file=sys.stderr)
        return 2

    rows = []
    total = base_hits = no_sig_hits = sig_hits = 0
    for case in cases:
        op = str(case.get("op") or "")
        query = str(case.get("query") or "")
        gold = [card_key(item) or str(item) for item in (case.get("gold") or [])]
        sig = [card_key(item) or str(item) for item in (case.get("sig") or gold)]
        no_sig = _run_query_for_case(args.query_script, query, None, args.limit)
        with_sig = _run_query_for_case(args.query_script, query, sig, args.limit)
        if no_sig is None or with_sig is None:
            rows.append((op, len(gold), [], [], [], "query failed"))
            total += len(gold)
            continue
        baseline_set = set(no_sig.get("baseline_ids") or [])
        expanded_set = set(no_sig.get("expanded_ids") or [])
        sig_set = set(with_sig.get("expanded_ids") or [])
        bh = [item for item in gold if item in baseline_set]
        nh = [item for item in gold if item in expanded_set]
        sh = [item for item in gold if item in sig_set]
        total += len(gold)
        base_hits += len(bh)
        no_sig_hits += len(nh)
        sig_hits += len(sh)
        rows.append((op, len(gold), bh, nh, sh, case.get("note", "")))

    summary = {
        "cases": str(args.cases),
        "total_gold": total,
        "baseline_hits": base_hits,
        "no_sig_hits": no_sig_hits,
        "sig_hits": sig_hits,
        "baseline_recall": round(base_hits / total, 4) if total else None,
        "no_sig_recall": round(no_sig_hits / total, 4) if total else None,
        "sig_recall": round(sig_hits / total, 4) if total else None,
    }
    lines = ["# lingxi knowledge recall suite", "", f"- cases: {args.cases}"]
    for key, value in summary.items():
        lines.append(f"- {key}: {value}")
    lines.extend(
        [
            "",
            "| operator | gold | baseline | no_sig | sig | note |",
            "|---|---|---|---|---|---|",
        ]
    )
    for op, n, bh, nh, sh, note in rows:
        lines.append(
            f"| {op} | {n} | {len(bh)}/{n} | {len(nh)}/{n} | {len(sh)}/{n} | {note} |"
        )
    output = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).write_text(output, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not args.out:
        print(output)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate lingxi knowledge recall/use")
    sub = parser.add_subparsers(dest="command", required=True)

    report_cmd = sub.add_parser("report")
    report_cmd.add_argument("--event-log", required=True)
    report_cmd.add_argument("--transcript", action="append", default=[])
    report_cmd.add_argument("--out")
    report_cmd.add_argument("--window-min", type=float, default=30.0)
    report_cmd.add_argument("--limit", type=int, default=20)
    report_cmd.add_argument("--replay", action="store_true")
    report_cmd.add_argument("--query-script", type=Path, default=QUERY_SCRIPT)
    report_cmd.add_argument(
        "--gold", default="", help="comma-separated card IDs, e.g. P5,P52,P54,P56"
    )
    report_cmd.set_defaults(func=report)

    use_cmd = sub.add_parser("record-use")
    use_cmd.add_argument("--event-log", required=True)
    use_cmd.add_argument("--query-id")
    use_cmd.add_argument("--card", required=True)
    use_cmd.add_argument(
        "--action", choices=["read", "used", "rejected"], required=True
    )
    use_cmd.add_argument("--reason")
    use_cmd.add_argument("--strategy-id")
    use_cmd.add_argument("--session-id")
    use_cmd.add_argument("--round")
    use_cmd.add_argument("--variant")
    use_cmd.add_argument("--agent-role")
    use_cmd.set_defaults(func=record_use)

    outcome_cmd = sub.add_parser("record-outcome")
    outcome_cmd.add_argument("--event-log", required=True)
    outcome_cmd.add_argument("--session-id")
    outcome_cmd.add_argument("--round")
    outcome_cmd.add_argument("--variant")
    outcome_cmd.add_argument("--speedup", type=float)
    outcome_cmd.add_argument("--baseline", type=float)
    outcome_cmd.add_argument("--device")
    outcome_cmd.add_argument("--precision-passed", action="store_true")
    outcome_cmd.add_argument("--accepted", action="store_true")
    outcome_cmd.add_argument("--strategy-id", action="append", default=[])
    outcome_cmd.set_defaults(func=record_outcome)

    finalize_cmd = sub.add_parser(
        "finalize",
        help="parse transcripts -> emit card_use/outcome events -> write recall report",
    )
    finalize_cmd.add_argument("--event-log", required=True)
    finalize_cmd.add_argument("--transcript", action="append", default=[])
    finalize_cmd.add_argument("--transcript-dir", action="append", default=[])
    finalize_cmd.add_argument("--out")
    finalize_cmd.add_argument("--window-min", type=float, default=30.0)
    finalize_cmd.add_argument("--limit", type=int, default=20)
    finalize_cmd.add_argument("--replay", action="store_true")
    finalize_cmd.add_argument("--query-script", type=Path, default=QUERY_SCRIPT)
    finalize_cmd.add_argument("--gold", default="", help="comma-separated card IDs")
    finalize_cmd.add_argument("--session-id")
    finalize_cmd.add_argument("--round")
    finalize_cmd.add_argument("--variant")
    finalize_cmd.add_argument("--speedup", type=float)
    finalize_cmd.add_argument("--baseline", type=float)
    finalize_cmd.add_argument("--device")
    finalize_cmd.add_argument("--precision-passed", action="store_true")
    finalize_cmd.add_argument("--accepted", action="store_true")
    finalize_cmd.add_argument("--strategy-id", action="append", default=[])
    finalize_cmd.add_argument(
        "--stage-failures",
        action="store_true",
        help="把 EVO_DIR 的失败结果/实现说明沉淀到 .cannbot/knowledge-local/staging",
    )
    finalize_cmd.add_argument("--evo-dir")
    finalize_cmd.add_argument("--project")
    finalize_cmd.add_argument("--op", default="")
    finalize_cmd.add_argument("--no-notes", action="store_true")
    finalize_cmd.set_defaults(func=finalize)

    suite_cmd = sub.add_parser("suite")
    suite_cmd.add_argument("--cases", required=True)
    suite_cmd.add_argument("--out")
    suite_cmd.add_argument("--limit", type=int, default=20)
    suite_cmd.add_argument("--query-script", type=Path, default=QUERY_SCRIPT)
    suite_cmd.set_defaults(func=suite)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
