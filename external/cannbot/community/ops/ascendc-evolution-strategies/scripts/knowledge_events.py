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
"""knowledge_events.py — lingxi evo 知识检索/使用/结果事件日志。

只读工具链的旁路：设置 ``CANNBOT_KNOWLEDGE_EVENT_LOG`` 后，查询脚本会把
query 事件追加到该 JSONL；不设置时完全无副作用。

环境变量：
  CANNBOT_KNOWLEDGE_EVENT_LOG  事件日志路径
  CANNBOT_SESSION_ID           进化会话 ID
  CANNBOT_EVO_ROUND            当前轮次
  CANNBOT_EVO_VARIANT          当前变体（如 parallel_0）
  CANNBOT_AGENT_ROLE           lingxi-evo / lingxi-partial / ...
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any


ENV_LOG = "CANNBOT_KNOWLEDGE_EVENT_LOG"
ENV_SESSION = "CANNBOT_SESSION_ID"
ENV_ROUND = "CANNBOT_EVO_ROUND"
ENV_VARIANT = "CANNBOT_EVO_VARIANT"
ENV_ROLE = "CANNBOT_AGENT_ROLE"


def event_log_path(explicit: str | None = None) -> str | None:
    """显式路径 > 环境变量；空串视为关闭。"""
    if explicit is not None:
        return explicit or None
    value = os.environ.get(ENV_LOG, "")
    return value or None


def context() -> dict[str, Any]:
    return {
        "session_id": os.environ.get(ENV_SESSION) or None,
        "round": os.environ.get(ENV_ROUND) or None,
        "variant": os.environ.get(ENV_VARIANT) or None,
        "agent_role": os.environ.get(ENV_ROLE) or None,
    }


def _sha256(path: str | None) -> str | None:
    if not path:
        return None
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def make_query_event(
    *,
    tool: str,
    args: list[str],
    results: list[dict[str, Any]],
    index_path: str | None = None,
    filters: dict[str, Any] | None = None,
    baseline_count: int | None = None,
    expanded_count: int | None = None,
    latency_ms: float | None = None,
    query_id: str | None = None,
    baseline_ids: list[str] | None = None,
    expanded_ids: list[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    qid = query_id or uuid.uuid4().hex
    event: dict[str, Any] = {
        "event": "query",
        "schema_version": "lingxi-knowledge-event.v1",
        "query_id": qid,
        "ts": time.time(),
        "tool": tool,
        "args": list(args),
        "filters": filters or {},
        "results": results,
        "count": len(results),
        "baseline_count": baseline_count,
        "expanded_count": expanded_count,
        "baseline_ids": baseline_ids or [],
        "expanded_ids": expanded_ids or [],
        "latency_ms": round(latency_ms, 3) if latency_ms is not None else None,
        "index_path": index_path,
        "index_sha256": _sha256(index_path),
    }
    event.update({k: v for k, v in context().items() if v is not None})
    if extra:
        event.update(extra)
    return event


def make_card_use_event(
    *,
    query_id: str | None,
    card: str,
    action: str,
    reason: str = "",
    strategy_id: str | None = None,
    card_sha256: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "event": "card_use",
        "schema_version": "lingxi-knowledge-event.v1",
        "query_id": query_id,
        "card": card,
        "card_sha256": card_sha256,
        "action": action,
        "reason": reason,
        "strategy_id": strategy_id,
        "ts": time.time(),
    }
    event.update({k: v for k, v in context().items() if v is not None})
    if extra:
        event.update(extra)
    return event


def make_outcome_event(
    *,
    session_id: str | None = None,
    round_value: str | None = None,
    variant: str | None = None,
    precision_passed: bool | None = None,
    speedup: float | None = None,
    baseline: float | None = None,
    device: str | None = None,
    accepted: bool | None = None,
    strategy_ids: list[str] | None = None,
    cost: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "event": "outcome",
        "schema_version": "lingxi-knowledge-event.v1",
        "session_id": session_id or os.environ.get(ENV_SESSION) or None,
        "round": round_value or os.environ.get(ENV_ROUND) or None,
        "variant": variant or os.environ.get(ENV_VARIANT) or None,
        "precision_passed": precision_passed,
        "speedup": speedup,
        "baseline": baseline,
        "device": device,
        "accepted": accepted,
        "strategy_ids": strategy_ids or [],
        "cost": cost or {},
        "ts": time.time(),
    }
    event.update(
        {k: v for k, v in context().items() if v is not None and k not in event}
    )
    if extra:
        event.update(extra)
    return event


def append_event(path: str | None, event: dict[str, Any]) -> str | None:
    """追加一行 JSON；返回 event_id/query_id，未启用时返回 None。"""
    if not path:
        return None
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    event.setdefault("event_id", uuid.uuid4().hex)
    event.setdefault("ts", time.time())
    line = json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n"
    with open(path_obj, "a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())
    return event.get("query_id") or event.get("event_id")


def load_events(path: str | Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    path_obj = Path(path)
    if not path_obj.exists():
        return events
    with open(path_obj, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                events.append(value)
    return events
