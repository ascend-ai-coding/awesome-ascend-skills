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
"""ascendc-evolution-knowledge（query CLI）— 轻量结构化 OKF 查询。

只读操作。从兄弟 skill ascendc-evolution-strategies 的 references/INDEX.json 中读取 OKF 卡片元数据，
按 kind / op_family / bottleneck / phenomenon / tags / keyword 过滤，输出 JSON。

可选能力：
- ``--recall-expand``：在精确过滤之外，对 INDEX.json 全部卡片做字段加权的词法打分，
  取 top-k 与精确结果并集（用于观察召回提升；默认关闭，不改变原有行为）。
- ``CANNBOT_KNOWLEDGE_EVENT_LOG``：设置后追加 query 事件（JSONL），供 knowledge_eval.py
  做真实任务的召回/使用归因；不设置时无副作用。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

# 脚本在 <skills根>/ascendc-evolution-knowledge/scripts/ → 上两级到 skills 根
# （仓内 community/ops 或安装后 .claude/skills，两种布局下兄弟 skill 均并列）
SKILLS_ROOT = Path(__file__).resolve().parent.parent.parent
INDEX_PATH = SKILLS_ROOT / "ascendc-evolution-strategies" / "references" / "INDEX.json"
STRATEGIES_SCRIPTS = SKILLS_ROOT / "ascendc-evolution-strategies" / "scripts"
if str(STRATEGIES_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STRATEGIES_SCRIPTS))

try:  # 旁路依赖：缺失时查询仍可用，只是不记事件
    from knowledge_events import append_event, event_log_path, make_query_event
except Exception:  # pragma: no cover - 安装布局异常时的降级

    def event_log_path(explicit: str | None = None) -> str | None:
        if explicit is not None:
            return explicit or None
        return os.environ.get("CANNBOT_KNOWLEDGE_EVENT_LOG") or None

    def append_event(path: str | None, event: dict[str, Any]) -> str | None:
        return None

    def make_query_event(**kwargs: Any) -> dict[str, Any]:
        return kwargs


TOKEN_RE = re.compile(r"[a-zA-Z0-9_+./:-]+|[一-鿿]{2,}")
# 领域同义词 -> INDEX.json 的 bottleneck 标签。用于 --recall-expand 把
# "launch overhead / im2col / double buffer" 等工程词映射到卡片的 triggers。
SYNONYMS = {
    "launch": ["scalar_loading", "mte3_stall"],
    "overhead": ["scalar_loading"],
    "host": ["scalar_loading"],
    "host-side": ["scalar_loading"],
    "serialization": ["no_overlap"],
    "sequential": ["no_overlap"],
    "small case": ["scalar_loading"],
    "small shape": ["scalar_loading"],
    "tiny": ["scalar_loading"],
    "merge": ["mte3_stall"],
    "dma": ["mte2_stall"],
    "prefetch": ["mte2_stall"],
    "copy": ["mte2_stall", "mte3_stall"],
    "im2col": ["mte2_stall", "mte3_stall"],
    "double buffer": ["mte2_stall", "no_overlap"],
    "ring": ["no_overlap"],
    "prelaunch": ["no_overlap"],
    "flag": ["no_overlap"],
    "sync": ["no_overlap"],
    "pipeline": ["no_overlap"],
    "tiling": ["tiling_imbalance"],
    "block_m": ["tiling_imbalance"],
    "cores": ["parallelism_underutil"],
    "core split": ["parallelism_underutil"],
    "cast": ["scalar_compute"],
    "softmax": ["scalar_compute"],
    "reduce": ["scalar_compute"],
    "scalar": ["scalar_loading", "scalar_compute"],
    "l2": ["l2_cache_thrash"],
    "cache": ["l2_cache_thrash"],
    "compute": ["compute_bound"],
    "gemm": ["compute_bound"],
}
FIELD_WEIGHTS = {
    "id": 3.0,
    "title": 3.0,
    "description": 2.0,
    "tags": 2.0,
    "aliases": 2.0,
    "op_families": 2.0,
    "bottlenecks": 2.0,
    "phenomenon": 2.0,
    "doc_path": 1.0,
    "severity": 1.0,
    "platforms": 1.0,
    "context": 1.0,
}

# INDEX.json mixes three lifecycle vocabularies: OKF cards use
# stable/draft/deprecated, discovered cards use active/stub, and older P/D/A/R
# cards omit the field entirely.  Query callers speak active|draft|stub|deprecated.
_STATUS_ALIASES = {
    "stable": "active",
    "verified": "active",
    "active": "active",
    "draft": "draft",
    "stub": "stub",
    "deprecated": "deprecated",
}


def _norm_status(value: Any, default: str = "active") -> str:
    text = str(value or "").strip().lower()
    return _STATUS_ALIASES.get(text, text or default)


def _card_kind(card: dict) -> str:
    """Return the effective kind, backfilling legacy entries.

    P/D/A/R cards in INDEX.json historically carried no ``kind``; they are
    proven solutions.  Playbooks are tagged by ``_all_cards``.  Treating the
    missing value as ``card`` would make ``--kind proven_solution`` and
    ``--status active`` silently drop every strategy card.
    """
    kind = card.get("kind")
    if kind:
        return str(kind)
    doc_path = str(card.get("doc_path") or "")
    if "/playbooks/" in doc_path or "/runbooks/performance/" in doc_path:
        return "playbook"
    if "/preconditions/" in doc_path:
        return "precondition"
    if "/discovered/" in doc_path or "/failure_patterns/" in doc_path:
        return "card"
    return "proven_solution"


def _card_status(card: dict) -> str:
    return _norm_status(card.get("status"), "active")


def _load_index() -> dict:
    with open(INDEX_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _fields(card: dict) -> dict[str, Any]:
    triggers = card.get("triggers") or {}
    return {
        "id": card.get("id") or "",
        "title": card.get("title") or "",
        "description": card.get("description") or "",
        "tags": card.get("tags") or [],
        "op_families": card.get("op_families") or [],
        "bottlenecks": card.get("bottlenecks")
        or triggers.get("bottleneck_labels")
        or [],
        "phenomenon": card.get("phenomenon") or "",
        "doc_path": card.get("doc_path") or card.get("path") or "",
        "severity": card.get("severity") or "",
        "platforms": card.get("platforms") or [],
        "aliases": card.get("aliases") or [],
        "has_playbook": bool(card.get("has_playbook")),
        "playbook_path": card.get("playbook_path") or "",
        "context": card.get("context") or "",
    }


def _matches(
    card: dict,
    kind: str | None,
    op_family: str | None,
    bottleneck: str | None,
    phenomenon: str | None,
    failed_combination: list[str] | None,
    status: str | None,
    keyword: str | None,
    platform: str | None = None,
) -> bool:
    fields = _fields(card)
    if kind and _card_kind(card) != kind:
        return False
    if status and status != "all" and _card_status(card) != _norm_status(status):
        return False
    if op_family and op_family not in (fields["op_families"] or []):
        return False
    if bottleneck and bottleneck not in (fields["bottlenecks"] or []):
        return False
    if phenomenon and fields["phenomenon"] != phenomenon:
        return False
    if platform and platform not in (fields["platforms"] or []):
        return False
    if failed_combination:
        fc = card.get("failed_combination") or []
        if not set(failed_combination).issubset(set(fc)):
            return False
    if keyword:
        hay = " ".join(
            str(value)
            for key in (
                "id",
                "title",
                "description",
                "doc_path",
                "tags",
                "aliases",
                "platforms",
            )
            for value in (
                fields[key] if isinstance(fields[key], (list, tuple)) else [fields[key]]
            )
        ).lower()
        if keyword.lower() not in hay:
            return False
    return True


def _sufficiency(results: list[dict]) -> bool:
    active = [r for r in results if _norm_status(r.get("status")) == "active"]
    verified = [r for r in active if r.get("confidence") == "cross_op_verified"]
    single = [r for r in active if r.get("confidence") == "single_op"]
    # A proven solution / playbook with a playbook body is actionable even
    # when it has no confidence field (the legacy P/D/A/R cards never did).
    actionable = [r for r in active if r.get("kind") in ("proven_solution", "playbook")]
    return bool(verified) or len(single) >= 2 or bool(actionable)


def _tokens(text: str) -> list[str]:
    text = str(text).lower()
    out: list[str] = []
    for match in TOKEN_RE.finditer(text):
        token = match.group(0)
        if re.fullmatch(r"[一-鿿]{2,}", token):
            out.append(token)
            out.extend(a + b for a, b in zip(token, token[1:]))
        else:
            out.append(token)
    return [item for item in out if item]


def _field_text(fields: dict[str, Any], key: str) -> str:
    value = fields.get(key) or ""
    if isinstance(value, (list, tuple)):
        return " ".join(str(item) for item in value)
    return str(value)


def _all_cards(index: dict) -> list[dict]:
    """Return every retrievable entry, including playbooks.

    Playbooks are the actionable Step-by-step body behind a P/D/A/R card and
    were previously invisible to ``--recall-expand`` because only
    cards/discovered/failure_patterns were merged here.  Keep the entry shape
    uniform (kind/status) for scoring and filtering.
    """
    cards: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for bucket in (
        "cards",
        "discovered",
        "failure_patterns",
        "playbooks",
        "preconditions",
    ):
        for raw in index.get(bucket) or []:
            if not isinstance(raw, dict):
                continue
            card = dict(raw)
            if bucket == "playbooks":
                card.setdefault("kind", "playbook")
            if bucket == "preconditions":
                card.setdefault("kind", "precondition")
            card["kind"] = _card_kind(card)
            card["status"] = _card_status(card)
            key = (str(card.get("id") or ""), str(card.get("kind") or "card"))
            if key in seen:
                continue
            seen.add(key)
            cards.append(card)
    return cards


def _build_scorer(
    cards: list[dict],
) -> tuple[dict[str, float], list[tuple[dict, dict[str, set[str]]]]]:
    docs: list[tuple[dict, dict[str, set[str]]]] = []
    df: Counter[str] = Counter()
    for card in cards:
        fields = _fields(card)
        token_fields = {}
        for key in FIELD_WEIGHTS:
            token_fields[key] = set(_tokens(_field_text(fields, key)))
        docs.append((card, token_fields))
        for values in token_fields.values():
            df.update(values)
    total = max(1, len(docs))
    idf = {
        term: math.log(1.0 + (total - count + 0.5) / (count + 0.5))
        for term, count in df.items()
    }
    return idf, docs


def _score(
    query_tokens: set[str], token_fields: dict[str, set[str]], idf: dict[str, float]
) -> float:
    score = 0.0
    for token in query_tokens:
        weight = idf.get(token)
        if weight is None:
            continue
        for field, values in token_fields.items():
            if token in values:
                score += weight * FIELD_WEIGHTS.get(field, 1.0)
    return score


def _result_view(
    card: dict, *, source: str, score: float | None = None
) -> dict[str, Any]:
    fields = _fields(card)
    result = {
        "id": fields["id"],
        "title": fields["title"],
        "description": fields["description"],
        "path": fields["doc_path"],
        "doc_repo": card.get("doc_repo"),
        "kind": _card_kind(card),
        "confidence": card.get("confidence"),
        "status": _card_status(card),
        "op_families": fields["op_families"],
        "bottlenecks": fields["bottlenecks"],
        "phenomenon": fields["phenomenon"],
        "severity": fields["severity"],
        "platforms": fields["platforms"],
        "aliases": fields["aliases"],
        "has_playbook": fields["has_playbook"],
        "playbook_path": fields["playbook_path"],
        "failed_combination": card.get("failed_combination", []),
        "tags": fields["tags"],
        "source": source,
    }
    if score is not None:
        result["score"] = round(score, 3)
    return result


def _expand_synonyms(text: str) -> str:
    lower = text.lower()
    extra: list[str] = []
    for phrase, labels in SYNONYMS.items():
        if phrase in lower:
            extra.extend(labels)
    if extra:
        text = text + " " + " ".join(dict.fromkeys(extra))
    return text


def _load_bottleneck_map() -> dict[str, dict[str, list[str]]]:
    """解析 strategy-index.md 的 Bottleneck-Driven 表：label -> primary/secondary/anti。"""
    path = (
        SKILLS_ROOT
        / "ascendc-evolution-strategies"
        / "references"
        / "strategy-index.md"
    )
    result: dict[str, dict[str, list[str]]] = {}
    if not path.is_file():
        return result
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        match = re.match(
            r"^\|\s*([a-z][a-z0-9_]+)\s*\|\s*([^|]*)\|\s*([^|]*)\|\s*([^|]*)\|",
            line,
        )
        if not match:
            continue
        label = match.group(1)
        if label in ("bottleneck_type",):
            continue
        result[label] = {
            "primary": re.findall(r"\b[PDAXR]\d{1,3}\b", match.group(2)),
            "secondary": re.findall(r"\b[PDAXR]\d{1,3}\b", match.group(3)),
            "anti": re.findall(r"\b[PDAXR]\d{1,3}\b", match.group(4)),
        }
    return result


def _query_labels(text: str) -> list[str]:
    lower = text.lower()
    labels: set[str] = set()
    bmap = _load_bottleneck_map()
    for label in bmap:
        if label in lower:
            labels.add(label)
    for phrase, mapped in SYNONYMS.items():
        if phrase in lower:
            labels.update(mapped)
    return sorted(labels for labels in labels if labels in bmap)


def _query_text(args: argparse.Namespace) -> str:
    sig = " ".join(item.strip() for item in (args.sig or "").split(",") if item.strip())
    if args.query:
        return _expand_synonyms((args.query + " " + sig).strip())
    parts = [
        args.keyword,
        args.op_family,
        args.bottleneck,
        args.phenomenon,
        args.platform,
        args.failed_combination,
        args.kind,
    ]
    return " ".join(str(part) for part in parts if part)


def main() -> int:
    parser = argparse.ArgumentParser(description="Query ops-perf-evolution OKF KB")
    parser.add_argument(
        "--kind",
        choices=[
            "discovered_strategy",
            "proven_solution",
            "failure_pattern",
            "playbook",
            "precondition",
        ],
    )
    parser.add_argument("--op-family")
    parser.add_argument("--bottleneck")
    parser.add_argument("--phenomenon")
    parser.add_argument(
        "--platform",
        help="platform filter, e.g. a2 / a3 (matches the card frontmatter platforms)",
    )
    parser.add_argument("--failed-combination", help="comma-separated strategy IDs")
    parser.add_argument(
        "--status", default="all", help="active|draft|stub|deprecated|all"
    )
    parser.add_argument("--keyword")
    parser.add_argument("--query", help="free-text query used by --recall-expand")
    parser.add_argument(
        "--sig",
        default="",
        help="comma-separated strategy IDs from the task signature, e.g. P54,P56,P5,P52",
    )
    parser.add_argument(
        "--recall-expand",
        action="store_true",
        help="union exact matches with field-weighted lexical top-k over the whole index",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="max expanded results (only used by --recall-expand)",
    )
    parser.add_argument("--index-path", type=Path, default=INDEX_PATH)
    parser.add_argument("--event-log", default=None, help="JSONL query event log")
    parser.add_argument("--no-event-log", action="store_true")
    args = parser.parse_args()

    started = time.perf_counter()
    sig_source = args.sig or os.environ.get("CANNBOT_STRATEGY_SIG", "")
    sig_ids = [item.strip() for item in sig_source.split(",") if item.strip()]
    index = json.loads(args.index_path.read_text(encoding="utf-8"))
    all_cards = _all_cards(index)
    kinds = {
        "discovered_strategy",
        "proven_solution",
        "failure_pattern",
        "playbook",
        "precondition",
    }
    okf_cards = [c for c in all_cards if c.get("kind") in kinds]

    fc = (
        [s.strip() for s in args.failed_combination.split(",") if s.strip()]
        if args.failed_combination
        else None
    )

    exact = [
        _result_view(card, source="exact")
        for card in okf_cards
        if _matches(
            card,
            args.kind,
            args.op_family,
            args.bottleneck,
            args.phenomenon,
            fc,
            args.status,
            args.keyword,
            args.platform,
        )
    ]
    query_text = _query_text(args)
    baseline_ids = [str(item.get("id") or "") for item in exact]
    expanded_ids: list[str] = []
    # These four are also echoed in the non-expand path below.  Initialise
    # them unconditionally: a plain `--status active` / `--kind ...` query used
    # to crash with UnboundLocalError before reaching `out`.
    labels: list[str] = []
    primary: set[str] = set()
    secondary: set[str] = set()
    anti: set[str] = set()
    if (args.recall_expand or sig_ids) and query_text.strip():
        query_tokens = set(_tokens(query_text))
        idf, docs = _build_scorer(all_cards)
        labels = _query_labels(query_text)
        bmap = _load_bottleneck_map()
        primary = set()
        secondary = set()
        anti = set()
        for label in labels:
            row = bmap.get(label) or {}
            primary.update(row.get("primary") or [])
            secondary.update(row.get("secondary") or [])
            anti.update(row.get("anti") or [])
        label_set = set(labels)
        for card, _token_fields in docs:
            card_labels = set(_field_text(_fields(card), "bottlenecks").split())
            if label_set & card_labels:
                secondary.add(str(card.get("id") or ""))
        primary -= anti
        secondary -= anti
        secondary -= primary
        boost = {sid: 30.0 for sid in primary}
        boost.update({sid: 15.0 for sid in secondary})
        score_by_id: dict[tuple[str, str], float] = {}
        # Preconditions are applicability checks, not the optimization body.
        # Keep them retrievable (especially with --kind precondition) without
        # letting 180 checks crowd playbooks/cards out of the top-k.
        kind_bonus = {
            "playbook": 1.0,
            "proven_solution": 0.5,
            "precondition": -4.0,
        }
        scored = []
        for card, token_fields in docs:
            text_score = _score(query_tokens, token_fields, idf)
            sid = str(card.get("id") or "")
            card_kind = _card_kind(card)
            if text_score > 0:
                score_by_id[(sid, card_kind)] = text_score
            score = text_score + boost.get(sid, 0.0) + kind_bonus.get(card_kind, 0.0)
            if score > 0:
                scored.append((score, card))
        limit = max(0, args.limit)
        baseline_top = sorted(
            exact,
            key=lambda item: (
                -score_by_id.get(
                    (str(item.get("id") or ""), str(item.get("kind") or "")), 0.0
                ),
                str(item.get("id") or ""),
            ),
        )[:limit]
        scored.sort(
            key=lambda item: (
                -item[0],
                str(item[1].get("id") or ""),
                _card_kind(item[1]),
            )
        )
        expanded_top = scored[:limit]
        # Same strategy ID may exist as card + playbook + precondition.  For a
        # signature force-include prefer the most actionable representation.
        kind_rank = {
            "playbook": 0,
            "proven_solution": 1,
            "precondition": 2,
            "discovered_strategy": 3,
            "failure_pattern": 4,
            "card": 5,
        }
        card_by_id: dict[str, dict] = {}
        for card in all_cards:
            sid = str(card.get("id") or "")
            old = card_by_id.get(sid)
            if old is None or kind_rank.get(_card_kind(card), 9) < kind_rank.get(
                _card_kind(old), 9
            ):
                card_by_id[sid] = card
        forced_cards = []
        for sid in sig_ids:
            card = card_by_id.get(sid)
            if card is not None:
                forced_cards.append((1.0e9, card))
        baseline_ids = [str(item.get("id") or "") for item in baseline_top]
        forced_ids = [str(card.get("id") or "") for _, card in forced_cards]
        expanded_ids = forced_ids + [
            str(card.get("id") or "")
            for _, card in expanded_top
            if str(card.get("id") or "") not in set(forced_ids)
        ]
        merged: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
        for score, card in forced_cards:
            key = (str(card.get("id") or ""), _card_kind(card))
            merged[key] = (score, _result_view(card, source="expanded", score=score))
        for item in baseline_top:
            key = (str(item.get("id") or ""), str(item.get("kind") or ""))
            merged[key] = (score_by_id.get(key, 0.0), item)
        for score, card in expanded_top:
            key = (str(card.get("id") or ""), _card_kind(card))
            if key not in merged:
                merged[key] = (
                    score,
                    _result_view(card, source="expanded", score=score),
                )
        ordered = sorted(
            merged.values(), key=lambda pair: (-pair[0], str(pair[1].get("id") or ""))
        )
        baseline_set = set(baseline_ids)
        results = []
        for _, item in ordered[: limit + len(forced_cards)]:
            view = dict(item)
            view["source"] = (
                "exact" if str(view.get("id")) in baseline_set else "expanded"
            )
            results.append(view)
    else:
        results = exact
    out = {
        "query": {
            "kind": args.kind,
            "op_family": args.op_family,
            "bottleneck": args.bottleneck,
            "phenomenon": args.phenomenon,
            "platform": args.platform,
            "failed_combination": fc,
            "status": args.status,
            "keyword": args.keyword,
            "query_text": query_text or None,
            "recall_expand": bool(args.recall_expand or sig_ids),
            "sig": sig_ids,
            "bottleneck_labels": labels,
            "seed_ids": sorted(primary | secondary),
        },
        "results": results,
        "baseline_count": len(exact),
        "expanded_count": len(expanded_ids),
        "baseline_ids": baseline_ids,
        "expanded_ids": expanded_ids,
        "sufficiency": _sufficiency(exact),
    }

    log_path = None if args.no_event_log else event_log_path(args.event_log)
    if log_path:
        query_id = uuid.uuid4().hex
        out["query_id"] = query_id
        event = make_query_event(
            tool="ascendc-evolution-knowledge.query",
            args=sys.argv[1:],
            results=[
                {
                    "id": item.get("id"),
                    "doc_path": item.get("path"),
                    "doc_repo": item.get("doc_repo"),
                    "kind": item.get("kind"),
                    "status": item.get("status"),
                    "confidence": item.get("confidence"),
                    "source": item.get("source"),
                }
                for item in results
            ],
            index_path=str(args.index_path),
            filters={
                "kind": args.kind,
                "op_family": args.op_family,
                "bottleneck": args.bottleneck,
                "phenomenon": args.phenomenon,
                "platform": args.platform,
                "status": args.status,
                "keyword": args.keyword,
                "query_text": query_text or None,
                "recall_expand": bool(args.recall_expand or sig_ids),
                "sig": sig_ids,
                "bottleneck_labels": labels,
                "seed_ids": sorted(primary | secondary),
            },
            baseline_count=len(exact),
            expanded_count=len(expanded_ids),
            baseline_ids=baseline_ids,
            expanded_ids=expanded_ids,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            query_id=query_id,
        )
        try:
            append_event(log_path, event)
        except OSError:
            pass

    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
