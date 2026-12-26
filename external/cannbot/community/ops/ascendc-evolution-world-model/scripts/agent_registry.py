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
"""agent_registry.py — Subagent 句柄注册表（主 agent spawn 的 worker/reviewer 身份落盘）。

背景（六 bug 之 #5/#6）：主 agent spawn 的 worker（lingxi-partial / ops-partial）
与 reviewer（evo-reviewer）都是匿名后台 agent（S5 纪律，不传 name），
task_id/agentId 只活在主 agent 的上下文里。主 agent 崩溃后：
  - 主 agent 无从知道哪些 worker/reviewer 还活着 → 无法 TaskStop，孤儿从崩溃时刻活到现在；
  - 重试只释放评估锁，agent 本身继续跑 → 新旧两批 agent
    并发编辑同一 parallel_p 目录（同目录双写红线）。

本文件把 spawn 句柄变成磁盘真相：

  $EVO_DIR/round_{r}/agent_registry.json
  {
    "parallel_0": {
      "worker": {
        "agent_id": "<Agent 工具返回的 task_id>",
        "spawned_at": "2026-09-24T10:00:00+0800",
        "terminal": null,          # null=未终态（可能存活）；stop_agent 时改写
        "stopped_at": null,
        "exit_status": null        # SubagentStop hook 写 exit marker 时同步填充
      },
      "reviewer": { ... }          # 与 worker 交替登记；同槽位同一时刻只允许一个活句柄
    }, ...
  }

旧格式（槽位直接是句柄 dict）在读取时自动规范化为 `{"worker": <旧条目>}`。

写入方（三处，全部落盘后即刻生效，崩溃不丢句柄）：
  1. 主 agent：spawn 成功 → register --role worker|reviewer（terminal=null）
  2. 主 agent / evo 重入：TaskStop 或 TaskOutput 收集完成 → mark-terminal
  3. SubagentStop hook（loop-subagent-stop.sh）：agent 自然停止 → 同一代码路径
     调用 mark-terminal-by-dir --role ...

消费方（重入协议，lingxi-evo.md / ops-evo.md「重入」节）：读 check-orphans，
对 terminal=null 的条目逐个 TaskStop，再释放租约，再重入 4.3。
R18（loop-stop.sh）在 Stop 时对 terminal=null 且磁盘无完成证据的条目拦截。

CLI 子命令：
  register          --evo-dir <dir> --round <int> --parallel-idx <int>
                    --agent-id <id> [--role worker|reviewer]
                    记录 spawn 句柄（同槽位任一 role 仍存活则 exit 3 拒绝：
                    同目录双写红线）。
  mark-terminal     --evo-dir <dir> --round <int> --parallel-idx <int>
                    [--role worker|reviewer] [--exit-status <...>]
  mark-terminal-by-dir --parallel-dir <path> [--role ...] [--exit-status <...>]
  list              --evo-dir <dir> [--round <int>] [--format json|lines]
  check-orphans     --evo-dir <dir> [--round <int>]

所有写操作原子（tmp + os.replace，与 state_ops._write_state 同法）。
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Any

LOGGER = logging.getLogger(__name__)

# 数据输出专用 logger：CLI 结果（JSON）走 stdout（agent 调用协议通道）。
DATA_LOGGER = logging.getLogger(f"{__name__}.data")
_DATA_HANDLER = logging.StreamHandler(sys.stdout)
_DATA_HANDLER.setFormatter(logging.Formatter("%(message)s"))
DATA_LOGGER.addHandler(_DATA_HANDLER)
DATA_LOGGER.propagate = False
DATA_LOGGER.setLevel(logging.INFO)

REGISTRY_FILENAME = "agent_registry.json"
VALID_EXIT_STATUS = ("completed", "timeout", "error", "killed")
VALID_ROLES = ("worker", "reviewer")


class RegistryError(Exception):
    """agent_registry 的致命错误，由 main 统一转换为进程退出码。"""

    def __init__(self, msg: str, code: int = 1):
        super().__init__(msg)
        self.code = code


def _abort(msg: str, code: int = 1) -> None:
    raise RegistryError(msg, code)


def _now_iso() -> str:
    from datetime import datetime, timezone, timedelta

    tz = timezone(timedelta(hours=8))
    return datetime.now(tz).strftime("%Y-%m-%dT%H:%M:%S%z")


def _registry_path(evo_dir: str, round_num: int) -> str:
    return os.path.join(evo_dir, f"round_{round_num}", REGISTRY_FILENAME)


def _normalize_registry(registry: dict) -> dict:
    """旧格式（槽位直接是句柄 dict）→ {"worker": <旧条目>}；新格式原样返回。"""
    for key, entry in list(registry.items()):
        if not isinstance(entry, dict):
            continue
        if "agent_id" in entry and not any(r in entry for r in VALID_ROLES):
            registry[key] = {"worker": entry}
    return registry


def _read_registry(evo_dir: str, round_num: int) -> dict:
    """读注册表；不存在返回空 dict（spawn 前的合法状态）。"""
    path = _registry_path(evo_dir, round_num)
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return _normalize_registry(data) if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        # 损坏的注册表按空处理：宁可丢失句柄（降级为旧行为），不让 hook/主流程
        # 因注册表损坏而卡死。R18 对 terminal 判定用磁盘证据兜底。
        LOGGER.warning(
            "agent_registry: corrupt registry at %s; treating as empty", path
        )
        return {}


def _write_registry(evo_dir: str, round_num: int, registry: dict) -> None:
    """原子写（tmp + os.replace，与 state_ops._write_state 同法）。"""
    path = _registry_path(evo_dir, round_num)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(registry, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _slot_key(parallel_idx: int) -> str:
    return f"parallel_{parallel_idx}"


def _validate_dir(evo_dir: str) -> None:
    if not os.path.isdir(evo_dir):
        _abort(f"evo-dir does not exist or is not a directory: {evo_dir}")


def _validate_exit_status(exit_status: str | None) -> None:
    if exit_status is not None and exit_status not in VALID_EXIT_STATUS:
        _abort(f"exit-status must be one of {VALID_EXIT_STATUS}, got: {exit_status}")


# ---------------------------------------------------------------------------
# CLI commands
# ---------------------------------------------------------------------------


def cmd_register(args: argparse.Namespace) -> None:
    """spawn 句柄落盘。同槽位任一 role 旧句柄非终态 → 拒绝（双写红线）。"""
    _validate_dir(args.evo_dir)
    registry = _read_registry(args.evo_dir, args.round)
    key = _slot_key(args.parallel_idx)
    roles = registry.get(key) if isinstance(registry.get(key), dict) else {}
    live = {}
    for role, entry in roles.items():
        if isinstance(entry, dict) and entry.get("terminal") is None:
            live[role] = entry
    if live:
        role, old = sorted(live.items())[0]
        _abort(
            f"slot {key} (round {args.round}) still has a live agent "
            f"(role={role}, agent_id={old.get('agent_id')}, "
            f"spawned_at={old.get('spawned_at')}). Re-spawn requires "
            "mark-terminal first (TaskStop the old agent via check-orphans) — "
            "double-write on the same parallel dir is forbidden.",
            code=3,
        )
    roles[args.role] = {
        "agent_id": args.agent_id,
        "spawned_at": _now_iso(),
        "terminal": None,
        "stopped_at": None,
        "exit_status": None,
    }
    registry[key] = roles
    _write_registry(args.evo_dir, args.round, registry)
    LOGGER.info(
        "agent_registry: registered round_%d/%s role=%s agent_id=%s",
        args.round,
        key,
        args.role,
        args.agent_id,
    )


def _mark_terminal(
    registry: dict,
    key: str,
    role: str,
    exit_status: str | None,
    evo_dir: str,
    round_num: int,
) -> bool:
    """公共置终态逻辑；返回是否写入成功。"""
    roles = registry.get(key)
    if not isinstance(roles, dict):
        return False
    entry = roles.get(role)
    if not isinstance(entry, dict):
        return False
    entry["terminal"] = True
    entry["stopped_at"] = _now_iso()
    if exit_status:
        entry["exit_status"] = exit_status
    _write_registry(evo_dir, round_num, registry)
    return True


def cmd_mark_terminal(args: argparse.Namespace) -> None:
    """TaskStop / TaskOutput 收集完成后置终态。"""
    _validate_dir(args.evo_dir)
    _validate_exit_status(args.exit_status)
    registry = _read_registry(args.evo_dir, args.round)
    key = _slot_key(args.parallel_idx)
    if not _mark_terminal(
        registry, key, args.role, args.exit_status, args.evo_dir, args.round
    ):
        _abort(
            f"slot {key} role={args.role} (round {args.round}) not found in "
            "registry; nothing to mark (non-fatal for fresh slots, but re-spawn "
            "after registry loss cannot distinguish orphans — see check-orphans)"
        )
    LOGGER.info(
        "agent_registry: marked terminal round_%d/%s role=%s exit_status=%s",
        args.round,
        key,
        args.role,
        args.exit_status or "unknown",
    )


def cmd_mark_terminal_by_dir(args: argparse.Namespace) -> None:
    """SubagentStop hook 专用：从 parallel 目录路径反解 evo_dir/round/idx。"""
    parallel_dir = os.path.abspath(args.parallel_dir)
    round_dir = os.path.dirname(parallel_dir)
    evo_dir = os.path.dirname(round_dir)
    round_base = os.path.basename(round_dir)
    slot = os.path.basename(parallel_dir)
    if not round_base.startswith("round_") or not slot.startswith("parallel_"):
        _abort(f"path is not <evo_dir>/round_N/parallel_P: {parallel_dir}")
    suffix = round_base.removeprefix("round_")
    if not suffix.isdigit():
        _abort(f"round directory not numeric: {round_base}")
    idx = slot.removeprefix("parallel_")
    if not idx.isdigit():
        _abort(f"parallel directory not numeric: {slot}")
    _validate_exit_status(args.exit_status)
    registry = _read_registry(evo_dir, int(suffix))
    if not _mark_terminal(
        registry, slot, args.role, args.exit_status, evo_dir, int(suffix)
    ):
        # agent 从未被注册（spawn 早于注册表机制，或注册表损坏重置）——
        # 静默跳过：marker（worker/reviewer exit status）与 state.json 的更新照常，
        # 注册表只补台账，不阻断 hook 主流程。
        LOGGER.info(
            "agent_registry: no registry entry for %s role=%s; skipping "
            "(marker + state_ops updates proceed)",
            parallel_dir,
            args.role,
        )
        return
    LOGGER.info(
        "agent_registry: marked terminal %s role=%s exit_status=%s",
        parallel_dir,
        args.role,
        args.exit_status or "unknown",
    )


def cmd_list(args: argparse.Namespace) -> None:
    """列出注册条目（stdout JSON，agent 调用协议通道）。"""
    _validate_dir(args.evo_dir)
    rounds: list[int]
    if args.round is not None:
        rounds = [args.round]
    else:
        rounds = _list_registry_rounds(args.evo_dir)
    out: dict[str, Any] = {}
    for r in rounds:
        registry = _read_registry(args.evo_dir, r)
        if registry:
            out[f"round_{r}"] = registry
    if args.format == "lines":
        for rk, slots in out.items():
            for slot, roles in sorted(slots.items()):
                for role, entry in sorted(roles.items()):
                    state = "terminal" if entry.get("terminal") else "LIVE"
                    DATA_LOGGER.info(
                        "%s/%s role=%s agent_id=%s %s exit=%s",
                        rk,
                        slot,
                        role,
                        entry.get("agent_id"),
                        state,
                        entry.get("exit_status") or "-",
                    )
    else:
        DATA_LOGGER.info("%s", json.dumps(out, ensure_ascii=False, indent=2))


def _list_registry_rounds(evo_dir: str) -> list[int]:
    numbers = []
    try:
        entries = os.listdir(evo_dir)
    except OSError:
        return []
    for d in entries:
        if not d.startswith("round_"):
            continue
        suffix = d.removeprefix("round_")
        if suffix.isdigit() and os.path.isfile(
            os.path.join(evo_dir, d, REGISTRY_FILENAME)
        ):
            numbers.append(int(suffix))
    return sorted(numbers)


def cmd_check_orphans(args: argparse.Namespace) -> None:
    """列出 terminal=null 的条目 —— 重入杀旧批 / R18 的输入。"""
    _validate_dir(args.evo_dir)
    rounds: list[int]
    if args.round is not None:
        rounds = [args.round]
    else:
        rounds = _list_registry_rounds(args.evo_dir)
    orphans: dict[str, Any] = {}
    for r in rounds:
        registry = _read_registry(args.evo_dir, r)
        live = {}
        for slot, roles in registry.items():
            if not isinstance(roles, dict):
                continue
            live_roles = {}
            for role, e in roles.items():
                if isinstance(e, dict) and e.get("terminal") is None:
                    live_roles[role] = e
            if live_roles:
                live[slot] = live_roles
        if live:
            orphans[f"round_{r}"] = live
    if orphans:
        DATA_LOGGER.info("%s", json.dumps(orphans, ensure_ascii=False, indent=2))
        sys.exit(0)  # 有孤儿也是正常输出，退出码 0；调用方按 JSON 判空
    else:
        DATA_LOGGER.info("{}")


# ---------------------------------------------------------------------------
# argparse wiring
# ---------------------------------------------------------------------------


def _register_commands(sub) -> None:
    p = sub.add_parser("register", help="Record a spawned agent handle (terminal=null)")
    p.add_argument("--evo-dir", required=True)
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--parallel-idx", type=int, required=True)
    p.add_argument(
        "--agent-id",
        required=True,
        help="task_id/agentId returned by the Task/Agent tool",
    )
    p.add_argument(
        "--role",
        default="worker",
        choices=VALID_ROLES,
        help="worker=lingxi/ops-partial；reviewer=evo-reviewer",
    )
    p.set_defaults(func=cmd_register)

    p = sub.add_parser(
        "mark-terminal", help="Mark slot agent terminal (TaskStop/collected)"
    )
    p.add_argument("--evo-dir", required=True)
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--parallel-idx", type=int, required=True)
    p.add_argument("--role", default="worker", choices=VALID_ROLES)
    p.add_argument("--exit-status", default=None, choices=VALID_EXIT_STATUS)
    p.set_defaults(func=cmd_mark_terminal)

    p = sub.add_parser(
        "mark-terminal-by-dir",
        help="Mark terminal from <evo_dir>/round_N/parallel_P path (SubagentStop hook)",
    )
    p.add_argument("--parallel-dir", required=True)
    p.add_argument("--role", default="worker", choices=VALID_ROLES)
    p.add_argument("--exit-status", default=None, choices=VALID_EXIT_STATUS)
    p.set_defaults(func=cmd_mark_terminal_by_dir)

    p = sub.add_parser("list", help="List registry entries")
    p.add_argument("--evo-dir", required=True)
    p.add_argument("--round", type=int, default=None, help="Omit to list all rounds")
    p.add_argument("--format", choices=["json", "lines"], default="json")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("check-orphans", help="List non-terminal entries (live agents)")
    p.add_argument("--evo-dir", required=True)
    p.add_argument("--round", type=int, default=None)
    p.set_defaults(func=cmd_check_orphans)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent_registry.py",
        description="Subagent handle registry for evolution agents "
        "(agent_id persistence, orphan detection, re-entry safety)",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    _register_commands(sub)
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = _build_parser().parse_args()
    try:
        result = args.func(args)
    except RegistryError as e:
        LOGGER.error("agent_registry: FATAL — %s", e)
        sys.exit(e.code)
    sys.exit(result if isinstance(result, int) else 0)


if __name__ == "__main__":
    main()
