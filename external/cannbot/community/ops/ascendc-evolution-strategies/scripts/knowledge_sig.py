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
"""knowledge_sig.py — 从 lingxi evo 任务 prompt 提取策略签名，生成 CANNBOT_STRATEGY_SIG。

用法:
  python3 scripts/knowledge_sig.py ids  --prompt prompt.txt
  python3 scripts/knowledge_sig.py env  --prompt prompt.txt
  eval "$(python3 scripts/knowledge_sig.py env --prompt prompt.txt)"

优先级:
  1) strategy_combination = ... / 策略组合: ...
  2) sig=[...]
  3) 多段 sig 时取第一段非空（并给出 warning 到 stderr）
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


ID_RE = re.compile(r"\b[PDAXR]\d{1,3}\b")
PATTERNS = (
    r"strategy_combination\s*=\s*([^\n]+)",
    r"策略组合\s*[:：]\s*([^\n]+)",
    r"sig\s*=\s*\[([^\]]*)\]",
)


def extract_ids(text: str) -> list[str]:
    for pattern in PATTERNS:
        values: list[str] = []
        for match in re.finditer(pattern, text):
            values.extend(ID_RE.findall(match.group(1)))
        if values:
            ordered: list[str] = []
            for value in values:
                if value not in ordered:
                    ordered.append(value)
            return ordered
    return []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract lingxi evo strategy signature"
    )
    parser.add_argument("action", choices=["ids", "env"])
    parser.add_argument("--prompt", required=True, help="prompt file, or - for stdin")
    args = parser.parse_args(argv)

    if args.prompt == "-":
        text = sys.stdin.read()
    else:
        text = Path(args.prompt).read_text(encoding="utf-8", errors="ignore")
    ids = extract_ids(text)
    if args.action == "ids":
        print(",".join(ids))
    else:
        print(f"export CANNBOT_STRATEGY_SIG='{','.join(ids)}'")
    if not ids:
        print("warning: no strategy signature found in prompt", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
