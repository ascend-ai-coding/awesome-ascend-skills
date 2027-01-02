#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Publish ACLNN Host sources and device binaries for one DSL operator."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import sys
from importlib.metadata import distribution
from pathlib import Path


def ensure_optimizer(work: Path) -> None:
    """Copy bin/opkit-opt when the CANN wheel omits the executable bit."""
    if os.environ.get("CANNBOT_OPKIT_OPT"):
        return
    source = Path(distribution("opkit").locate_file("opkit/bin/opkit-opt"))
    if os.access(source, os.X_OK):
        return
    target = work / "tool" / "opkit-opt"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    os.environ["CANNBOT_OPKIT_OPT"] = str(target)
    print(f"[opkit] using executable opkit-opt copy: {target}")


def verify_package(output: Path, operator: str, target: str) -> None:
    """Check the single-operator package before handing it to CMake."""
    from opkit.integrity import verify_manifest
    from opkit.package import snake_case

    verify_manifest(output)
    descriptor = output / "package.json"
    package = json.loads(descriptor.read_text(encoding="utf-8"))
    if not isinstance(package, dict):
        raise ValueError(f"{descriptor}: expected a JSON object")
    module = f"aclnn/{snake_case(operator)}"
    expected = {
        "kind": "opkit",
        "target": target,
        "mode": "all",
        "operators": [operator],
        "modules": {operator: module},
    }
    for key, value in expected.items():
        if package.get(key) != value:
            raise ValueError(
                f"{descriptor}: expected {key}={value!r}, got {package.get(key)!r}"
            )
    for filename in ("plan.json", "CMakeLists.txt"):
        path = output / module / filename
        if not path.is_file():
            raise FileNotFoundError(f"missing OpKit module file: {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="DSL Python file")
    parser.add_argument("--operator", required=True, help="OpKit export name")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--target", default="dav-3510", help="device compile target")
    args = parser.parse_args()

    source = args.source.resolve()
    if not source.is_file():
        parser.error(f"missing DSL source: {source}")

    import opkit

    work = args.work.resolve()
    output = work / "opkit"
    if output.exists():
        shutil.rmtree(output)
    ensure_optimizer(work)

    published = opkit.build(
        collectors=source.parent,
        pattern=source.name,
        operators=[args.operator],
        target=args.target,
        output=output,
        mode="all",
        l0=True,
        l2=True,
    )
    verify_package(output, args.operator, args.target)
    print(f"[opkit] published and verified {args.operator}: {published}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
