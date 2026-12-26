#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Stage an OpKit package as a CANN custom-OPP vendor tree.

The OpKit runtime resolves device binaries through the standard OPP layout:
`<vendor>/op_impl/ai_core/tbe/kernel/config/<soc>/binary_info_config.json`
plus the logical `binPath`/`jsonPath` records it declares.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

# OPP binary_info_config.json coreType enum; MIX kernels also require multiKernelType=1.
CORE_TYPES = {"MIX": 0, "AiCore": 1, "VectorCore": 2}


def kernel_index(package: Path, soc: str) -> tuple[dict, list[tuple[Path, str]]]:
    """Build binary_info_config.json from the published kernel metadata."""
    index: dict[str, dict] = {}
    copies: list[tuple[Path, str]] = []
    root = package / "kernel" / soc
    for meta_path in sorted(root.rglob("*.json")):
        meta = json.loads(meta_path.read_text())
        keys = meta["supportInfo"]["simplifiedKey"]
        op_type = keys[0].split("/", 1)[0]
        core_type = meta.get("coreType")
        if core_type not in CORE_TYPES:
            raise ValueError(f"{meta_path}: unsupported coreType {core_type!r}")
        record = {
            "simplifiedKey": keys,
            "binPath": meta["filePath"],
            "jsonPath": meta_path.relative_to(package / "kernel").as_posix(),
            "coreType": CORE_TYPES[core_type],
        }
        if core_type == "MIX":
            record["multiKernelType"] = 1
        index.setdefault(op_type, {"simplifiedKeyMode": 2, "binaryList": []})[
            "binaryList"
        ].append(record)
        copies.append((meta_path, record["jsonPath"]))
        copies.append((meta_path.with_suffix(".o"), record["binPath"]))
    return index, copies


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--vendor", type=Path, required=True)
    parser.add_argument("--lib", type=Path, required=True)
    parser.add_argument("--soc", default="ascend950")
    args = parser.parse_args()

    package = args.package.resolve()
    vendor = args.vendor.resolve()
    descriptor = json.loads((package / "package.json").read_text())
    kernel_root = vendor / "op_impl" / "ai_core" / "tbe" / "kernel"

    api_headers = []
    for module in descriptor["modules"].values():
        api = package / module / "op_api"
        expected = api / f"aclnn_{Path(module).name}.h"
        if not expected.is_file():
            parser.error(f"missing ACLNN header: {expected}")
        api_headers.extend(sorted(api.glob("aclnn_*.h")))
    if not api_headers:
        parser.error(f"no ACLNN modules in {package / 'package.json'}")

    index, copies = kernel_index(package, args.soc)
    if not index:
        print("error: package published no device kernels", file=sys.stderr)
        return 1
    for source, logical in copies:
        destination = kernel_root / logical
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    config = kernel_root / "config" / args.soc
    config.mkdir(parents=True, exist_ok=True)
    (config / "binary_info_config.json").write_text(json.dumps(index, indent=2) + "\n")

    headers = vendor / "op_api" / "include" / "aclnnop"
    headers.mkdir(parents=True, exist_ok=True)
    for header in api_headers:
        shutil.copy2(header, headers / header.name)
    lib_dir = vendor / "op_api" / "lib"
    lib_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.lib, lib_dir / args.lib.name)

    print(f"[stage] vendor: {vendor}")
    print(f"[stage] operators: {sorted(index)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
