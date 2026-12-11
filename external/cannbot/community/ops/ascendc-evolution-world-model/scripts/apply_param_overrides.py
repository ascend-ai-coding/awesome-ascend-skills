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
"""apply_param_overrides.py — 确定性应用参数扫描提案（reviewer 专用）。

Worker 只提交纯参数补丁提案（`param_sweep/proposals.json`），reviewer 在 scratch
副本上机械应用后测量，禁止 LLM 手工编辑内核代码。

提案格式：
  {
    "config_index": 1,
    "hypothesis": "blockDim 4→8 ...",
    "patches": [
      {"file": "kernel/foo.cpp", "old": "constexpr int TILE = 64;",
       "new": "constexpr int TILE = 128;", "count": 1}
    ]
  }

Usage:
  python3 apply_param_overrides.py --src DIR --dst DIR --config proposals.json \
      [--config-index N]
  # config 文件也可以是 {"configs": [ ... ]}，用 --config-index 选择第 N 项。

Exit codes:
  0  成功应用（stdout 输出 JSON 摘要）
  2  提案无效（路径越界/old 未命中/命中次数不符/文件缺失），dst 不被修改
"""

import argparse
import json
import os
import shutil
import sys


def _fail(message):
    print(json.dumps({"ok": False, "error": message}, ensure_ascii=False))
    return 2


def _load_config(path, index):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "configs" in data:
        configs = data.get("configs")
        if not isinstance(configs, list) or not configs:
            raise ValueError("configs 必须是非空数组")
        if index is None:
            raise ValueError("配置文件包含多个 configs，必须指定 --config-index")
        try:
            return configs[int(index)]
        except (IndexError, TypeError, ValueError):
            raise ValueError(f"config-index 超出范围: {index}")
    return data


def _validate_patch(patch, dst_root):
    if not isinstance(patch, dict):
        raise ValueError("patch 必须是对象")
    rel = str(patch.get("file") or "")
    old = patch.get("old")
    new = patch.get("new")
    if not rel or os.path.isabs(rel) or ".." in rel.split("/"):
        raise ValueError(f"非法文件路径: {rel!r}")
    if not isinstance(old, str) or not old:
        raise ValueError(f"{rel}: old 必须是非空字符串")
    if not isinstance(new, str):
        raise ValueError(f"{rel}: new 必须是字符串")
    expected = patch.get("count", 1)
    if not isinstance(expected, int) or expected < 1:
        raise ValueError(f"{rel}: count 必须是正整数")
    target = os.path.abspath(os.path.join(dst_root, rel))
    if os.path.commonpath([target, dst_root]) != dst_root:
        raise ValueError(f"{rel}: 路径越界")
    if not os.path.isfile(target):
        raise ValueError(f"{rel}: 文件不存在")
    with open(target, "r", encoding="utf-8") as f:
        text = f.read()
    hits = text.count(old)
    if hits != expected:
        raise ValueError(f"{rel}: old 命中 {hits} 次，期望 {expected} 次")
    return target, old, new, expected


def apply_config(src_dir, dst_dir, config):
    patches = config.get("patches") if isinstance(config, dict) else None
    if not isinstance(patches, list) or not patches:
        raise ValueError("patches 必须是非空数组")

    # 两阶段：先全量校验（任何失败都不碰 dst），再复制与应用。
    if os.path.exists(dst_dir):
        raise ValueError(f"dst 已存在，拒绝覆盖: {dst_dir}")
    shutil.copytree(
        src_dir,
        dst_dir,
        ignore=shutil.ignore_patterns(
            "review",
            "profiling",
            "param_sweep",
            "build",
            "build_out",
            "__pycache__",
            ".git",
        ),
    )
    dst_root = os.path.abspath(dst_dir)
    try:
        validated = [_validate_patch(p, dst_root) for p in patches]
    except ValueError:
        shutil.rmtree(dst_dir, ignore_errors=True)
        raise

    touched = []
    for target, old, new, expected in validated:
        with open(target, "r", encoding="utf-8") as f:
            text = f.read()
        updated = text.replace(old, new, expected)
        tmp = target + ".apply_param.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(updated)
        os.replace(tmp, target)
        touched.append(os.path.relpath(target, dst_root).replace(os.sep, "/"))

    return {
        "ok": True,
        "dst": os.path.abspath(dst_dir),
        "config_index": config.get("config_index"),
        "hypothesis": config.get("hypothesis"),
        "patch_count": len(validated),
        "files": sorted(set(touched)),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Deterministically apply worker param-sweep proposals "
        "to a scratch copy (reviewer-only tool)."
    )
    parser.add_argument(
        "--src", required=True, help="候选项源码目录（通常为变体目录或 kernel 快照）"
    )
    parser.add_argument("--dst", required=True, help="scratch 目标目录（必须不存在）")
    parser.add_argument(
        "--config", required=True, help="proposals.json / 单个 config JSON"
    )
    parser.add_argument(
        "--config-index",
        type=int,
        default=None,
        help="配置文件中包含 configs 数组时选择下标",
    )
    args = parser.parse_args(argv)

    src = os.path.abspath(args.src)
    dst = os.path.abspath(args.dst)
    if not os.path.isdir(src):
        return _fail(f"src 目录不存在: {src}")
    if dst == src or dst.startswith(src + os.sep):
        return _fail("dst 不得位于 src 内部")

    try:
        config = _load_config(args.config, args.config_index)
        summary = apply_config(src, dst, config)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return _fail(str(exc))

    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
