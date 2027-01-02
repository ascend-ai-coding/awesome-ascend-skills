# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Shared structural checks for logical DAGs and physical allocation models."""


def validate_branches(spec):
    """Return step-to-branch membership, rejecting unknown or repeated ids."""
    step_ids = {step["id"] for step in spec["steps"]}
    branch_of = {}
    for bi, branch in enumerate(spec.get("exclusive_branches") or []):
        for sid in branch:
            if sid not in step_ids:
                raise ValueError(
                    f"exclusive_branches 分支{bi} 的 step id '{sid}' 不存在于 steps"
                )
            if sid in branch_of:
                raise ValueError(f"step '{sid}' 在互斥分支声明中重复（exclusive branches overlap）")
            branch_of[sid] = bi
    return branch_of


def validate_producers(spec, output_field):
    """Require SSA tensor names and a real producer for every pinned tensor."""
    written_by = {}
    for idx, step in enumerate(spec["steps"]):
        for tensor in step.get(output_field, []):
            if tensor in written_by:
                raise ValueError(
                    f"step {step['id']}: tensor '{tensor}' 被写入多次——输入须为单赋值（SSA）形态，"
                    f"循环累积请改写为逐轮新 tensor"
                )
            written_by[tensor] = idx
    validate_pinned(spec.get("pinned", []), written_by)
    return written_by


def validate_pinned(pinned, written):
    """Require a producer without imposing SSA on reusable physical buffers."""
    for tensor in pinned:
        if tensor not in written:
            raise ValueError(f"pinned tensor '{tensor}' 从未被写入——独占槽必须有产出的内容")
