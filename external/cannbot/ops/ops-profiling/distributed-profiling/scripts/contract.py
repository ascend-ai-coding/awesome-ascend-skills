# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Operator-supplied expectations for a single distributed timeline launch."""

import json
from pathlib import Path


# Layout verified with the v3 AArch64 selector in assets/channels.cpp.
# Unknown devices must establish their own channel map before scoped capture.
BIU_FIRST = 11
BIU_GROUPS = 6
BIU_ROLES = ("cubecore", "veccore0", "veccore1")
BIU_LAYOUT = {
    BIU_FIRST + group * len(BIU_ROLES) + offset: (group, role)
    for group in range(BIU_GROUPS)
    for offset, role in enumerate(BIU_ROLES)
}
CHANNELS = {c: f"core{group}.{role}" for c, (group, role) in BIU_LAYOUT.items()}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def load_profile(path):
    p = json.loads(Path(path).read_text())
    for k in ("case", "kernel_filter", "op_name"):
        require(isinstance(p[k], str) and p[k].strip(), f"missing {k}")
    for k in ("cards", "samples", "block_dim"):
        require(type(p[k]) is int and p[k] > 0, f"invalid {k}")
    require(type(p["is_mc2"]) is int and p["is_mc2"] in (0, 1), "invalid is_mc2")
    for k in ("roles", "pipes", "stable_fields"):
        values = p[k]
        require(
            isinstance(values, list)
            and values
            and all(isinstance(v, str) and v for v in values)
            and len(set(values)) == len(values),
            f"invalid {k}",
        )
    require(
        isinstance(p["report_fields"], dict)
        and isinstance(p["check_fields"], dict)
        and p["check_fields"],
        "declare output checks",
    )
    pairs = p.get("marker_pairs", {})
    require(isinstance(pairs, dict), "invalid marker_pairs")
    for name, pipe in pairs.items():
        number = name[len("MarkStamp"):]
        require(
            name.startswith("MarkStamp")
            and number.isascii()
            and number.isdecimal()
            and len(number) <= 4
            and str(int(number)) == number
            and int(number) < 4096
            and pipe in ("VECTOR", "CUBE", "MTE1", "MTE2", "MTE3", "FIXP"),
            "invalid marker pair",
        )
    if "biu_channels" in p:
        channels = p["biu_channels"]
        require(
            isinstance(channels, list) and channels
            and all(type(c) is int and c in BIU_LAYOUT for c in channels)
            and len(channels) == len(set(channels)),
            "invalid biu_channels",
        )
        require(
            p["samples"] == len({BIU_LAYOUT[c][0] for c in channels})
            and set(p["roles"]) == {BIU_LAYOUT[c][1] for c in channels},
            "biu_channels disagree with samples or roles",
        )
    return p


def tracks(profile):
    if "biu_channels" in profile:
        return {CHANNELS[c] for c in profile["biu_channels"]}
    return {f"core{i}.{role}" for i in range(profile["samples"]) for role in profile["roles"]}


def mapping(devices, cards):
    require(isinstance(devices, str), "invalid device mapping")
    ids = list(map(int, devices.split(",")))
    require(len(set(ids)) == len(ids) == cards and min(ids) >= 0, "invalid device mapping")
    return ids

INSTRUCTION_PIPES = {"cube", "fixp", "vector", "mte1", "mte2", "mte3"}


def validate_metric(profile, metric, pipe_filter):
    require(metric in ("PipeTimeline", "InstrTimeline"), "unknown timeline metric")
    if metric == "PipeTimeline":
        require(pipe_filter is None, "--instr-timeline-pipe requires InstrTimeline")
        return
    require(not profile.get("marker_pairs") and "biu_channels" not in profile,
            "InstrTimeline cannot use PipeTimeline markers or BIU selection")
    expected = {pipe.lower() for pipe in profile["pipes"]}
    require(expected <= INSTRUCTION_PIPES, "unsupported instruction pipe in profile")
    if pipe_filter is not None:
        names = pipe_filter.split("|")
        require(set(names) <= INSTRUCTION_PIPES and len(names) == len(set(names)),
                "invalid instruction pipe filter")
        require(expected <= set(names), "filter excludes required pipes")
