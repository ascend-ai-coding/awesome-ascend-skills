# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Locate moving internal gaps in two audited traces. No time correction."""

import argparse
import json
from pathlib import Path

from audit import reports, require, summarize
from contract import load_profile


def gap_bounds(events, pipe="CUBE"):
    spans = [
        (float(e["ts"]), float(e["ts"]) + float(e["dur"]), e["tid"])
        for e in events
        if e.get("ph") == "X" and e["dur"] > 0 and not e.get("name", "").startswith("MarkStamp")
    ]
    intervals = sorted((a, b) for a, b, kind in spans if kind == pipe)
    if not intervals:
        return None
    end = intervals[0][1]
    longest = 0
    bounds = None
    for a, b in intervals[1:]:
        if a - end > longest:
            longest = a - end
            bounds = (end, a)
        end = max(end, b)
    if bounds is None:
        return None
    return dict(
        before_us=bounds[0] - min(a for a, _, _ in spans),
        gap_us=longest,
        after_us=max(b for _, b, _ in spans) - bounds[1],
    )


def describe(index, root, profile, pipe):
    cards = profile["cards"]
    require(
        index["case"] == profile["case"]
        and len(index["ranks"]) == cards
        and index.get("profile", profile) == profile,
        "capture profile mismatch",
    )
    rows = []
    ordered = sorted(index["ranks"], key=lambda r: r["rank"])
    legacy = None
    if "profile" not in index:
        devices = ",".join(str(row["device"]) for row in ordered)
        legacy = reports(root / "native", profile, index["binary"], devices)
        require(
            legacy == reports(root / "precision", profile, index["binary"], devices),
            "legacy input identity changed",
        )
    for row in ordered:
        path = (root / row["trace"]).resolve()
        require(root.resolve() in path.parents, "trace outside capture")
        events = json.loads(path.read_text())["traceEvents"]
        metrics = summarize(events, profile)
        require(all(row[k] == v for k, v in metrics.items()), "trace differs from index")
        rows.append(
            dict(
                rank=row["rank"],
                device=row["device"],
                submit_offset_us=row["submit_offset_us"],
                stable=legacy[row["rank"]] if legacy is not None else row["stable"],
                bounds=gap_bounds(events, pipe),
            )
        )
    require([r["rank"] for r in rows] == list(range(cards)), "duplicate or missing rank")
    return dict(
        finding=index["finding"],
        **(
            {k: index[k] for k in ("gate_release_skew_us", "gate_signal_skew_us", "span_spread_us")}
            if index.get("mode") == "device"
            else {}
        ),
        submit_skew_us=index["submit_skew_us"],
        latest_submit_rank=index["latest_submit_rank"],
        ranks=rows,
    )


def compare(first, second, first_root, second_root, profile=None, pipe=None):
    require(all(run.get("metric", "PipeTimeline") == "PipeTimeline" for run in (first, second)),
            "gap comparison requires PipeTimeline")
    require(first["binary"] == second["binary"], "different operator binaries")
    require(
        first.get("mode", "aligned") == second.get("mode", "aligned"), "different capture modes"
    )
    profile = profile or first.get("profile")
    require(profile, "legacy indexes need --profile")
    pipe = pipe or ("CUBE" if "CUBE" in profile["pipes"] else profile["pipes"][0])
    require(pipe in profile["pipes"], "pipe not required by profile")
    runs = [
        describe(first, first_root, profile, pipe),
        describe(second, second_root, profile, pipe),
    ]
    require(
        [r["stable"] for r in runs[0]["ranks"]] == [r["stable"] for r in runs[1]["ranks"]],
        "different input identity",
    )
    require(
        [r["device"] for r in runs[0]["ranks"]] == [r["device"] for r in runs[1]["ranks"]],
        "different rank mapping",
    )
    return dict(pipe=pipe, runs=runs, quantitative_use="unverified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--pipe")
    for name in ("first", "second"):
        parser.add_argument(name, type=Path, help="audit JSON")
        parser.add_argument("--" + name + "-root", type=Path, help="defaults to index directory")
    args = parser.parse_args()
    result = compare(
        json.loads(args.first.read_text()),
        json.loads(args.second.read_text()),
        args.first_root or args.first.parent,
        args.second_root or args.second.parent,
        load_profile(args.profile) if args.profile else None,
        args.pipe,
    )
    print(json.dumps(result, indent=2))
