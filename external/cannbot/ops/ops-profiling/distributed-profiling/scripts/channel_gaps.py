# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Compare internal gaps on matched tracks in two audited channel views."""
import argparse
import json
import math
import re
from pathlib import Path

from contract import CHANNELS, require


def intervals(events, pipe):
    spans = []
    for event in events:
        if (event["tid"] != pipe or event.get("ph") != "X"
                or event.get("name", "").startswith("MarkStamp")):
            continue
        start, duration = event["ts"], event["dur"]
        require(math.isfinite(start) and math.isfinite(duration)
                and duration >= 0 and math.isfinite(start + duration), "bad interval")
        if duration:
            spans.append((start, start + duration))
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return merged


def overlap(left, right):
    i = j = 0
    total = 0
    while i < len(left) and j < len(right):
        a, b = left[i]
        c, d = right[j]
        total += max(0, min(b, d) - max(a, c))
        if b <= d:
            i += 1
        else:
            j += 1
    return total


def measure(events, pipe, context, threshold):
    main, other = (intervals(events, name) for name in (pipe, context))
    if not main or not other:
        return None
    gaps = [(b, c) for (_, b), (c, _) in zip(main, main[1:]) if c - b >= threshold]
    return dict(active_us=sum(b - a for a, b in main),
                context_active_us=sum(b - a for a, b in other),
                gap_count=len(gaps), gap_us=sum(b - a for a, b in gaps),
                max_gap_us=max((b - a for a, b in gaps), default=0),
                context_in_gaps_us=overlap(gaps, other))


def selected(path, binary):
    data = json.loads(path.read_text())
    require(data["scope"] == "channel" and re.fullmatch("[a-f0-9]{64}", binary)
            and data["binary"] == binary, "wrong scope or binary")
    identity = data["identity"]
    profile = identity["profile"]
    devices = identity["devices"].split(",")
    require(identity["tool"] and len(devices) == len(identity["soc"]) ==
            len(identity["stable"]) == profile["cards"] and profile["stable_fields"]
            and all(row.get(k) is not None for row in identity["stable"]
                    for k in profile["stable_fields"]), "incomplete identity")
    rows = {}
    for attempt in data["attempts"]:
        for row in attempt["channels"]:
            key = attempt["attempt"], row["rank"], row["channel"]
            require(key not in rows, "duplicate audit row")
            rows[key] = row
    result = {}
    for selection in data["selected"]:
        tag = selection["attempt"]
        item, = selection["files"]
        ch, = item["channels"]
        rank = item["rank"]
        row = rows[tag, rank, ch]
        trace = (path.parent / item["trace"]).resolve()
        require(path.parent.resolve() == trace.parent and
                trace.name == f"{tag}-rank{rank}-ch{ch}.json", "wrong trace path")
        require(row["status"] == "usable" and row["track"] == CHANNELS[ch]
                and 0 <= rank < len(devices) and str(row["device"]) == devices[rank]
                and (rank, ch) not in result, "invalid or duplicate selection")
        result[rank, ch] = tag, trace
    return data, result


def compare(a, b, binary_a, binary_b, pipe, context, threshold):
    require(pipe != context and math.isfinite(threshold) and threshold >= 0, "bad parameters")
    left, x = selected(a, binary_a)
    right, y = selected(b, binary_b)
    require(left["identity"] == right["identity"], "identity mismatch")
    rows, skipped = [], []
    for rank, ch in sorted(x.keys() & y.keys()):
        metrics = []
        for side in (x, y):
            tag, path = side[rank, ch]
            events = json.loads(path.read_text())["traceEvents"]
            require(all(e["pid"] == CHANNELS[ch] for e in events), "foreign track")
            value = measure(events, pipe, context, threshold)
            if value is not None:
                metrics.append(dict(value, attempt=tag))
        if len(metrics) != 2:
            skipped.append((rank, ch))
            continue
        rows.append(dict(rank=rank, channel=ch, track=CHANNELS[ch], a=metrics[0], b=metrics[1]))
    require(rows, "no matched usable channels with both pipes")
    return dict(quantitative_use="unverified", pipe=pipe, context=context, min_gap_us=threshold,
                binary_a=binary_a, binary_b=binary_b, identity=left["identity"],
                targets=[left["target"], right["target"]], missing=[left["missing"], right["missing"]],
                unmatched=sorted(x.keys() ^ y.keys()), missing_pipes=skipped, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for side in ("a", "b"):
        parser.add_argument(side, type=Path)
        parser.add_argument("--binary-" + side, required=True)
    parser.add_argument("--pipe", required=True)
    parser.add_argument("--context", required=True)
    parser.add_argument("--min-gap-us", required=True, type=float)
    args = parser.parse_args()
    try:
        print(json.dumps(compare(args.a, args.b, args.binary_a, args.binary_b,
                                 args.pipe, args.context, args.min_gap_us), allow_nan=False))
    except (ValueError, KeyError, OSError, TypeError, IndexError) as exc:
        parser.error(str(exc))
