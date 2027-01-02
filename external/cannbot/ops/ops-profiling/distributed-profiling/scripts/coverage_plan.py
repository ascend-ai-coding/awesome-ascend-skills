# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Offline BIU channel attribution and scope-preserving recollection for device-gated captures."""
import argparse
import json
import re
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import audit
from contract import BIU_LAYOUT, BIU_ROLES, CHANNELS, load_profile, mapping, require, tracks

SCOPES = ("channel", "group", "simultaneous")


def write(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)


def selection(profile):
    expected = tracks(profile)
    channels = [c for c, pid in CHANNELS.items() if pid in expected]
    require(len(channels) == len(expected) and channels, "unsupported BIU tracks")
    return channels


def driver_status(log, devices, channels):
    """Use start configuration, never a zero stop code alone, to establish V2."""
    calls = defaultdict(list)
    config = defaultdict(list)
    paths = {
        "selector": r"PIPE_BIU (start|stop) dev=(\d+) ch=(\d+) rc=(-?\d+)",
        "observer": r"BIU_(START|STOP) pid=\d+ dev=(\d+) ch=(\d+) rc=(-?\d+)",
    }
    expected = {
        (d, c)
        for d in devices
        for c in channels
    }
    active = set()
    for source, pattern in paths.items():
        for op, d, c, rc in re.findall(pattern, log):
            key = (int(d), int(c))
            require(key in expected, "unexpected driver channel")
            active.add(source)
            calls[key, source, op.lower()].append(int(rc))
    pattern = (r"(?:PIPE_BIU config|BIU_START pid=\d+) dev=(\d+) ch=(\d+)"
               r"(?: rc=-?\d+)? bytes=(\d+) loss=(-?\d+)")
    for d, c, size, flag in re.findall(pattern, log):
        key = (int(d), int(c))
        require(key in expected, "unexpected BIU configuration")
        config[key].append((int(size), int(flag)))
    result = {}
    for key in expected:
        starts = [calls[key, s, "start"] for s in active]
        stops = [calls[key, s, "stop"] for s in active]
        if any(2326 in values for values in stops):
            state = "invalid", "driver_loss"
        elif not active:
            state = "unknown", "no_telemetry"
        elif any(values != [0] for values in starts + stops):
            state = "invalid", "driver_call_missing_duplicate_or_failed"
        elif config[key] != [(17, 1)]:
            state = "unknown", "v2_unconfirmed"
        else:
            state = "usable", "v2_no_loss_reported"
        result[key] = state
    warnings = re.findall(r"InstrProf channel (\d+).*has data loss", log, re.I)
    losses = Counter(c for (d, c), (_, reason) in result.items() if reason == "driver_loss")
    require(
        len(warnings) == len(re.findall(r"InstrProf channel .*has data loss", log, re.I))
        and not (Counter(map(int, warnings)) - losses),
        "unattributed driver loss warning",
    )
    return result


def read_rank(directory, profile, device):
    dump = audit.only(directory.rglob("op_basic_info.txt")).parent
    require(dump.name == "dump" and dump.parent.parent.parent == directory
            and dump.parent.name.isdigit(), "unexpected kernel launch directory")
    soc = audit.check_kernel(dump.parent, profile, device)
    require(soc, "missing device type")
    audit.only(dump.parent.rglob("visualize_data.bin"))
    expected = tracks(profile)
    pairs = profile.get("marker_pairs", {})
    raw, invalid = audit.raw_lanes(list(dump.glob("timeline.bin.*")), profile, soc)
    require(set(raw) <= expected, "unexpected BIU track")
    trace = audit.only(dump.parent.rglob("trace.json"))
    require(directory.resolve() in trace.resolve().parents, "trace outside device")
    events = defaultdict(list)
    source = json.loads(trace.read_text())
    metadata = {k: source[k] for k in ("displayTimeUnit",) if k in source}
    for event in source["traceEvents"]:
        if event.get("ph") == "X":
            require(event["pid"] in expected, "unexpected trace track")
            events[event["pid"]].append(event)
    present = {
        e["tid"]
        for lane in events.values()
        for e in lane
        if e["dur"] > 0
    }
    # An absent required pipe with no identified missing lane is a rank-wide failure.
    if set(events) == expected and not set(profile["pipes"]) <= present:
        invalid.update({pid: "missing_required_pipe" for pid in expected})
    seen = {
        name
        for counts in raw.values()
        for _, _, name in counts
    }
    require(set(pairs) <= seen, "declared marker absent from entire rank")
    for c in selection(profile):
        pid = CHANNELS[c]
        if pid not in raw or not events[pid]:
            invalid[pid] = "missing_raw_or_trace"
        if pid in invalid:
            continue
        local_pairs = {name: pairs[name] for _, _, name in raw[pid]}
        # Compare lane-local marker counts without requiring unrelated markers on every core.
        try:
            audit.require_pairs(raw[pid], local_pairs, "BIU")
            primary = "CUBE" if BIU_LAYOUT[c][1] == "cubecore" else "VECTOR"
            local = dict(profile, biu_channels=[c], pipes=[primary], marker_pairs=local_pairs)
            require(not any(e.get("name") in pairs and e["name"] not in local_pairs
                            for e in events[pid]), "trace-only marker")
            audit.summarize(events[pid], local, raw[pid])
        except (ValueError, KeyError, TypeError) as error:
            invalid[pid] = str(error)
    return events, invalid, soc, metadata


def channel_failure(failure):
    # All global checks are repeated before attributing a failure to a lane.
    error = failure.get("error")
    return failure.get("phase") == "audit" and isinstance(error, str) and (
        error == "reported InstrProf data loss"
        or re.fullmatch(r"rank \d+ device \d+: core[0-5]\.(cubecore|veccore[01]) incomplete_biu_end",
                        error) is not None
    )


def inspect(root, binary):
    profile = load_profile(root / "profile.json")
    meta = json.loads((root / "capture.json").read_text())
    require(meta.get("metric", "PipeTimeline") == "PipeTimeline", "BIU requires PipeTimeline")
    require(meta["mode"] == "device"
            and meta["phase"] in ("audit", "complete")
            and audit.registered_tool(meta["tool_sha256"]), "unsupported capture")
    devices = meta["devices"]
    ids = mapping(devices, profile["cards"])
    require((root / "identity.txt").read_text().split() == [devices, binary], "identity mismatch")
    log = (root / "console.log").read_text(errors="replace")
    audit.check_completion(log, binary)
    audit.stages(log, profile["cards"], True)
    if (root / "failure.json").exists():
        failure = json.loads((root / "failure.json").read_text())
        require(channel_failure(failure), "unrelated capture failure")
    native = audit.reports(root / "native", profile, binary, devices)
    audit.reports(root / "precision", profile, binary, devices, native)
    run = audit.only((root / "pipe").glob("OPPROF_*"))
    require({p.name for p in run.glob("device*") if p.is_dir()} == {f"device{d}" for d in ids},
            "wrong device directories")
    channels = selection(profile)
    status = driver_status(log, ids, channels)
    rows, usable, chips = [], {}, []
    for rank, dev in enumerate(ids):
        directory = run / f"device{dev}"
        require(run.resolve() in directory.resolve().parents, "device outside capture")
        events, invalid, soc, metadata = read_rank(directory, profile, dev)
        chips.append(soc)
        for ch in channels:
            pid = CHANNELS[ch]
            state, reason = status[dev, ch]
            if pid in invalid and reason != "driver_loss":
                state, reason = "invalid", invalid[pid]
            rows.append(dict(rank=rank, device=dev, channel=ch, group=BIU_LAYOUT[ch][0],
                             track=pid, status=state, reason=reason))
            if state == "usable":
                usable[rank, ch] = events[pid], metadata
    identity = dict(devices=devices, soc=chips, stable=native, tool=meta["tool_sha256"],
                    profile={k: v for k, v in profile.items()
                             if k not in ("samples", "biu_channels", "roles")})
    return profile, identity, rows, usable


def units(profile, scope):
    channels = selection(profile)
    if scope == "channel":
        return [((r, c),) for r in range(profile["cards"]) for c in channels]
    groups = sorted({BIU_LAYOUT[c][0] for c in channels})
    require(len(channels) == len(groups) * len(BIU_ROLES), "group analysis requires all three channels")
    if scope == "simultaneous":
        return [tuple((r, c) for r in range(profile["cards"]) for c in channels)]
    require(scope == "group", "invalid scope")
    return [tuple((r, c) for c in channels if BIU_LAYOUT[c][0] == g)
            for r in range(profile["cards"]) for g in groups]


def retry_profile(profile, missing):
    groups = {
        BIU_LAYOUT[c][0]
        for unit in missing
        for _, c in unit
    }
    # Every rank participates. Keep the requested peers of each missing group.
    channels = [c for c in selection(profile) if BIU_LAYOUT[c][0] in groups]
    roles = sorted({BIU_LAYOUT[c][1] for c in channels})
    return dict(profile, samples=len(groups), roles=roles, biu_channels=channels)


def plan(roots, out, binary, scope):
    """First capture defines the target. Never construct a timeline from different attempts."""
    require(roots and not out.exists(), "need captures and a new output directory")
    out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        view = Path(scratch) / "view"
        view.mkdir(mode=0o700)
        result = _plan(roots, view, binary, scope)
        view.rename(out)
    print(out / "coverage.json", [dict(a["counts"]) for a in result["attempts"]],
          "selected", len(result["selected"]), "missing", len(result["missing"]))
    return result


def _plan(roots, out, binary, scope):
    selected, attempts = [], []
    for i, root in enumerate(roots):
        profile, identity, rows, usable = inspect(root, binary)
        if i == 0:
            target, reference = profile, identity
            missing = units(target, scope)
        require(identity == reference, "incompatible captures")
        tag = f"attempt-{i}"
        counts = Counter(row["status"] for row in rows)
        attempts.append(dict(source=str(root.resolve()), attempt=tag, counts=counts, channels=rows))
        for unit in list(missing):
            if not all(key in usable for key in unit):
                continue
            files = []
            for rank in sorted({r for r, _ in unit}):
                channels = [c for r, c in unit if r == rank]
                events = [
                    e
                    for c in channels
                    for e in usable[rank, c][0]
                ]
                filename = f"{tag}-rank{rank}-ch{channels[0]}.json"
                # All channels in a unit for this rank come from the same trace.
                metadata = usable[rank, channels[0]][1]
                write(out / filename, dict(traceEvents=events, **metadata))
                files.append(dict(rank=rank, channels=channels, trace=filename))
            selected.append(dict(attempt=tag, files=files))
            missing.remove(unit)
    report = dict(scope=scope, binary=binary, target=target, identity=reference, attempts=attempts,
                  selected=selected, missing=missing, complete=not missing,
                  quantitative_use="unverified")
    if missing:
        write(out / "retry.json", retry_profile(target, missing))
    write(out / "coverage.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--scope", choices=SCOPES, required=True)
    args = parser.parse_args()
    try:
        report = plan(args.captures, args.out, args.binary, args.scope)
    except (KeyError, ValueError, TypeError, OSError) as error:
        sys.exit(f"invalid capture: {error}")
    if not report["complete"]:
        sys.exit(2)
