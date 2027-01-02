# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Audit one distributed capture. Never infer a speedup from a Pipe trace."""

import argparse
import json
import math
import re
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

from contract import BIU_GROUPS, BIU_ROLES as ROLES, CHANNELS
from contract import load_profile, mapping, require, validate_metric
from contract import tracks as expected_tracks

MARKS = re.compile(r"P12B rank=(\d+) replay=(\d+) stage=(\w+) rc=(-?\d+) ns=(\d+)")


def only(paths):
    paths = list(paths)
    require(
        len(paths) == 1 and (paths[0].is_dir() or paths[0].stat().st_size),
        f"expected one nonempty artifact, got {paths}",
    )
    return paths[0]


# Only the two registered PipeTimeline binaries share this verified BIU layout.
# ProfTask.cpp WriteInstrChannelData and biu_timeline.h InstrProfHeadInfo.
BLOCK = 2 * 1024 * 1024
HEADER = struct.Struct("<HHI")
PIPES = {0: "SCALAR", 1: "VECTOR", 2: "CUBE", 3: "MTE1", 4: "MTE2", 5: "MTE3", 10: "FIXP"}


def registered_tool(digest):
    manifest = Path(__file__).resolve().parents[1] / "assets/version.json"
    version = json.loads(manifest.read_text())
    return digest in {version[a]["executable"] for a in ("x86_64", "aarch64")}


def require_pairs(counts, pairs, source):
    errors = []
    for marker, pipe in pairs.items():
        lanes = {pid for pid, _, name in counts if name == marker}
        if not lanes:
            errors.append(f"{marker} absent")
        for pid in sorted(lanes):
            issue = counts[pid, "SCALAR", marker]
            execution = counts[pid, pipe, marker]
            if issue != execution or not issue:
                errors.append(f"{pid} {marker} SCALAR={issue} {pipe}={execution}")
    require(not errors, f"{source} marker pairs: {errors}")


def biu_blocks(files):
    parts = {p.name: p for p in files}
    require(set(parts) == {f"timeline.bin.{i}" for i in range(len(files))}, "missing BIU part")
    for i in range(len(files)):
        path = parts[f"timeline.bin.{i}"]
        length = path.stat().st_size
        require(length and length % (BLOCK + HEADER.size) == 0, "truncated BIU block")
        with path.open("rb") as stream:
            for start in range(0, length, BLOCK + HEADER.size):
                stream.seek(start)
                core, role, size = HEADER.unpack(stream.read(HEADER.size))
                require(core < BIU_GROUPS and role < len(ROLES), "invalid BIU channel")
                pid = f"core{core}.{ROLES[role]}"
                require(size <= BLOCK and size % 4 == 0, f"{pid} invalid BIU validLen {size}")
                if size == 0:
                    continue
                payload = stream.read(size)
                require(len(payload) == size, f"{pid} truncated BIU payload")
                yield pid, payload


def raw_markers(payload, pid, pairs):
    if pairs:
        for _, info in struct.iter_unpack("<HH", payload):
            pipe = PIPES.get(info >> 12)
            marker = f"MarkStamp{info & 0xFFF}"
            if pipe and marker in pairs:
                yield pid, pipe, marker


# Scalar sequence emitted by the pinned instrprof_end.cpp before the drain interval.
END_MARKS = (0xd88, 0xd99, 0xdaa, 0xdbb, 0xdcc, 0xddd, 0xdee, 0xdff)
END_SOCS = {"Ascend950DT_9581", "Ascend950DT_9582"}


def raw_lanes(files, profile, soc):
    """Keep marker state per lane across interleaved BIU blocks and files."""
    raw = defaultdict(Counter)
    invalid = {}
    progress = defaultdict(int)
    pairs = profile.get("marker_pairs", {})
    for pid, payload in biu_blocks(files):
        if pid not in raw and payload.startswith(bytes(8)):
            invalid[pid] = "zero_biu_prefix"
        raw[pid].update(raw_markers(payload, pid, pairs))
        if soc in END_SOCS and progress[pid] < len(END_MARKS):
            pos = progress[pid]
            for _, info in struct.iter_unpack("<HH", payload):
                if info >= 0x1000:  # Only SCALAR markers count, not pipe state updates.
                    continue
                pos = pos + 1 if info == END_MARKS[pos] else int(info == END_MARKS[0])
                if pos == len(END_MARKS):
                    break
            progress[pid] = pos
    for pid, pos in progress.items():
        if pos != len(END_MARKS):
            invalid.setdefault(pid, "incomplete_biu_end")
    return raw, invalid


def check_biu(files, profile, soc=None):
    """Check headers and valid bytes before loading potentially bloated JSON."""
    raw, invalid = raw_lanes(files, profile, soc)
    seen = set(raw)
    require(
        seen == expected_tracks(profile), f"BIU channel mismatch: {seen ^ expected_tracks(profile)}"
    )
    for pid, reason in invalid.items():
        if reason == "zero_biu_prefix":
            raise ValueError(f"{pid} repeated zero BIU prefix in validLen")
        raise ValueError(f"{pid} {reason}")
    counts = Counter()
    for lane in raw.values():
        counts.update(lane)
    pairs = profile.get("marker_pairs", {})
    require_pairs(counts, pairs, "BIU")
    return counts


def summarize(events, profile, raw_counts=None):
    expected = expected_tracks(profile)
    tracks = Counter()
    pipes = Counter()
    primary = "CUBE" if "CUBE" in profile["pipes"] else profile["pipes"][0]
    activity = []
    marker_events = set()
    markers = Counter()
    start, end = math.inf, -math.inf
    for e in events:
        if e.get("ph") != "X":
            continue
        ts, dur = float(e["ts"]), float(e["dur"])
        require(
            math.isfinite(ts)
            and ts >= 0
            and math.isfinite(dur)
            and dur >= 0
            and math.isfinite(ts + dur),
            "invalid trace interval",
        )
        if dur == 0:
            continue
        if e.get("name", "").startswith("MarkStamp"):
            # Equal IDs across blocks and issue/execution tracks are expected.
            # Identical events on the same track cannot identify distinct boundaries.
            marker = (e["pid"], e["tid"], e["name"], ts, dur)
            require(marker not in marker_events, f"duplicate marker event on one track: {marker}")
            marker_events.add(marker)
            if e["name"] in profile.get("marker_pairs", {}):
                markers[e["pid"], e["tid"], e["name"]] += 1
        tracks[e["pid"]] += 1
        pipes[e["tid"]] += 1
        start, end = min(start, ts), max(end, ts + dur)
        if e["tid"] == primary and not e.get("name", "").startswith("MarkStamp"):
            activity.append((ts, ts + dur))
    require_pairs(markers, profile.get("marker_pairs", {}), "trace")
    if raw_counts is not None:
        require(
            markers == raw_counts,
            f"BIU/trace mismatch: missing {raw_counts - markers}, extra {markers - raw_counts}",
        )
    require(set(tracks) == expected, f"incomplete or unexpected tracks: {set(tracks) ^ expected}")
    require(set(profile["pipes"]) <= pipes.keys(), "missing expected pipes")
    # Count a gap only when no sampled activity interval covers it.
    right = -math.inf
    gap = 0
    for begin, finish in sorted(activity):
        if right != -math.inf:
            gap = max(gap, begin - right)
        right = max(right, finish)
    require(end > start, "empty trace span")
    require(activity, "no measured activity on primary pipe")
    return dict(
        span=end - start,
        **({"cube_gap": gap} if primary == "CUBE" else {"primary_gap": gap}),
        events=sum(tracks.values()),
        pipes=dict(pipes),
    )


# Contract of the verified v3 probe only. Never infer the expected count from
# observed markers: a truncated run could otherwise validate itself.
V3_LAUNCHES = range(1, 7)
V3_FINAL = 12


def v3_sequence(device_gate):
    if device_gate:
        yield (1, "create_control")
        yield (1, "create_gate")
    yield (0, "armed")
    yield (1, "instr_begin")
    yield (1, "instr_ready")
    if device_gate:
        yield (1, "gate_wait")
    yield (1, "instr_submitted")
    if device_gate:
        yield (1, "gate_release")
        yield (1, "gate_signal")
    for stage in ("sync_ms", "sync_result", "restore_begin", "restore_end"):
        yield (0, stage)
    for n in range(1, V3_FINAL + 1):
        yield (n, "enter")
        if n in V3_LAUNCHES:
            for stage in ("restore_begin", "restore_end", "barrier_begin", "host_ready",
                          "launch_return", "sync_ms", "sync_result"):
                yield (n, stage)
        yield (n, "replay_return")
    for stage in ("restore_begin", "restore_end", "final_ready"):
        yield (V3_FINAL, stage)
    if device_gate:
        yield (1, "destroy_gate")
        yield (1, "destroy_control")


def stages(log, cards, device_gate=False):
    table = defaultdict(dict)
    for r, n, stage, rc, ns in MARKS.findall(log):
        r, n, rc = int(r), int(n), int(rc)
        require(0 <= r < cards, "unexpected rank")
        require(rc == (10000 if stage == "sync_ms" else 0), f"{stage} rank {r} returned {rc}")
        key = (n, stage)
        require(r not in table[key], f"duplicate marker {r} {key}")
        table[key][r] = int(ns)
    sequence = list(v3_sequence(device_gate))
    keys = set(sequence)
    require(set(table) == keys, f"capture sequence changed: {set(table) ^ keys}")
    for key, values in table.items():
        require(len(values) == cards, f"incomplete rank coverage for {key}")
    for n, before, after in [
        (1, "instr_begin", "instr_ready"),
        (V3_FINAL, "restore_end", "final_ready"),
        *((n, "barrier_begin", "host_ready") for n in V3_LAUNCHES),
    ]:
        require(max(table[n, before].values()) <= min(table[n, after].values()), "early release")
    if device_gate:
        require(
            max(table[1, "instr_submitted"].values()) <= min(table[1, "gate_release"].values()),
            "device gate released before all submissions",
        )
    for rank in range(cards):
        for before, after in zip(sequence, sequence[1:]):
            require(table[before][rank] <= table[after][rank],
                    f"rank {rank} marker order: {after} precedes {before}")
    return table


def check_precision(data, rank, devices, binary, profile, reference=None):
    if reference is None:
        require(data["passed"] is True, f"rank {rank} precision failed")
    require(
        data["rank"] == rank
        and data["case"] == profile["case"]
        and data["devices"] == devices
        and data["program_artifact"]["sha256"] == binary,
        f"rank {rank} report identity mismatch",
    )
    (check,) = data["checks"]
    require(check["execution"] == "eager" and check["repeat"] == 0, "expected one eager call")
    if reference is not None:
        changed = [key for key, value in reference.items() if check.get(key) != value]
        detail = f" (changed stable fields {', '.join(changed)})" if changed else ""
        require(data["passed"] is True, f"rank {rank} precision failed{detail}")
        require(not changed, f"rank {rank} input identity or output changed{detail}")
    for record, fields in [(data, "report_fields"), (check, "check_fields")]:
        for k, expected in profile[fields].items():
            require(
                type(record[k]) is type(expected) and record[k] == expected,
                f"rank {rank} failed {k}",
            )
    stable = {key: check[key] for key in profile["stable_fields"]}
    require(all(v is not None for v in stable.values()), "missing input identity")
    return stable


def assess(rows, submissions):
    """Compare relative spreads only, never merge rank-local device clocks."""
    first = min(submissions.values())
    for row in rows:
        row["submit_offset_us"] = (submissions[row["rank"]] - first) / 1000
    spans = [r["span"] for r in rows]
    offsets = [r["submit_offset_us"] for r in rows]
    # This pinned profiler writes trace-event ts/dur in us. The display unit
    # is not a clock origin and the sum is a diagnostic, not an end timestamp.
    residuals = [r["span"] + r["submit_offset_us"] for r in rows]
    spread = max(spans) - min(spans)
    residual = max(residuals) - min(residuals)
    late = max(rows, key=lambda r: r["submit_offset_us"])
    long_gap = any(r.get("cube_gap", r.get("primary_gap", 0)) > r["span"] / 2 for r in rows)
    # Conservative triage for this fixture, not a performance selection rule.
    if (
        max(offsets) > min(spans)
        and spread > min(spans)
        and residual < min(spans)
        and late["span"] == min(spans)
        and long_gap
    ):
        finding = "submission_skew_suspected"
    elif long_gap or spread > min(spans):
        finding = "unexplained_dispersion"
    else:
        finding = "needs_independent_control"
    return dict(
        finding=finding,
        latest_submit_rank=late["rank"],
        span_ratio=max(spans) / min(spans),
        span_spread_us=spread,
        residual_spread_us=residual,
        quantitative_use="unverified",
    )


def reports(folder, profile, binary, devices, native=None):
    cards = profile["cards"]
    files = [p for p in folder.rglob("rank*.json") if re.fullmatch(r"rank\d+\.json", p.name)]
    require(
        sorted(p.name for p in files) == sorted(f"rank{i}.json" for i in range(cards)),
        f"{folder.name} requires {cards} rank reports",
    )
    by_name = {p.name: p for p in files}
    return [
        check_precision(
            json.loads(by_name[f"rank{rank}.json"].read_text()), rank, devices, binary, profile,
            None if native is None else native[rank],
        )
        for rank in range(cards)
    ]


def biu_losses(log):
    # HAL stop code 2326 is authoritative even if msopprof omitted its warning.
    return [dict(device=int(d), channel=int(c)) for d, c in re.findall(
        r"PIPE_BIU stop dev=(\d+) ch=(\d+) rc=2326\b", log
    )]


def check_channels(log, devices, channels):
    expected = Counter(
        (phase, dev, ch, 0) for dev in devices for ch in channels for phase in ("start", "stop")
    )
    observed = Counter(
        (phase, int(dev), int(ch), int(rc))
        for phase, dev, ch, rc in re.findall(
            r"PIPE_BIU (start|stop) dev=(\d+) ch=(\d+) rc=(-?\d+)", log
        )
    )
    require(observed == expected, "BIU selection mismatch or driver error")
    # A zero return on older drivers does not exclude overflow (HAL < 0x07241a).
    configs = Counter(
        (int(dev), int(ch), int(size), int(flag))
        for dev, ch, size, flag in re.findall(
            r"PIPE_BIU config dev=(\d+) ch=(\d+) bytes=(\d+) loss=(-?\d+)", log
        )
    )
    v2 = Counter((d, c, 17, 1) for d in devices for c in channels)
    return "v2_no_loss_reported" if configs == v2 else "unknown"


def check_kernel(directory, profile, device):
    info = only(directory.rglob("op_basic_info.txt")).read_text().splitlines()
    fields = {
        "Op Name": profile["op_name"],
        "Is MC2": str(profile["is_mc2"]),
        "Device Id": str(device),
        "Block Dim": str(profile["block_dim"]),
    }
    for k, v in fields.items():
        require(
            [line for line in info if line.startswith(k + "=")] == [k + "=" + v],
            f"unexpected {k} on device {device}",
        )
    chips = [line.split("=", 1)[1] for line in info if line.startswith("Run Soc Version=")]
    require(len(chips) <= 1, "ambiguous device type")
    return chips[0] if chips else None


def check_completion(log, binary):
    require(re.fullmatch("[a-f0-9]{64}", binary), "invalid binary digest")
    require(
        "Profiling data parse finished" in log and "Op profiling finish" in log,
        "missing profiler completion",
    )
    require(
        not re.search(r"Kernel run on device .* time failed|EE1002|aicore timeout", log, re.I),
        "runtime failure in log",
    )


def instruction_summary(events, directory, pipe_filter, portable):
    """Require instruction evidence on each sampled track, even for filtered runs."""
    base = None
    if not portable:
        addr = only(directory.rglob("pc_start_addr.txt")).read_text().strip()
        require(re.fullmatch(r"0[xX][0-9a-fA-F]+", addr), "invalid instruction PC base")
        base = int(addr, 16)
    selected = set(pipe_filter.split("|")) if pipe_filter else None
    pcs = set()
    names = Counter()
    by_track = Counter()
    with_code = 0
    for event in events:
        if event.get("ph") != "X" or float(event["dur"]) <= 0:
            continue
        pipe = event["tid"]
        name = event.get("name")
        args = event.get("args")
        require(isinstance(name, str) and name.strip() and name.upper() != pipe.upper()
                and not name.startswith("MarkStamp"), "missing instruction mnemonic")
        require(not selected or pipe.lower() in selected, "instruction outside pipe filter")
        pc = args.get("pc_addr") if isinstance(args, dict) else None
        require(isinstance(pc, str) and re.fullmatch(r"0[xX][0-9a-fA-F]+", pc)
                and int(pc, 16) > 0 and (base is None or int(pc, 16) >= base),
                "missing or invalid instruction PC")
        pcs.add(int(pc, 16))
        names[name] += 1
        by_track[event["pid"]] += 1
        if isinstance(args.get("code"), str) and args["code"].strip():
            with_code += 1
    require(pcs, "no instruction events")
    return dict(pc_base=hex(base) if base is not None else None, unique_pcs=len(pcs),
                by_instruction=dict(names), by_track=dict(by_track), with_source=with_code)


def audit(root, log, binary, profile, portable=False, allocation=None):
    check_completion(log, binary)
    require(
        not biu_losses(log) and not re.search(r"InstrProf channel .*has data loss", log, re.I),
        "reported InstrProf data loss",
    )
    cards = profile["cards"]
    # A missing receipt denotes a legacy aligned capture. Never infer original
    # mode from missing markers: that would approve a broken aligned capture.
    receipt = root / "capture.json"
    meta = json.loads(receipt.read_text()) if receipt.exists() else {"mode": "aligned"}
    mode = meta["mode"]
    metric = meta.get("metric", "PipeTimeline")
    pipe_filter = meta.get("instr_timeline_pipe")
    validate_metric(profile, metric, pipe_filter)
    instruction = metric == "InstrTimeline"
    if instruction or "metric" in meta:
        cmd = meta.get("profiled", [])
        require("--aic-metrics=" + metric in cmd, "capture metric mismatch")
        filters = [v for v in cmd if v.startswith("--instr-timeline-pipe=")]
        require(filters == (["--instr-timeline-pipe=" + pipe_filter] if pipe_filter else []),
                "capture pipe filter mismatch")
    biu = not instruction and not portable and registered_tool(meta.get("tool_sha256"))
    require(mode in ("original", "aligned", "device"), "unknown capture mode")
    if mode == "original":
        require("P12B rank=" not in log, "unexpected alignment markers in original capture")
    table = stages(log, cards, mode == "device") if mode != "original" else None
    rows = []
    devices = json.loads(only((root / "native").rglob("rank0.json")).read_text())["devices"]
    ids = mapping(devices, cards)
    reporting = "unknown"
    if meta.get("biu_monitor") and not portable:
        require(mode == "device" and biu and "biu_channels" not in profile,
                "unexpected BIU monitor")
        reporting = check_channels(log, ids, CHANNELS)
    if "biu_channels" in profile:
        require(mode == "device" and biu, "BIU selection requires registered raw capture")
        reporting = check_channels(log, ids, profile["biu_channels"])
    if "devices" in meta:
        require(ids == mapping(meta["devices"], cards), "reports differ from recorded allocation")
    if allocation is not None:
        require(ids == mapping(allocation, cards), "reports differ from allocation")
    native = reports(root / "native", profile, binary, devices)
    reports(root / "precision", profile, binary, devices, native)
    run = root if portable else only((root / "pipe").glob("OPPROF_*"))
    require(
        {p.name for p in run.glob("device*") if p.is_dir()} == {f"device{i}" for i in ids},
        "wrong device directories",
    )
    for rank in range(cards):
        device = ids[rank]
        raw_counts = None
        directory = run / f"device{device}"
        if not portable:
            # Use device metadata, not an operator-specific directory name.
            dump = only(directory.rglob("op_basic_info.txt")).parent
            require(
                dump.name == "dump"
                and dump.parent.parent.parent == directory
                and dump.parent.name.isdigit(),
                "unexpected kernel launch directory",
            )
            directory = dump.parent
            raw = list(directory.rglob("timeline.bin.*"))
            require(raw and all(p.stat().st_size for p in raw), "missing raw timeline")
        soc = check_kernel(directory, profile, device)
        if biu:
            try:
                raw_counts = check_biu(raw, profile, soc)
            except (ValueError, struct.error) as error:
                raise ValueError(f"rank {rank} device {device}: {error}") from error
        visual = only(directory.rglob("visualize_data.bin"))
        trace = only(directory.rglob("trace.json"))
        require(
            directory.resolve() in trace.resolve().parents
            and root.resolve() in directory.resolve().parents,
            "trace outside capture",
        )
        try:
            events = json.loads(trace.read_text())["traceEvents"]
            row = summarize(events, profile, raw_counts)
            if instruction:
                row["instructions"] = instruction_summary(events, directory, pipe_filter, portable)
        except ValueError as error:
            raise ValueError(f"rank {rank} device {device}: {error}") from error
        row.update(
            rank=rank,
            device=device,
            stable=native[rank],
            biu_end_checked=biu and soc in END_SOCS,
            trace=str(trace.relative_to(root)),
            visualization=str(visual.relative_to(root)),
            host_callback_us=None
            if table is None
            else (table[1, "instr_submitted"][rank] - table[1, "instr_ready"][rank]) / 1000,
        )
        rows.append(row)

    if table is None:
        for row in rows:
            row["submit_offset_us"] = None
        return dict(
            mode=mode, metric=metric, instr_timeline_pipe=pipe_filter,
            case=profile["case"],
            profile=profile,
            binary=binary,
            ranks=rows,
            raw_checked=biu,
            finding="submission_timing_unavailable",
            submit_skew_us=None,
            latest_submit_rank=None,
            quantitative_use="unverified",
        )

    def skew(n, stage):
        ts = table[n, stage].values()
        return (max(ts) - min(ts)) / 1000

    if mode == "device":
        # The kernel is gated after enqueue. Submission offsets are not start offsets.
        first = min(table[1, "instr_submitted"].values())
        for row in rows:
            row["submit_offset_us"] = (table[1, "instr_submitted"][row["rank"]] - first) / 1000
        spans = [r["span"] for r in rows]
        spread = max(spans) - min(spans)
        long_gap = any(r.get("cube_gap", r.get("primary_gap", 0)) > r["span"] / 2 for r in rows)
        # An API timing excursion is a diagnostic, never a corrected kernel time.
        finding = "needs_independent_control"
        if max(skew(1, "gate_release"), skew(1, "gate_signal")) >= min(spans):
            finding = "gate_timing_suspected"
        elif long_gap or spread > min(spans):
            finding = "unexplained_dispersion"
        timing = dict(
            gate_release_skew_us=skew(1, "gate_release"),
            gate_signal_skew_us=skew(1, "gate_signal"),
            latest_submit_rank=max(rows, key=lambda r: r["submit_offset_us"])["rank"],
            span_ratio=max(spans) / min(spans),
            span_spread_us=spread,
            finding=finding,
            quantitative_use="unverified",
        )
    else:
        timing = assess(rows, table[1, "instr_submitted"])
    return dict(
        mode=mode, metric=metric, instr_timeline_pipe=pipe_filter,
        case=profile["case"],
        profile=profile,
        binary=binary,
        ranks=rows,
        raw_checked=biu,
        biu_loss_reporting=reporting,
        instr_ready_skew_us=skew(1, "instr_ready"),
        submit_skew_us=skew(1, "instr_submitted"),
        replay_arrival_skew_us=skew(1, "barrier_begin"),
        replay_ready_skew_us=skew(1, "host_ready"),
        restore_skew_us=skew(V3_FINAL, "restore_end"),
        final_skew_us=skew(V3_FINAL, "final_ready"),
        **timing,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument(
        "--portable", action="store_true", help="flat unpacked archive without raw dump"
    )
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                audit(
                    args.root,
                    args.log.read_text(errors="replace"),
                    args.binary,
                    load_profile(args.profile or args.root / "profile.json"),
                    args.portable,
                ),
                indent=2,
            )
        )
    except (OSError, KeyError, TypeError, ValueError) as error:
        sys.exit(f"incomplete capture: {error}")
