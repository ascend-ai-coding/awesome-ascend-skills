# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Launch one native control and one profiled call in an existing allocation."""

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import audit
import coverage_plan
from build import build, digest, locate, reuse, tool_env, version_of
from contract import BIU_FIRST, BIU_GROUPS, BIU_ROLES, load_profile, mapping, require, validate_metric


def commands(args, profile, output):
    native = [sys.executable, "-u"]
    worker = ["bash", "worker.sh"] if args.mode != "original" else native
    if args.launcher == "torchrun":
        launcher = [
            "torchrun",
            "--standalone",
            f"--nproc-per-node={profile['cards']}",
            "--no-python",
        ]
        native = launcher + native
        worker = launcher + worker
    require(
        args.worker[:1] == ["--"] and "{output}" in args.worker and "{binary}" in args.worker,
        "provide Python arguments after -- with separate {output} and {binary} tokens",
    )

    # Reject interpreter options before running even the unprofiled control.
    entry = args.worker[1]
    if entry == "-m":
        require(all(part.isidentifier() for part in args.worker[2].split(".")), "invalid worker module")
    else:
        require(Path(entry).is_absolute() and Path(entry).is_file(), "expected an absolute worker script")

    def arguments(folder):
        tokens = {"{output}": str(output / folder), "{binary}": args.binary}
        return [tokens.get(t, t) for t in args.worker[1:]]

    metric = getattr(args, "metric", "PipeTimeline")
    pipe_filter = getattr(args, "instr_timeline_pipe", None)
    validate_metric(profile, metric, pipe_filter)
    profiler = [
        "msopprof",
        "--aic-metrics=" + metric,
        "--kernel-name=" + profile["kernel_filter"],
        "--replay-mode=kernel",
        "--warm-up=0",
        "--launch-count=1",
        "--kill=false",
        "--output=" + str(output / "pipe"),
    ]
    if pipe_filter:
        profiler.append("--instr-timeline-pipe=" + pipe_filter)
    return native + arguments("native"), profiler + worker + arguments("precision")


def wait_status(child, seconds):
    if not sys.platform.startswith("linux"):
        return child.wait(timeout=seconds)
    # Keep the session leader waitable until group cleanup is complete. Even
    # after a nonzero exit its PID cannot be recycled into an unrelated group.
    deadline = time.monotonic() + seconds
    flags = os.WEXITED | os.WNOHANG | os.WNOWAIT
    while True:
        status = os.waitid(os.P_PID, child.pid, flags)
        if status is not None:
            return status.si_status if status.si_code == os.CLD_EXITED else -status.si_status
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(child.args, seconds)
        time.sleep(min(remaining, 0.05))


def active_group(pgid):
    # Orphaned workers can remain zombies until reaped by their new parent.
    # Only live members can still hold device resources.
    live = []
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = path.read_bytes().rsplit(b") ", 1)[1].split()
        except (FileNotFoundError, ProcessLookupError):
            continue
        if int(fields[2]) == pgid and fields[0] not in (b"Z", b"X"):
            live.append(path.parent.name)
    return live


def stop_group(child):
    try:
        os.killpg(child.pid, signal.SIGTERM)
        time.sleep(1)
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    except PermissionError:
        if sys.platform == "darwin" and child.poll() is not None:
            return
        raise
    if sys.platform.startswith("linux"):
        deadline = time.monotonic() + 2
        while live := active_group(child.pid):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"workers still active in group {child.pid}: {live}")
            time.sleep(0.05)


def run(cmd, cwd, env, seconds, log):
    with log.open("xb") as stream:
        with subprocess.Popen(
            cmd, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True
        ) as child:
            try:
                code = wait_status(child, seconds)
                if code:
                    raise subprocess.CalledProcessError(code, cmd)
            except BaseException as error:
                try:
                    stop_group(child)
                except OSError as cleanup:
                    error.cleanup_error = str(cleanup)
                raise


def diagnostics(log):
    """Retain rank-level evidence even when msopprof hides a torchrun failure."""
    last, failed, exits = {}, {}, {}
    for rank, n, stage, rc, ns in audit.MARKS.findall(log):
        marker = dict(replay=int(n), stage=stage, rc=int(rc), ns=int(ns))
        last[rank] = marker
        if stage != "sync_ms" and marker["rc"]:
            failed.setdefault(rank, marker)
    for code, rank in re.findall(r"failed \(exitcode:\s*(-?\d+)\)\s+local_rank:\s*(\d+)", log):
        exits[rank] = int(code)
    for rank, code in re.findall(
        r"rank\s*:\s*\d+\s*\(local_rank:\s*(\d+)\)\s*exitcode\s*:\s*(-?\d+)", log
    ):
        exits[rank] = int(code)
    progress = re.search(r"P12_PROGRESS rank=-?\d+ op=\w+ errno=\d+ path=.*", log)
    device = re.search(
        r"^.*?(?:\bAI[ _-]?C(?:ore)?[ _-]+(?:error|exception|timeout)\b|\bEE1002\b|"
        r"Kernel run on device .* time failed|(?:error|ret|rc|code)\W+507015\b).*$", log, re.I | re.M
    )
    return dict(
        last_marker=last, failed_marker=failed, worker_exits=exits,
        progress_error=progress[0] if progress else None,
        device_error=device[0][:512] if device else None,
    )


def failure_reason(info):
    if info["progress_error"]:
        return "host.progress failure: " + info["progress_error"]
    if info["device_error"]:
        return "device error: " + info["device_error"]
    if info["failed_marker"]:
        rank, marker = next(iter(info["failed_marker"].items()))
        return (f"rank {rank} replay {marker['replay']} stage {marker['stage']} "
                f"returned {marker['rc']}")
    for rank, code in info["worker_exits"].items():
        if code:
            hint = " (check host.progress path and permissions)" if code == 88 else ""
            return f"worker rank {rank} exited {code}{hint}"
    return None


def capture(args, scoped=False):
    require(
        not args.reuse_build or args.mode != "original", "--reuse-build requires an adapted mode"
    )
    profile = load_profile(args.profile)
    channels = profile.get("biu_channels")
    if channels:
        require(args.mode == "device", "BIU selection requires device gate")
    devices = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    mapping(devices, profile["cards"])
    require(args.native_timeout > 0 and args.profile_timeout > 0, "invalid timeout")
    require(digest(args.artifact) == args.binary, "offline binary mismatch")
    out = args.out.resolve()
    native, profiled = commands(args, profile, out)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    (out / "profile.json").write_text(json.dumps(profile, indent=2))
    (out / "identity.txt").write_text(f"{devices} {args.binary}\n")
    for file in args.record:
        with (out / file.name).open("xb") as dst:
            dst.write(file.read_bytes())
    receipt = dict(
        mode=args.mode,
        metric=getattr(args, "metric", "PipeTimeline"),
        instr_timeline_pipe=getattr(args, "instr_timeline_pipe", None),
        devices=devices,
        phase="prepare",
        native=native,
        profiled=profiled,
        native_timeout=args.native_timeout,
        profile_timeout=args.profile_timeout,
    )

    def save(phase):
        receipt["phase"] = phase
        (out / "capture.json").write_text(json.dumps(receipt, indent=2))

    save("prepare")
    try:
        exe = locate(args.extracted)
        profiled[0] = str(exe)
        if args.extracted:
            shutil.copyfile(args.extracted / "package.json", out / "package.json")
        if args.mode != "original":
            if args.reuse_build:
                reuse(
                    args.reuse_build,
                    out / "build",
                    profile["cards"],
                    args.extracted,
                    device_gate=args.mode == "device",
                )
            elif args.mode == "device":
                build(out / "build", profile["cards"], args.extracted, device_gate=True)
            else:
                build(out / "build", profile["cards"], args.extracted)
            for name in ("worker.sh", "probe.so"):
                shutil.copyfile(out / "build" / name, out / name)
        selector = out / "build" / "channels.so"
        # Observe all registered channels without narrowing an unfiltered device capture.
        if (not channels and args.mode == "device" and receipt["metric"] == "PipeTimeline"
                and selector.is_file() and profile["samples"] == BIU_GROUPS
                and set(profile["roles"]) == set(BIU_ROLES)):
            channels = coverage_plan.selection(profile)
            receipt["biu_monitor"] = True
        if channels:
            require(selector.is_file(), "rebuild adapter with BIU selector")
            shutil.copyfile(selector, out / "channels.so")
        receipt.update(tool=str(exe), version=version_of(exe), tool_sha256=digest(exe))
        env = os.environ.copy()
        for key in (
            "PIPE_CAPTURE_ARM", "PIPE_CAPTURE_CARDS", "PIPE_CAPTURE_PROGRESS", "PIPE_CAPTURE_PYTHON",
            "PIPE_EXPECT_INJECTION", "PIPE_EXPECT_PYTHON", "PIPE_BIU_MASK",
        ):
            env.pop(key, None)
        require(
            not any(
                x in env.get("LD_PRELOAD", "") for x in ("probe.so", "channels.so", "libmsopprof_injection.so")
            ),
            "start with a clean profiler environment",
        )
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(Path.cwd()), env.get("PYTHONPATH")]))
        save("native")
        run(native, Path.cwd(), env, args.native_timeout, out / "native.log")
        audit.reports(out / "native", profile, args.binary, devices)
        require(digest(args.artifact) == args.binary, "artifact changed during control")
        env = tool_env(exe, env)
        if args.mode != "original":
            (out / "host.progress").write_bytes(bytes(4 * 64 * profile["cards"]))
            env.update(
                PIPE_CAPTURE_ARM="1",
                PIPE_CAPTURE_CARDS=str(profile["cards"]),
                PIPE_CAPTURE_PROGRESS=str(out / "host.progress"),
                PIPE_EXPECT_PYTHON=sys.executable,
                PATH=os.pathsep.join([str(Path(sys.executable).parent), env["PATH"]]),
                PIPE_EXPECT_INJECTION=str(exe.parents[1] / "lib64/libmsopprof_injection.so"),
            )
        if channels:
            env["PIPE_BIU_MASK"] = str(sum(1 << (c - BIU_FIRST) for c in channels))
        save("profile")
        run(profiled, out, env, args.profile_timeout, out / "console.log")
        log = (out / "console.log").read_text(errors="replace")
        reason = failure_reason(diagnostics(log))
        if reason:
            raise ValueError(reason)
        save("audit")
        require(digest(args.artifact) == args.binary, "artifact changed during capture")
        if scoped:
            # Per-channel audit runs in the caller. Never publish a strict index for it.
            return
        result = audit.audit(
            out,
            log,
            args.binary,
            profile,
            allocation=devices,
        )
    except Exception as error:
        code = getattr(error, "returncode", None)
        phase = receipt["phase"]
        path = out / ("native.log" if phase == "native" else "console.log")
        log = path.read_text(errors="replace") if path.exists() else ""
        info = diagnostics(log)
        failure = dict(
            phase=phase,
            error=failure_reason(info) or str(error),
            outer_error=str(error),
            biu_losses=audit.biu_losses(log),
            returncode=code,
            timeout_possible=code in (124, 137) or isinstance(error, subprocess.TimeoutExpired),
            **info,
            reports={
                k: sorted(p.name for p in (out / k).rglob("rank*.json"))
                for k in ("native", "precision")
            },
        )
        if getattr(error, "cleanup_error", None):
            failure["cleanup_error"] = error.cleanup_error
        (out / "failure.json").write_text(json.dumps(failure, indent=2))
        raise
    temp = out / "index.tmp"
    temp.write_text(json.dumps(result, indent=2, allow_nan=False))
    temp.rename(out / "index.json")
    save("complete")
    print(out / "index.json")


def capture_scoped(args):
    require(getattr(args, "metric", "PipeTimeline") == "PipeTimeline",
            "--scope requires PipeTimeline")
    require(args.mode == "device" and args.retries >= 0, "invalid scoped capture options")
    profile = load_profile(args.profile)
    coverage_plan.units(profile, args.scope)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    profile["biu_channels"] = coverage_plan.selection(profile)
    path = args.out / "request.json"
    coverage_plan.write(path, profile)
    roots = []
    for i in range(args.retries + 1):
        root = args.out / f"capture-{i}"
        capture(argparse.Namespace(**dict(vars(args), profile=path, out=root)), scoped=True)
        roots.append(root)
        view = args.out / f"view-{i}"
        report = coverage_plan.plan(roots, view, args.binary, args.scope)
        if report["complete"]:
            return
        counts = report["attempts"][-1]["counts"]
        if counts.get("unknown") and not counts.get("usable"):
            break  # Repeating on a driver without loss reporting cannot establish trust.
        path = view / "retry.json"
    raise SystemExit(2)


def main(adapter=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("profile", "out", "artifact"):
        parser.add_argument("--" + name, type=Path, required=True)
    if adapter is None:
        parser.add_argument("--mode", choices=("original", "aligned", "device"), default="original")
        parser.add_argument(
            "--reuse-build", type=Path, help="reuse a verified matching adapter build"
        )
    parser.add_argument("--extracted", type=Path, help="verified output directory of extract.py")
    parser.add_argument("--binary", required=True)
    parser.add_argument("--record", type=Path, action="append", default=[])
    parser.add_argument("--native-timeout", type=int, default=100)
    parser.add_argument("--profile-timeout", type=int, required=True)
    parser.add_argument("--metric", choices=("PipeTimeline", "InstrTimeline"),
                        default="PipeTimeline", help="one metric per capture")
    parser.add_argument("--instr-timeline-pipe", type=str.lower,
                        help="InstrTimeline only, e.g. 'mte1|vector'")
    parser.add_argument("--scope", choices=coverage_plan.SCOPES)
    parser.add_argument("--retries", type=int, default=0, help="extra scoped captures")
    parser.add_argument("--launcher", choices=("python", "torchrun"), default="python")
    parser.add_argument("worker", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if adapter is not None:
        receipt = json.loads((adapter / "build.json").read_text())
        args.mode = "device" if receipt.get("device_gate") else "aligned"
        args.reuse_build = adapter
        if args.extracted is None and "extracted" in receipt:
            args.extracted = Path(receipt["extracted"])
    if args.scope:
        capture_scoped(args)
    else:
        require(args.retries == 0, "--retries requires --scope")
        capture(args)


if __name__ == "__main__":
    main()
