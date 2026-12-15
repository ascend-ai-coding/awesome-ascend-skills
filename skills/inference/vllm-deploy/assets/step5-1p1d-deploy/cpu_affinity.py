#!/usr/bin/env python3
"""Two-phase CPU affinity wrapper for Step5 P/D roles.

Phase 1 (startup)
    - launch the real command; the API server/EngineCore inherit the full mask
    - as soon as EngineCore appears, set its whole process to --phase1-core
      (must include the NPU-NUMA CPUs, e.g. 96-383) so that the workers spawned
      afterwards still pass vllm-ascend's `npu_affinity ∩ allowed_cpus` check
      and get their 16-core slices.

Phase 2 (after workers are bound)
    - wait until N worker processes exist and each has a narrow (<64 CPU) mask
    - then pin:
        API server / DPCoordinator threads   -> --api
        EngineCore python threads (incl main)-> --core
        EngineCore mc-cpy-* threads          -> --mc
        EngineCore ascend-wk-*/hccl*         -> untouched
    - keep applying to newly created threads.

Modes:
    cpu_affinity.py --api ... --core ... --mc ... -- <command...>
    cpu_affinity.py --api ... --core ... --mc ... --once   # apply phase 2 now
"""

import argparse
import os
import signal
import sys
import time

DEFAULT_PHASE1 = "96-383"
DEFAULT_DEVICE = "288-383"
DEVICE_PREFIXES = ("ascend-wk", "hccp", "do_poll", "drv_event_proc", "urma_bond", "adx_data_dump")
DEFAULT_WORKERS = 8


def parse_cpus(text):
    cpus = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.update(range(int(lo), int(hi) + 1))
        else:
            cpus.add(int(part))
    if not cpus:
        raise SystemExit(f"empty cpu set: {text!r}")
    return cpus


def read_comm(pid):
    try:
        with open(f"/proc/{pid}/comm") as fh:
            return fh.read().strip()
    except OSError:
        return ""


def read_cmdline(pid):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as fh:
            return fh.read().replace(b"\0", b" ").decode("utf-8", "replace")
    except OSError:
        return ""


def read_affinity(path):
    try:
        with open(path) as fh:
            for line in fh:
                if line.startswith("Cpus_allowed_list:"):
                    return parse_cpus(line.split(":", 1)[1])
    except OSError:
        return None
    return None


def set_affinity(tid, cpus):
    try:
        os.sched_setaffinity(tid, cpus)
        return True
    except (OSError, ProcessLookupError):
        return False


def pids():
    for name in os.listdir("/proc"):
        if name.isdigit():
            yield int(name)


def is_zombie(pid):
    try:
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().rsplit(")", 1)[1].split()[0] == "Z"
    except (OSError, IndexError):
        return True


def role_of(comm):
    # /proc/<pid>/comm is truncated to 15 chars by the kernel.
    if comm.startswith("VLLM::Engine"):
        return "engine"
    if comm.startswith("VLLM::APIServer"):
        return "api"
    if comm.startswith("VLLM::DPCoord"):
        return "coord"
    return None


def is_entry(pid, comm):
    return comm.startswith("VLLM::APIServer") or "vllm.entrypoints" in read_cmdline(pid)


def workers():
    out = []
    for pid in pids():
        if is_zombie(pid):
            continue
        comm = read_comm(pid)
        if comm.startswith("VLLM::Worker"):
            aff = read_affinity(f"/proc/{pid}/status")
            out.append((pid, aff or set()))
    return out


def pin_threads(pid, api, core, mc, device, applied, log, tag):
    touched = 0
    try:
        tasks = [int(t) for t in os.listdir(f"/proc/{pid}/task")]
    except OSError:
        return 0
    for tid in tasks:
        key = (pid, tid)
        try:
            with open(f"/proc/{pid}/task/{tid}/comm") as fh:
                tcomm = fh.read().strip()
        except OSError:
            continue
        if tag == "engine":
            if tcomm.startswith("mc-cpy"):
                target = mc
            elif tcomm.startswith(DEVICE_PREFIXES):
                # device/runtime threads: keep them on the NPU-side NUMA
                target = device
            elif tid == pid or tcomm == "python" or tcomm.startswith("VLLM::Engine"):
                target = core
            else:
                # CANN/HCCL threads stay where the runtime put them.
                continue
        else:
            target = api
        if applied.get(key) == target:
            continue
        current = read_affinity(f"/proc/{pid}/task/{tid}/status")
        if current == target:
            applied[key] = target
            continue
        if set_affinity(tid, target):
            applied[key] = target
            touched += 1
    if touched:
        log(f"phase2 pinned {read_comm(pid)} pid={pid} threads={touched}")
    return touched


def apply_phase2(api, core, mc, device, applied, log, only_pid=None):
    total = 0
    for pid in pids():
        if only_pid is not None and pid != only_pid:
            continue
        if is_zombie(pid):
            continue
        comm = read_comm(pid)
        role = role_of(comm)
        if role:
            total += pin_threads(pid, api, core, mc, device, applied, log, role)
        elif is_entry(pid, comm):
            total += pin_threads(pid, api, core, mc, device, applied, log, "api")
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", required=True)
    ap.add_argument("--core", required=True)
    ap.add_argument("--mc", required=True)
    ap.add_argument("--phase1-core", default=DEFAULT_PHASE1)
    ap.add_argument("--device-cpus", default=DEFAULT_DEVICE)
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    api = parse_cpus(args.api)
    core = parse_cpus(args.core)
    mc = parse_cpus(args.mc)
    phase1 = parse_cpus(args.phase1_core)
    device = parse_cpus(args.device_cpus)

    def log(msg):
        if not args.quiet:
            print(f"[cpu_affinity] {msg}", file=sys.stderr, flush=True)

    applied = {}
    if args.once:
        total = apply_phase2(api, core, mc, device, applied, log)
        log(f"one-shot phase2 done, threads pinned={total}")
        return 0

    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        ap.error("missing command (use -- <cmd...>)")

    child = os.fork()
    if child == 0:
        os.execvp(command[0], command)

    log(
        f"watcher start pid={child} phase1={args.phase1_core} api={args.api} core={args.core} mc={args.mc} device={args.device_cpus} workers={args.workers}"
    )

    def forward(signum, _frame):
        try:
            os.kill(child, signum)
        except ProcessLookupError:
            pass

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, forward)

    phase1_done = False
    narrow_streak = 0
    phase2_done = False
    while True:
        done, status = os.waitpid(child, os.WNOHANG)
        if done == child:
            log(f"child {child} exited status={status}")
            code = os.waitstatus_to_exitcode(status) if hasattr(os, "waitstatus_to_exitcode") else 0
            return code if code >= 0 else 128 - code
        try:
            if not phase1_done:
                for pid in pids():
                    if is_zombie(pid):
                        continue
                    if role_of(read_comm(pid)) == "engine":
                        if set_affinity(pid, phase1):
                            for tid in os.listdir(f"/proc/{pid}/task"):
                                set_affinity(int(tid), phase1)
                            log(f"phase1 engine pid={pid} -> {args.phase1_core}")
                        phase1_done = True
                        break

            if phase1_done and not phase2_done:
                ws = workers()
                narrow = [w for w in ws if 0 < len(w[1]) < 64]
                if len(narrow) >= args.workers:
                    narrow_streak += 1
                else:
                    narrow_streak = 0
                if narrow_streak >= 3:
                    total = apply_phase2(api, core, mc, device, applied, log)
                    phase2_done = True
                    log(f"phase2 engaged (workers={len(narrow)}, threads={total})")

            if phase2_done:
                apply_phase2(api, core, mc, device, applied, log)
                if len(applied) > 20000:
                    alive = set()
                    for pid in pids():
                        try:
                            alive.update((pid, int(t)) for t in os.listdir(f"/proc/{pid}/task"))
                        except OSError:
                            pass
                    applied = {k: v for k, v in applied.items() if k in alive}
        except Exception as exc:  # noqa: BLE001 - watcher must never die
            log(f"scan error: {exc}")
        time.sleep(1.0)


if __name__ == "__main__":
    sys.exit(main())
