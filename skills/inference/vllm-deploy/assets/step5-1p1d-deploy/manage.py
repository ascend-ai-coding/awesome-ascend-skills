"""Start/stop only recorded local process groups, retaining logs for each run."""

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SERVICES = ["master", "p0", "d0", "proxy"]


def identity(pid):
    try:
        fields = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except FileNotFoundError:
        return None


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["start", "stop", "status"])
    p.add_argument("service", choices=SERVICES)
    p.add_argument("--config", type=Path, default=ROOT / "config.json")
    a = p.parse_args()
    directory = ROOT / "logs" / a.service
    directory.mkdir(parents=True, exist_ok=True)
    record = directory / "active.json"
    previous = json.loads(record.read_text()) if record.exists() else None
    alive = (
        previous
        and previous["host"] == socket.gethostname()
        and identity(previous["pid"]) == previous["start_ticks"]
    )
    if a.action == "status":
        print(json.dumps(dict(service=a.service, local_alive=bool(alive), record=previous)))
        return
    if previous and previous["host"] != socket.gethostname():
        raise SystemExit("Run this service command on its recorded host " + previous["host"])
    if a.action == "stop":
        if alive:
            os.killpg(previous["pid"], signal.SIGTERM)
            for _ in range(40):
                if identity(previous["pid"]) != previous["start_ticks"]:
                    break
                time.sleep(0.5)
            if identity(previous["pid"]) == previous["start_ticks"]:
                os.killpg(previous["pid"], signal.SIGKILL)
        print("Stopped recorded service" if alive else "No matching local live service")
        return
    if alive:
        raise SystemExit("Recorded service is already running")
    cfg = json.loads(a.config.read_text())
    if a.service in ["p0", "d0"] and cfg.get("clear_cache_before_start", False):
        subprocess.run(
            [sys.executable, str(ROOT / "clear_cache.py"), a.service, "--config", str(a.config.resolve())],
            check=True,
        )
    stamp = time.strftime("%Y%m%d_%H%M%S") + "_" + str(os.getpid())
    run = directory / stamp
    run.mkdir()
    log = run / "server.log"
    with log.open("wb") as out:
        process = subprocess.Popen(
            [sys.executable, str(ROOT / "launch.py"), a.service, "--config", str(a.config.resolve())],
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            env=dict(os.environ, STEP5_RUN_DIR=str(run)),
        )
    time.sleep(0.3)
    ticks = identity(process.pid)
    if ticks is None:
        raise SystemExit("Launch exited; inspect " + str(log))
    record.write_text(
        json.dumps(
            dict(
                service=a.service,
                host=socket.gethostname(),
                pid=process.pid,
                start_ticks=ticks,
                log=str(log),
                run_dir=str(run),
            ),
            indent=2,
        )
        + "\n"
    )
    print("Started " + a.service + "; log=" + str(log))


if __name__ == "__main__":
    main()
