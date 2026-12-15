"""Operator commands for the Step5 W4A8 dual-host 1P1D package."""

import argparse
import json
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

import launch

ROOT = Path(__file__).resolve().parent
ROLES = ("master", "p0", "d0", "proxy")
HTTP = build_opener(ProxyHandler({}))


def check_master(config):
    host, port = launch.master_endpoint(config)
    try:
        with socket.create_connection((host, port), timeout=5):
            print(f"{host}:{port} TCP reachable")
    except OSError as error:
        raise RuntimeError(f"{host}:{port}: {error}") from error


def require_free_tcp(host, port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        # Windows SO_REUSEADDR can bind over a live listener.
        option = getattr(socket, "SO_EXCLUSIVEADDRUSE", socket.SO_REUSEADDR)
        sock.setsockopt(socket.SOL_SOCKET, option, 1)
        try:
            sock.bind((host, port))
        except OSError as error:
            raise RuntimeError(f"Cannot bind {host}:{port}: {error}") from error


def http(url, payload=None, timeout=5):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {} if body is None else {"Content-Type": "application/json"}
    with HTTP.open(Request(url, data=body, headers=headers), timeout=timeout) as response:
        if response.status != 200:
            raise RuntimeError(f"{url} returned HTTP {response.status}")
        return response.read()


def check_backends(config):
    p = config["p_services"][0]
    d = config["d"]
    launch.require_fields({"p_services[0].ip": p["ip"], "d.ips[0]": d["ips"][0]})
    for host, port in ((p["ip"], p["api_port"]), (d["ips"][0], d["api_port"])):
        url = f"http://{host}:{port}/health"
        try:
            http(url)
        except OSError as error:
            raise RuntimeError(f"{url}: {error}") from error
        print(f"{url} OK")


def wait_for_backends(config, timeout):
    deadline = time.monotonic() + timeout
    while True:
        try:
            check_backends(config)
            return
        except RuntimeError as error:
            if time.monotonic() >= deadline:
                raise
            print(f"Waiting for P/D: {error}", file=sys.stderr)
            time.sleep(min(5, max(0, deadline - time.monotonic())))


def runtime_check(config, command, *args):
    subprocess.run(
        [
            "bash",
            "-e",
            "-c",
            'source "$1"; export PATH="$(dirname "$2"):$PATH"; shift 2; ' + command,
            "preflight",
            config["runtime_env"],
            config["python_bin"],
            *args,
        ],
        check=True,
    )


def preflight(config, role):
    normalized = launch.normalized(config, role)
    required = [Path(normalized["runtime_env"])]
    if role != "master":
        required.append(Path(normalized["python_bin"]))
    if role in ("p0", "d0"):
        launch.base.validate(normalized)
        required.extend(
            Path(path)
            for path in (
                config["model_path"],
                normalized["vllm_core_root"] + "/vllm",
                normalized["ascend_source_root"] + "/vllm_ascend",
                normalized["union_env"],
                normalized["indexer_activate"],
            )
        )
        for path in (
            config.get("ld_library_prepend"),
            (config.get("env_extra") or {}).get("STEP_KERNEL_NATIVE_HOME"),
        ):
            if path:
                required.append(Path(path))
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError("Missing paths:\n  " + "\n  ".join(missing))

    if role == "master":
        host, port = launch.master_endpoint(config)
        require_free_tcp(host, 0)
        require_free_tcp("", port)
        require_free_tcp("", normalized["store_master_metrics_port"])
        runtime_check(normalized, "command -v mooncake_master")
    elif role == "proxy":
        require_free_tcp(config["proxy"]["host"], config["proxy"]["port"])
        runtime_check(config, 'exec "$1" -c "import fastapi, httpx, uvicorn"', config["python_bin"])
        check_backends(config)
    else:
        group = normalized["p" if role == "p0" else "d"]
        iface = group["comm_iface"]
        if not (Path("/sys/class/net") / iface).is_dir():
            raise RuntimeError(f"Missing container network interface: {iface}")
        require_free_tcp(group["rpc_ips"][0], 0)
        require_free_tcp(group["ips"][0], group["api_port"])
        runtime_check(
            config, 'source "$1"; source "$2"', normalized["union_env"], normalized["indexer_activate"]
        )
        check_master(config)
    print(f"Preflight OK: {role}", flush=True)


def verify(config, proxy_host, request_timeout):
    check_backends(config)
    host = proxy_host or config["proxy"]["host"]
    launch.require_fields({"proxy.host": host, "served_model_name": config.get("served_model_name")})
    if socket.gethostbyname(host) == socket.inet_ntoa(bytes(4)):
        host = "localhost"
    base_url = f"http://{host}:{config['proxy']['port']}"
    http(base_url + "/healthcheck")
    model = config["served_model_name"]
    models = json.loads(http(base_url + "/v1/models"))
    if model not in {row["id"] for row in models.get("data", [])}:
        raise RuntimeError(f"Model {model!r} missing from {base_url}/v1/models")
    response = json.loads(
        http(
            base_url + "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": "Reply with OK."}],
                "max_tokens": 64,
                "temperature": 0,
                "stream": False,
            },
            timeout=request_timeout,
        )
    )
    if response.get("model") != model or not response.get("choices"):
        raise RuntimeError("Chat response is missing the expected model or choices")
    message = response["choices"][0].get("message") or {}
    if not (message.get("content") or message.get("reasoning_content")):
        raise RuntimeError("Chat response contains no generated text")
    print(f"Proxy smoke OK: {base_url}, model={model}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "config.json",
        help="Path to the filled-in 1P1D JSON configuration",
    )
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("preview", "preflight", "start", "status", "stop"):
        commands.add_parser(action).add_argument("role", choices=ROLES)
    commands.add_parser("check-master")
    wait = commands.add_parser("wait-backends")
    wait.add_argument("--timeout", type=int, default=1800, help="Wait limit in seconds")
    smoke = commands.add_parser("verify")
    smoke.add_argument("--proxy-host")
    smoke.add_argument("--request-timeout", type=int, default=120, help="Chat request timeout in seconds")
    args = parser.parse_args()

    try:
        if args.action in ("status", "stop"):
            return subprocess.call([sys.executable, str(ROOT / "manage.py"), args.action, args.role])
        config_path = args.config.resolve()
        config = launch.load(config_path)
        if args.action == "preview":
            script, _, _ = launch.render(config, args.role)
            print(script, end="")
        elif args.action in ("start", "preflight"):
            preflight(config, args.role)
            if args.action == "start":
                return subprocess.call(
                    [
                        sys.executable,
                        str(ROOT / "manage.py"),
                        "start",
                        args.role,
                        "--config",
                        str(config_path),
                    ]
                )
        elif args.action == "check-master":
            check_master(config)
        elif args.action == "wait-backends":
            wait_for_backends(config, args.timeout)
        elif args.action == "verify":
            verify(config, args.proxy_host, args.request_timeout)
    except (
        AssertionError,
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as error:
        print(f"{args.action} failed: {error or 'invalid 1P1D topology'}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
