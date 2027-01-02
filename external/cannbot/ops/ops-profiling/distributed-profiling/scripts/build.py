# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Rebuild the pinned launch observer without changing the installed profiler."""

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
from pathlib import Path

from extract import digest

ASSETS = Path(__file__).resolve().parents[1] / "assets"
VERSION = json.loads((ASSETS / "version.json").read_text())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def locate(package_dir=None):
    if package_dir is None:
        exe = shutil.which("msopprof")
        check(exe, "msopprof not on PATH, supply --extracted")
        return Path(exe).resolve(strict=True)
    root = package_dir.resolve(strict=True)
    receipt = json.loads((root / "package.json").read_text())
    tree = root / "msopprof"
    check(not tree.is_symlink() and tree.is_dir(), "invalid package root")
    files = {}
    for path in tree.rglob("*"):
        check(tree in path.resolve(strict=True).parents, "external member")
        if path.is_file():
            files[str(path.relative_to(tree))] = digest(path)
    check(files == receipt["files"], "extracted files changed")
    return (tree / "bin/msopprof").resolve(strict=True)


def tool_env(exe, env):
    env = env.copy()
    for key, folder in (("PATH", exe.parent), ("LD_LIBRARY_PATH", exe.parents[1] / "lib64")):
        env[key] = os.pathsep.join(filter(None, [str(folder), env.get(key)]))
    return env


def version_of(exe):
    return subprocess.check_output(
        [str(exe), "--version"],
        env=tool_env(exe, os.environ),
        text=True,
        stderr=subprocess.STDOUT,
        timeout=20,
    ).strip()


def source_for(cards=None):
    # --cards remains accepted for older build recipes. Runtime size comes from the profile.
    check(cards is None or (type(cards) is int and cards > 0), "invalid card count")
    return (ASSETS / "probe.cpp").read_bytes()


def verified(cards, extracted, device_gate=False):
    arch = platform.machine()
    spec = VERSION.get(arch)
    check(arch in ("x86_64", "aarch64") and spec, "unsupported architecture")
    if device_gate:
        check(arch in VERSION["device_probe"], "unregistered device gate")
        spec = dict(spec, reference_probe=VERSION["device_probe"][arch])
    exe = locate(extracted)
    injection = exe.parents[1] / "lib64/libmsopprof_injection.so"
    for key, path in [("executable", exe), ("injection", injection)]:
        check(digest(path) == spec[key], f"unverified {key} build: {path}")
    version = version_of(exe)
    check(VERSION["msopprof"] in version and VERSION["commit"] in version, "version mismatch")
    source = source_for(cards)
    check(hashlib.sha256(source).hexdigest() == spec["source"], "observer source mismatch")
    exports = subprocess.check_output(["nm", "-D", "--defined-only", str(injection)], text=True)
    names = {line.split()[-1].split("@")[0] for line in exports.splitlines() if line.strip()}
    required = set(re.findall(r'asm\("([^"]+)"\)', source.decode()))
    check(len(required) == 4 and required <= names, f"missing symbols: {required - names}")
    return arch, spec, exe, injection, source


def reuse(folder, out, cards, extracted, device_gate=False):
    arch, spec, exe, injection, _ = verified(cards, extracted, device_gate)
    receipt = json.loads((folder / "build.json").read_text())
    expected = dict(spec, architecture=arch, version=VERSION["msopprof"], commit=VERSION["commit"])
    check(
        all(receipt[k] == v for k, v in expected.items() if k != "source"),
        "incompatible build receipt",
    )
    check(receipt["source"] == spec["source"], "probe source mismatch, rebuild adapter")
    check(receipt.get("device_gate", False) is device_gate, "different gate mode")
    check(
        digest(folder / "probe.so") == receipt["probe_sha256"] == spec["reference_probe"],
        "prebuilt probe must match the verified reference",
    )
    check(digest(folder / "worker.sh") == digest(ASSETS / "worker.sh"), "worker changed")
    out.mkdir(mode=0o700)
    for name in ("worker.sh", "probe.so"):
        shutil.copyfile(folder / name, out / name)
    if "selector_sha256" in receipt:
        check(
            digest(folder / "channels.so") == receipt["selector_sha256"]
            == VERSION["biu_selector"].get(arch),
            "BIU selector changed",
        )
        shutil.copyfile(folder / "channels.so", out / "channels.so")
    receipt.update(tool=str(exe), library=str(injection), reused_from=str(folder.resolve()))
    (out / "build.json").write_text(json.dumps(receipt, indent=2))


def publish_launcher(out):
    # Keep the runtime independent of the checkout. Vendor tools stay in place.
    scripts = out / "scripts"
    scripts.mkdir()
    for name in ("audit", "build", "capture", "contract", "extract", "compare", "coverage_plan", "channel_gaps"):
        shutil.copyfile(Path(__file__).with_name(name + ".py"), scripts / (name + ".py"))
    (out / "assets").mkdir()
    for name in ("version.json", "probe.cpp", "channels.cpp", "worker.sh"):
        shutil.copyfile(ASSETS / name, out / "assets" / name)
    launcher = out / "msopprof-pipe"
    launcher.write_text(
        """#!/usr/bin/env python3
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(root / "scripts"))
from capture import main
main(adapter=root)
"""
    )
    launcher.chmod(0o700)


def build(out, cards, extracted=None, device_gate=False):
    arch, spec, exe, injection, source = verified(cards, extracted, device_gate)
    if device_gate:
        cann = Path(os.environ["ASCEND_HOME_PATH"]).resolve(strict=True)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    filename = "probe.cpp"
    (out / filename).write_bytes(source)
    cmd = [
        "g++",
        "-O2",
        "-std=c++17",
        "-shared",
        "-fPIC",
        "-Wall",
        "-Werror",
        filename,
        "-ldl",
        "-o",
        "probe.so",
    ]
    if device_gate:
        cmd.extend(
            [
                "-DPIPE_DEVICE_GATE",
                "-I" + str(cann / "include"),
                "-L" + str(cann / "lib64"),
                "-lascendcl",
            ]
        )
    subprocess.run(cmd, cwd=out, check=True)
    shutil.copyfile(ASSETS / "worker.sh", out / "worker.sh")
    receipt = dict(
        spec,
        architecture=arch,
        version=VERSION["msopprof"],
        commit=VERSION["commit"],
        device_gate=device_gate,
        probe_sha256=digest(out / "probe.so"),
        tool=str(exe),
        library=str(injection),
        compiler=subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
    )
    receipt["matches_reference"] = receipt["probe_sha256"] == spec["reference_probe"]
    if device_gate and arch == "aarch64":
        selector = VERSION["biu_selector"]
        check(digest(ASSETS / "channels.cpp") == selector["source"], "BIU selector source changed")
        shutil.copyfile(ASSETS / "channels.cpp", out / "channels.cpp")
        subprocess.run(
            ["g++", "-std=c++17", "-shared", "-fPIC", "-O2", "-Wall", "-Werror",
             "channels.cpp", "-ldl", "-o", "channels.so"],
            cwd=out, check=True,
        )
        receipt["selector_sha256"] = digest(out / "channels.so")
        receipt["matches_reference"] &= receipt["selector_sha256"] == selector[arch]
    if extracted:
        receipt["extracted"] = str(extracted.resolve())
        shutil.copyfile(extracted / "package.json", out / "package.json")
    (out / "build.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))
    if not receipt["matches_reference"]:
        mismatches = []
        for name, actual, expected in (
            ("probe.so", receipt["probe_sha256"], spec["reference_probe"]),
            ("channels.so", receipt.get("selector_sha256"), VERSION["biu_selector"].get(arch)),
        ):
            if actual is not None and actual != expected:
                mismatches.append(f"{name} expected {expected}, actual {actual}")
        raise ValueError(
            f"unverified build ({receipt['compiler']}), no launcher published: "
            + ", ".join(mismatches) + f". See {out / 'build.json'}"
        )
    publish_launcher(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", type=int, help="optional compatibility argument, build works across rank counts")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--extracted", type=Path)
    parser.add_argument("--device-gate", action="store_true")
    args = parser.parse_args()
    build(args.out, args.cards, args.extracted, args.device_gate)
