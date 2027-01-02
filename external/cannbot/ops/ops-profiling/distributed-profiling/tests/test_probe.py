# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

import json
import os
from pathlib import Path
import selectors
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build


@unittest.skipUnless(sys.platform == "linux", "Linux worker preload")
class WorkerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        library = root / "libmsopprof_injection.so"
        subprocess.run(
            ["g++", "-shared", "-fPIC", "-x", "c++", "-", "-o", str(library)],
            input=b"", check=True,
        )
        (root / "probe.so").symlink_to(library)
        env = dict(
            os.environ,
            PATH=os.pathsep.join([str(Path(sys.executable).parent), os.environ["PATH"]]),
            LD_PRELOAD=str(library),
            PIPE_EXPECT_INJECTION=str(library),
            PIPE_EXPECT_PYTHON=sys.executable,
            PIPE_CAPTURE_PYTHON="/bin/false",
        )
        env.pop("PIPE_BIU_MASK", None)
        script = root / "worker with spaces.py"
        script.write_text("import sys; print(sys.argv[1])")
        cmd = ["bash", str(build.ASSETS / "worker.sh"), str(script), "one argument"]
        self.root, self.env, self.cmd = root, env, cmd

    def test_worker_requires_control_interpreter(self):
        root, env, cmd = self.root, self.env, self.cmd
        result = subprocess.run(cmd, env=env, cwd=root, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "one argument")
        (root / "example.py").write_text("import sys\nprint(sys.argv[1])\nsys.exit(17)\n")
        module = subprocess.run(
            cmd[:2] + ["-m", "example", "--option"], env=env, cwd=root, capture_output=True, text=True,
        )
        self.assertEqual(module.returncode, 17, module.stderr)
        self.assertEqual(module.stdout.strip(), "--option")
        invalid = subprocess.run(cmd[:2] + ["-c", "pass"], env=env, cwd=root, capture_output=True)
        self.assertEqual(invalid.returncode, 2)
        # A different virtual environment may symlink to the same executable.
        (root / "python3").symlink_to(sys.executable)
        env["PATH"] = os.pathsep.join([str(root), env["PATH"]])
        rejected = subprocess.run(cmd, env=env, cwd=root, capture_output=True, text=True)
        self.assertEqual(rejected.returncode, 86)
        self.assertIn("unexpected Python interpreter", rejected.stderr)

    def test_worker_uses_checked_binary(self):
        self.env["BASH_FUNC_python3%%"] = "() { return 42; }"
        result = subprocess.run(self.cmd, cwd=self.root, env=self.env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "one argument")

    def test_worker_termination_reaches_python(self):
        Path(self.cmd[2]).write_text(
            "import signal, sys, time\n"
            "signal.signal(signal.SIGTERM, lambda *_: sys.exit(23))\n"
            "print('ready', flush=True)\n"
            "time.sleep(5)\n"
        )
        with subprocess.Popen(
            self.cmd, cwd=self.root, env=self.env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        ) as child:
            with selectors.DefaultSelector() as selector:
                selector.register(child.stdout, selectors.EVENT_READ)
                self.assertTrue(selector.select(5))
                self.assertEqual(child.stdout.readline(), b"ready\n")
            child.terminate()
            self.assertEqual(child.wait(timeout=3), 23)


class Probe(unittest.TestCase):
    def test_mismatch_keeps_receipt_without_launcher(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "build"
            spec = dict(reference_probe="expected")
            inputs = ("aarch64", spec, Path("tool"), Path("lib"), b"source")
            with patch.object(build, "verified", return_value=inputs), patch.object(
                subprocess, "run", side_effect=lambda *a, **kw: (out / "probe.so").touch()
            ), patch.object(subprocess, "check_output", return_value="test compiler"):
                with self.assertRaisesRegex(ValueError, "probe.so.*expected.*actual"):
                    build.build(out, 8)
            self.assertFalse(json.loads((out / "build.json").read_text())["matches_reference"])
            self.assertFalse((out / "msopprof-pipe").exists())

    @unittest.skipUnless(sys.platform == "linux", "Linux preload probe")
    def test_arm_after_chdir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            probe = root / "test.so"
            subprocess.run(["g++", "-std=c++17", "-shared", "-fPIC", str(build.ASSETS / "probe.cpp"),
                            "-ldl", "-o", str(probe)], check=True)
            progress = root / "host.progress"
            progress.write_bytes(bytes(3 * 256))
            other = root / "other"
            other.mkdir()
            code = "import ctypes,os,sys; p=ctypes.CDLL(sys.argv[1]); os.chdir('other'); p.p12_arm(1,1)"

            def arm():
                return subprocess.run([sys.executable, "-c", code, str(probe)], cwd=root,
                                      env=dict(os.environ, PIPE_CAPTURE_CARDS="3", PIPE_CAPTURE_PROGRESS=str(progress)),
                                      capture_output=True, text=True)

            result = arm()
            self.assertEqual(result.returncode, 0, result.stderr)
            progress.unlink()
            result = arm()
            self.assertEqual(result.returncode, 88)
            self.assertIn("rank=1 op=open errno=2", result.stderr)
            self.assertIn(str(progress), result.stderr)
            progress.write_bytes(bytes(8))
            result = arm()
            self.assertEqual(result.returncode, 88)
            self.assertIn("op=size", result.stderr)
            progress.unlink()
            target = other / "host.progress"
            target.write_bytes(bytes(3 * 256))
            progress.symlink_to(target)
            result = arm()
            self.assertEqual(result.returncode, 88)
            self.assertIn("op=open", result.stderr)

    @unittest.skipUnless(sys.platform == "linux", "Linux shared progress")
    def test_runtime_sized_barriers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "barrier.cpp").write_text("""
#include "probe.cpp"
int main(int argc, char **argv) {
    if (argc != 2) return 1;
    int rank = std::atoi(argv[1]);
    init_barrier(rank);
    for (size_t phase = 0; phase < 4; ++phase) {
        if (host_wait(phase+1, rank, phase)) return 2;
    }
    return 0;
}
""")
            exe = root / "test"
            subprocess.run(["g++", "-std=c++17", "-I", str(build.ASSETS),
                            str(root / "barrier.cpp"), "-ldl", "-o", str(exe)], check=True)
            for cards in (3, 4, 9, 17):
                path = root / f"progress-{cards}"
                path.write_bytes(bytes(256 * cards))
                env = dict(os.environ, PIPE_CAPTURE_CARDS=str(cards), PIPE_CAPTURE_PROGRESS=str(path))
                procs = [subprocess.Popen([str(exe), str(r)], env=env) for r in range(cards)]
                self.assertEqual([p.wait(timeout=35) for p in procs], [0] * cards)
                data = path.read_bytes()
                for phase in range(4):
                    for rank in range(cards):
                        start = (phase * cards + rank) * 64
                        self.assertEqual(int.from_bytes(data[start:start + 4], sys.byteorder), phase + 1)
                bad = subprocess.run([str(exe), str(cards)], env=env)
                self.assertEqual(bad.returncode, 92)
