# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Exercise the actual selector against a CPU-only stand-in for msopcom."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(sys.platform == "linux" and shutil.which("g++"), "Linux ELF + g++")
class DriverSelection(unittest.TestCase):
    def test_forward_matching_channels_only(self):
        source = Path(__file__).resolve().parents[1] / "assets" / "channels.cpp"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "driver.cpp").write_text("""
#include <cstdio>
extern "C" int prof_drv_start_origin(unsigned d, unsigned c, void*) {
    printf("start %u %u\\n", d, c);
    return 0;
}
extern "C" int prof_stop_origin(unsigned d, unsigned c) {
    printf("stop %u %u\\n", d, c);
    return c == 26 ? 2326 : 0;
}
""")
            (root / "main.cpp").write_text("""
extern "C" int prof_drv_start_origin(unsigned, unsigned, void*);
extern "C" int prof_stop_origin(unsigned, unsigned);
struct Config { unsigned type, period, realtime; void *data; unsigned size; };
int main() {
    unsigned char config[17] = {};
    config[16] = 1;
    Config params{0, 0, 0, config, 17};
    for (unsigned c = 10; c <= 29; ++c) {
        if (prof_drv_start_origin(7, c, &params)) return 1;
        if (prof_stop_origin(7, c) != (c == 26 ? 2326 : 0)) return 2;
    }
}
""")
            for name, src in [("selector", str(source)), ("driver", "driver.cpp")]:
                subprocess.run(
                    ["g++", "-std=c++17", "-shared", "-fPIC", src, "-ldl", "-o", f"lib{name}.so"],
                    cwd=root, check=True,
                )
            subprocess.run(
                ["g++", "main.cpp", "-L.", "-ldriver", "-Wl,-rpath,$ORIGIN", "-o", "test"],
                cwd=root, check=True,
            )
            env = dict(os.environ, LD_PRELOAD=str(root / "libselector.so"), PIPE_BIU_MASK="229376")
            result = subprocess.run(
                ["./test"], cwd=root, env=env, capture_output=True, text=True, check=True,
            )
            self.assertEqual(result.stdout.splitlines(), [
                f"{op} 7 {ch}" for ch in (10, 26, 27, 28, 29) for op in ("start", "stop")
            ])
            self.assertEqual(result.stderr.count("PIPE_BIU config"), 3)
            self.assertIn("PIPE_BIU config dev=7 ch=26 bytes=17 loss=1", result.stderr)
            self.assertIn("PIPE_BIU stop dev=7 ch=26 rc=2326", result.stderr)
