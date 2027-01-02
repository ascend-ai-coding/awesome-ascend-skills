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
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit import BLOCK, HEADER, check_biu, check_channels
from contract import load_profile, tracks


class Selection(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.spec = dict(
            case="a", kernel_filter="kernel", op_name="op", cards=8, block_dim=32,
            is_mc2=0, samples=1, roles=["cubecore", "veccore0", "veccore1"],
            pipes=["CUBE", "VECTOR"], stable_fields=["id"], report_fields={},
            check_fields={"correct": True}, biu_channels=[26, 27, 28],
        )

    def profile(self, **changes):
        path = self.root / "profile.json"
        path.write_text(json.dumps(dict(self.spec, **changes)))
        return load_profile(path)

    def test_nonzero_group(self):
        profile = self.profile()
        self.assertEqual(tracks(profile), {"core5." + r for r in profile["roles"]})
        path = self.root / "timeline.bin.0"
        with path.open("wb") as f:
            for role in range(3):
                f.write(HEADER.pack(5, role, 4))
                f.write(b"1234".ljust(BLOCK, b"\0"))
        check_biu([path], profile)
        with self.assertRaisesRegex(ValueError, "channel mismatch"):
            check_biu([path], self.profile(biu_channels=[11, 12, 13]))

    def test_non_cartesian(self):
        profile = self.profile(samples=2, roles=["cubecore", "veccore1"], biu_channels=[11, 28])
        self.assertEqual(tracks(profile), {"core0.cubecore", "core5.veccore1"})

    def test_bad_channel_lists(self):
        for channels in [None, [], "26", [26, 26, 27, 28], [26.0, 27, 28], [10], [29]]:
            with self.subTest(channels=channels), self.assertRaisesRegex(ValueError, "biu_channels"):
                self.profile(biu_channels=channels)

    def test_profile_must_agree(self):
        for change in [dict(samples=2), dict(cards=0), dict(roles=["cubecore"])]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.profile(**change)

    def test_require_exact_successful_driver_calls(self):
        log = "PIPE_BIU start dev=1 ch=26 rc=0\nPIPE_BIU stop dev=1 ch=26 rc=0\n"
        check_channels(log, [1], [26])
        for bad in ["", log * 2, log.replace("26", "11"), log.rstrip()[:-1] + "2326",
                    log + "PIPE_BIU start dev=1 ch=11 rc=0\n"]:
            with self.subTest(log=bad), self.assertRaisesRegex(ValueError, "driver error"):
                check_channels(bad, [1], [26])

    def test_zero_stop_does_not_establish_loss_reporting(self):
        calls = "PIPE_BIU start dev=1 ch=26 rc=0\nPIPE_BIU stop dev=1 ch=26 rc=0\n"
        cfg = "PIPE_BIU config dev=1 ch=26 bytes=17 loss=1\n"
        for header in ("", cfg.replace("17 loss=1", "16 loss=-1"), cfg * 2):
            self.assertEqual(check_channels(header + calls, [1], [26]), "unknown")
        self.assertEqual(check_channels(cfg + calls, [1], [26]), "v2_no_loss_reported")
