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
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit import raw_lanes, BLOCK, HEADER, check_biu, summarize
from contract import load_profile


class Integrity(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.raw = Path(tmp.name) / "timeline.bin.0"
        self.profile = dict(
            samples=1, roles=["cubecore"], pipes=["CUBE"], marker_pairs={"MarkStamp7": "CUBE"}
        )
        self.pair = struct.pack("<HHHH", 1, 7, 2, 0x2007)

    def block(self, data, size=None, core=0):
        with self.raw.open("ab") as f:
            f.write(HEADER.pack(core, 0, len(data) if size is None else size))
            f.write(data.ljust(BLOCK, b"\0"))

    def test_padding_and_multiple_blocks(self):
        self.block(self.pair[:4])
        self.block(self.pair[4:])
        check_biu([self.raw], self.profile)

    def test_end_marks_span_blocks_per_lane(self):
        marks = [struct.pack("<HH", 1, v) for v in range(0xd88, 0xe00, 17)]
        self.block(self.pair + b"".join(marks[:2]))
        self.block(self.pair + b"".join(marks), core=1)
        profile = dict(self.profile, samples=2)
        soc = "Ascend950DT_9581"
        _, invalid = raw_lanes([self.raw], profile, soc)
        self.assertEqual(invalid, {"core0.cubecore": "incomplete_biu_end"})
        with self.assertRaisesRegex(ValueError, "core0.cubecore.*incomplete_biu_end"):
            check_biu([self.raw], profile, soc)
        self.block(struct.pack("<HH", 1, 0xf001) + b"".join(marks[2:]) + marks[-1])
        check_biu([self.raw], profile, soc)

    def test_end_marks_require_order_and_scalar_pipe(self):
        for values in ([], [0xd88, 0xdaa, 0xd99, 0xdbb, 0xdcc, 0xddd, 0xdee, 0xdff],
                       list(range(0x2d88, 0x2e00, 17))):
            self.raw.write_bytes(b"")
            self.block(self.pair + b"".join(struct.pack("<HH", 1, v) for v in values))
            with self.assertRaisesRegex(ValueError, "incomplete_biu_end"):
                check_biu([self.raw], self.profile, "Ascend950DT_9582")
            check_biu([self.raw], self.profile, "unknown")

    def test_zero_inside_valid_region(self):
        self.block(bytes(8) + self.pair)
        with self.assertRaisesRegex(ValueError, "zero BIU prefix"):
            check_biu([self.raw], self.profile)

    def test_truncated(self):
        self.raw.write_bytes(bytes(100))
        with self.assertRaisesRegex(ValueError, "truncated"):
            check_biu([self.raw], self.profile)

    def test_oversize(self):
        self.block(self.pair, BLOCK + 4)
        with self.assertRaisesRegex(ValueError, "validLen"):
            check_biu([self.raw], self.profile)

    def test_partial_record(self):
        self.block(self.pair, 7)
        with self.assertRaisesRegex(ValueError, "validLen"):
            check_biu([self.raw], self.profile)

    def test_missing_part(self):
        self.block(self.pair)
        with self.assertRaisesRegex(ValueError, "missing BIU part"):
            check_biu([self.raw.rename(self.raw.with_suffix(".1"))], self.profile)

    def test_missing_channel(self):
        self.block(self.pair)
        with self.assertRaisesRegex(ValueError, "channel mismatch"):
            check_biu([self.raw], dict(self.profile, samples=2))

    def test_missing_issue_cannot_be_hidden_by_other_core(self):
        self.block(self.pair[:4])
        self.block(self.pair[4:], core=1)
        with self.assertRaisesRegex(ValueError, "SCALAR=0 CUBE=1"):
            check_biu([self.raw], dict(self.profile, samples=2))

    def test_trace_pairing_is_opt_in(self):
        busy = dict(name="CUBE", ph="X", pid="core0.cubecore", tid="CUBE", ts=1, dur=1)
        execution = dict(busy, name="MarkStamp7", ts=3)
        events = [busy, execution]
        with self.assertRaisesRegex(ValueError, "trace marker pairs"):
            summarize(events, self.profile)
        summarize(events, dict(self.profile, marker_pairs={}))
        summarize(events + [dict(execution, tid="SCALAR", ts=2)], self.profile)

    def test_export_loses_whole_pair(self):
        self.block(self.pair * 2)
        raw = check_biu([self.raw], self.profile)
        e = dict(name="MarkStamp7", ph="X", pid="core0.cubecore", tid="CUBE", ts=2, dur=0.001)
        with self.assertRaisesRegex(ValueError, "BIU/trace mismatch"):
            summarize([dict(e, name="CUBE"), dict(e, tid="SCALAR"), e], self.profile, raw)

    def test_invalid_timestamp(self):
        with self.assertRaisesRegex(ValueError, "invalid trace interval"):
            summarize([dict(ph="X", ts=-1, dur=1)], self.profile)

    def test_invalid_pair_name(self):
        self.raw.write_text(
            json.dumps(
                dict(
                    self.profile,
                    case="example",
                    op_name="op",
                    kernel_filter="op",
                    cards=2,
                    is_mc2=0,
                    block_dim=1,
                    stable_fields=["route"],
                    report_fields={},
                    check_fields={"ok": True},
                    marker_pairs={"MarkStamp4096": "VECTOR"},
                )
            )
        )
        with self.assertRaisesRegex(ValueError, "invalid marker pair"):
            load_profile(self.raw)
