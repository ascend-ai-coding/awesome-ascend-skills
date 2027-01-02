# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Exercise non-executing nested extraction and source selection without an SDK."""

import io
import json
import os
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build
from extract import digest, extract


def bundle(files, header=b"#!/bin/sh\nexit 1\n", link=None):
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w:gz") as archive:
        for name, data in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            member.mode = 0o755
            archive.addfile(member, io.BytesIO(data))
        if link:
            member = tarfile.TarInfo(link)
            member.type = tarfile.SYMTYPE
            member.linkname = "../../outside"
            archive.addfile(member)
    data = payload.getvalue()
    lines = header.count(b"\n") + 2
    return header + f'skip="{lines}"\nfilesizes="{len(data)}"\n'.encode() + data


TOOL = {
    "tools/msopprof/bin/msopprof": b"#!/bin/sh\necho fixture\n",
    "tools/msopprof/lib64/libmsopprof_injection.so": b"library",
}


class Extraction(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pkg = self.root / "trusted toolkit.run"
        self.out = self.root / "extracted"
        self.marker = self.root / "executed"
        header = f"#!/bin/sh\ntouch '{self.marker}'\nexit 1\n".encode()
        inner = bundle(TOOL, header)
        middle = bundle({"mindstudio-opprof_dev.run": inner}, header)
        self.pkg.write_bytes(bundle({"ascend-mindstudio-operator-tools_dev.run": middle}, header))

    def test_no_shell_fallback(self):
        self.pkg.write_text(f"touch '{self.marker}'\n")
        with self.assertRaises(ValueError):
            extract(self.pkg, digest(self.pkg), self.out)
        self.assertFalse(self.marker.exists())

    def test_unsafe_members_rejected(self):
        for i, data in enumerate((
            bundle(dict(TOOL, **{"tools/msopprof/../../outside": b"x"})),
            bundle(TOOL, link="tools/msopprof/bin/link"),
            bundle(dict(TOOL, **{"/tools/msopprof/absolute": b"x"})),
        )):
            self.pkg.write_bytes(data)
            with self.subTest(case=i), self.assertRaises(ValueError):
                extract(self.pkg, digest(self.pkg), self.root / str(i))

    def test_nested_and_no_path_fallback(self):
        root = extract(self.pkg, digest(self.pkg), self.out)
        self.assertFalse(self.marker.exists())
        manifest = json.loads((self.out / "package.json").read_text())
        self.assertEqual(len(manifest["members"]), 2)
        with patch.dict(os.environ, PATH=""):
            exe = build.locate(self.out)
            self.assertEqual(exe, root / "bin/msopprof")
            self.assertEqual(build.version_of(exe), "fixture")
        with (
            patch.object(build.platform, "machine", return_value="x86_64"),
            self.assertRaisesRegex(ValueError, "unverified executable"),
        ):
            build.build(self.root / "build", 2, self.out)
        (root / "lib64/libmsopprof_injection.so").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "files changed"):
            build.locate(self.out)

    def test_invalid_payload_size(self):
        self.pkg.write_bytes(bundle(TOOL)[:-1])
        with self.assertRaisesRegex(ValueError, "payload size"):
            extract(self.pkg, digest(self.pkg), self.out)

    def test_bad_digest_does_not_unpack(self):
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            extract(self.pkg, "0" * 64, self.out)
        self.assertFalse(self.out.exists())

    def test_ambiguous_subpackage(self):
        self.pkg.write_bytes(bundle({"mindstudio-opprof_a.run": b"", "mindstudio-opprof_b.run": b""}))
        with self.assertRaisesRegex(ValueError, "found 2"):
            extract(self.pkg, digest(self.pkg), self.out)

    def test_missing_library(self):
        self.pkg.write_bytes(bundle({"tools/msopprof/bin/msopprof": b"fixture"}))
        with self.assertRaisesRegex(ValueError, "missing injection"):
            extract(self.pkg, digest(self.pkg), self.out)

    def test_reuse_validates_probe_and_worker(self):
        folder = self.root / "old"
        folder.mkdir()
        probe = folder / "probe.so"
        probe.write_bytes(b"approved")
        worker = folder / "worker.sh"
        worker.write_bytes((build.ASSETS / "worker.sh").read_bytes())
        spec = dict(cards=2, source="pinned", reference_probe=digest(probe))
        receipt = dict(
            spec,
            architecture="x86_64",
            version=build.VERSION["msopprof"],
            commit=build.VERSION["commit"],
            probe_sha256=digest(probe),
        )
        (folder / "build.json").write_text(json.dumps(receipt))
        with patch.object(build, "verified", return_value=("x86_64", spec, "exe", "lib", b"")):
            with self.assertRaisesRegex(ValueError, "different gate mode"):
                build.reuse(folder, self.out, 2, None, device_gate=True)
            build.reuse(folder, self.out, 2, None)
            self.assertEqual((self.out / "probe.so").read_bytes(), probe.read_bytes())
            worker.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "worker changed"):
                build.reuse(folder, self.out, 2, None)
            probe.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "prebuilt probe"):
                build.reuse(folder, self.out, 2, None)
