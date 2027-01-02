# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Extract one trusted CANN toolkit or operator-tools .run without installing it."""

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import tarfile
import tempfile
from pathlib import Path

from contract import require


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def seek_payload(stream):
    """Read the single gzip/tar payload offset without evaluating the shell stub."""
    header = stream.read(256 * 1024)
    skip = re.search(rb'^skip="([0-9]{1,6})"$', header, re.MULTILINE)
    require(skip is not None, "unsupported .run header")
    lines = int(skip[1])
    parts = header.split(b"\n", lines)
    require(lines and len(parts) == lines + 1, "invalid .run header size")
    offset = len(header) - len(parts[-1])
    size = re.search(rb'^filesizes="([0-9]{1,18})"$', header[:offset], re.MULTILINE)
    require(skip.end() < offset and size is not None, "unsupported .run payload")
    require(offset + int(size[1]) == os.fstat(stream.fileno()).st_size, "invalid payload size")
    stream.seek(offset)


def wanted(path):
    subpackage = path.suffix == ".run" and any(
        tag in path.name for tag in ("mindstudio-operator-tools", "mindstudio-opprof")
    )
    return subpackage or "msopprof" in path.parts[:-1]


def unpack(package, folder, log):
    # Each layer has its own private, empty tree. Never materialize links or
    # special files, and never restore ownership or privileged mode bits.
    folder.mkdir(mode=0o700)
    total = 0
    with package.open("rb") as stream, log.open("x") as record:
        seek_payload(stream)
        with tarfile.open(fileobj=stream, mode="r|gz") as archive:
            for index, member in enumerate(archive):
                require(index < 100000 and 0 <= member.size <= 8 * 1024**3, "invalid archive member")
                total += member.size
                require(total <= 8 * 1024**3, "archive too large")
                path = Path(member.name)
                require(not path.is_absolute() and ".." not in path.parts, "unsafe archive path")
                if member.isdir() or not wanted(path):
                    continue
                require(member.isfile() and not member.issparse(), "unsupported package member")
                target = folder / path
                target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                with archive.extractfile(member) as source, target.open("xb") as dest:
                    shutil.copyfileobj(source, dest)
                    os.fchmod(dest.fileno(), 0o700 if member.mode & 0o111 else 0o600)
                record.write(f"{str(path)!r} {member.size}\n")


def unique(files, what):
    items = list(files)
    require(len(items) == 1, f"expected exactly one {what}, found {len(items)}")
    return items[0]


def extract(package, expected, out):
    package = package.resolve(strict=True)
    require(package.is_file() and package.suffix == ".run", "expected trusted CANN .run")
    require(digest(package) == expected, "package SHA-256 mismatch")
    out = out.resolve()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    info = dict(package=str(package), sha256=expected, host_arch=platform.machine())
    with tempfile.TemporaryDirectory(dir=out) as work:
        payload = Path(work) / "outer"
        unpack(package, payload, out / "extract.log")
        info["members"] = []
        for name in ("mindstudio-operator-tools", "mindstudio-opprof"):
            members = list(payload.rglob(f"*{name}*.run"))
            if not members:
                continue
            member = unique(members, name)
            require(
                not member.is_symlink() and payload in member.resolve().parents, "external subpackage"
            )
            info["members"].append(dict(path=str(member.relative_to(payload)), sha256=digest(member)))
            payload = Path(work) / name
            unpack(member, payload, out / (name + ".log"))
        exe = unique(
            (p for p in payload.rglob("bin/msopprof") if p.is_file() and not p.is_symlink()),
            "bin/msopprof",
        )
        base = exe.parents[1]
        require(payload in exe.resolve().parents, "external executable")
        require((base / "lib64/libmsopprof_injection.so").is_file(), "missing injection library")
        for entry in base.rglob("*"):
            require(
                base in entry.resolve(strict=True).parents and (entry.is_dir() or entry.is_file()),
                f"unsupported or external member {entry}",
            )
        dest = out / "msopprof"
        shutil.copytree(base, dest, symlinks=True)
        for path in dest.rglob("*"):
            require(dest in path.resolve(strict=True).parents, "nonrelocatable package member")
        info["files"] = {
            str(p.relative_to(dest)): digest(p)
            for p in sorted(dest.rglob("*"))
            if p.is_file()
        }
        (out / "package.json").write_text(json.dumps(info, indent=2))
    return dest


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(extract(args.package, args.sha256, args.out))
