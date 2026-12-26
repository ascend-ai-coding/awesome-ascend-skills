# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Create a standalone DSL operator from a registry-invoke example."""

import argparse
import keyword
import re
import shutil
from pathlib import Path

REFERENCES = Path(__file__).resolve().parents[1] / "references"
TEMPLATES = ("add", "reduce", "broadcast", "matmul", "attention")


def initialize(template: str, name: str, output: Path) -> None:
    if not re.fullmatch(r"[A-Z][A-Za-z0-9]*", name):
        raise ValueError("use a PascalCase operator name, e.g. MyAdd")
    stem = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    stem = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", stem).lower()
    if keyword.iskeyword(stem) or keyword.iskeyword(name):
        raise ValueError("operator name conflicts with a Python keyword")

    old = f"{template}_dsl"
    example = REFERENCES / f"{old}_example"
    replacements = {
        old: stem,
        old.upper(): stem.upper(),
        template.title() + "Dsl": name,
        "Aclnn" + template + "dslTestSpec": "Aclnn" + name.lower() + "TestSpec",
    }
    tokens = re.compile("|".join(replacements))
    # Explicit inputs exclude build products and caches left by in-place runs.
    files = (
        "README.md",
        "build.sh",
        f"op_dsl/{old}.py",
        f"examples/test_aclnn_{old}.cpp",
        "examples/run.sh",
        "tests/st/run.sh",
        "tests/ttk/run.sh",
        "tests/ttk/cases.csv",
        "tests/ttk/golden.py",
    )
    common = REFERENCES / "common"
    if output.resolve().is_relative_to(common):
        raise ValueError("choose an output directory outside references/common")
    output.mkdir(parents=True, exist_ok=False)
    for relative in files:
        source = example / relative
        destination = output / relative.replace(old, stem)
        destination.parent.mkdir(parents=True, exist_ok=True)
        content = tokens.sub(
            lambda match: replacements[match.group()],
            source.read_text(encoding="utf-8"),
        )
        destination.write_text(content, encoding="utf-8")
        shutil.copymode(source, destination)
    shutil.copytree(
        common,
        output / "common",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "build"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", required=True, choices=TEMPLATES)
    parser.add_argument("--name", required=True, help="PascalCase ACLNN operator name")
    parser.add_argument(
        "--output", required=True, type=Path, help="new project directory"
    )
    args = parser.parse_args()
    try:
        initialize(args.template, args.name, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Created {args.name} from {args.template} in {args.output}")
    print(
        "Update the kernel, C++ reference and TTK golden before running bash tests/st/run.sh."
    )


if __name__ == "__main__":
    main()
