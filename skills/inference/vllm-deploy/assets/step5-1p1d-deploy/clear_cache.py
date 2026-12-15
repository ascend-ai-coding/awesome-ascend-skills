"""Remove this deployment's compile cache before startup, never the shared /cache tree.

Keep ``torch-extensions`` across restarts.  The
cann_ops_nn OpBuilder JIT-builds ``union_sparse_gen_launch`` (and other torch
extensions) into ``TORCH_EXTENSIONS_DIR``; clearing it on every start forced a
full rebuild.  Everything else under ``cache/<service>`` is still cleared.
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

KEEP = {"torch-extensions"}

ROOT = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("service", choices=["p0", "p1", "d0", "d1", "d2", "d3"])
p.add_argument("--config", type=Path, default=ROOT / "config.json")
a = p.parse_args()

text = subprocess.check_output(["ps", "-eo", "stat=,args="], text=True)
live = [
    line
    for line in text.splitlines()
    if ("VLLM::Worker" in line or "VLLM::EngineCore" in line) and not line.lstrip().startswith("Z")
]
if live:
    raise SystemExit("Stop model workers in this container before clearing compile cache")

c = json.loads(a.config.read_text())
path = Path(c["install_root"]) / "cache" / a.service
if (
    not path.is_absolute()
    or path.is_symlink()
    or path.parent.is_symlink()
    or path.parent.parent.resolve() == Path("/")
):
    raise SystemExit("Use a dedicated absolute install_root with a local cache directory")
if path.exists():
    kept = []
    for child in list(path.iterdir()):
        if child.name in KEEP:
            kept.append(child.name)
            continue
        if child.is_symlink() or child.is_file():
            child.unlink()
        else:
            shutil.rmtree(child)
    note = ("; kept " + ", ".join(sorted(kept))) if kept else ""
    print("Cleared " + str(path) + note + "; DRAM Store contents and HBM are not reset by this operation")
else:
    print("No cache at " + str(path) + "; nothing to clear")
