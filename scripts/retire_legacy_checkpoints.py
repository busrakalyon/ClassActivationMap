"""Plan or explicitly apply an audited deletion of legacy training checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
from pathlib import Path

from hybrid_inputs import read_json, require_fields
from run_balanced_benchmark import BALANCED, LEGACY, OUTPUT, RESULTS, checkpoint_series

from edge_finer_research.data.manifest import sha256_file
from edge_finer_research.reporting.provenance import atomic_json, fingerprint, report_lock


def balanced_proof():
    paths = checkpoint_series(BALANCED)
    sha = [sha256_file(path) for path in paths]
    expected = {"checkpoint_sha256": sha, "checkpoint_dir": str(BALANCED), "checkpoint_count": 100,
                "checkpoint_set_sha256": fingerprint(sha), "shared_results_root": str(RESULTS),
                "legacy_checkpoint_files_required": False}
    require_fields(read_json(OUTPUT / "00_metadata/balanced_checkpoint_contract.json"), expected, "Balanced launcher")
    reference = OUTPUT / "02_edgecam/casia_v2_val"
    require_fields(read_json(reference / "run_metadata.json"), {
        "status": "completed", "checkpoint_paths": [str(path) for path in paths], "checkpoint_sha256": sha,
        "checkpoint_epochs": list(range(1, 101)), "samples": 901, "split": "val",
    }, "Balanced validation reference")
    require_fields(read_json(reference / "completed.json"),
                   {"status": "completed", "total_epochs": 100, "samples": 901}, "Balanced validation completion")
    return fingerprint(sha)


def eligible(name):
    return name == "best_validation_f1.pt" or bool(re.fullmatch(r"epoch_\d+\.pt", name))


def old_inventory(root):
    if not root.is_dir() or root != root.resolve():
        raise ValueError(f"Legacy directory is missing or linked: {root}")
    if root == BALANCED or root.is_relative_to(BALANCED) or BALANCED.is_relative_to(root):
        raise ValueError("Legacy and balanced checkpoint locations overlap")
    files = []
    for path in sorted(root.iterdir()):
        if path.match("epoch_*.pt") and not eligible(path.name):
            raise ValueError(f"Unexpected epoch filename; review before cleanup: {path}")
        if eligible(path.name):
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError(f"Non-regular or linked legacy file: {path}")
            files.append({"name": path.name, "path": str(path), "bytes": info.st_size, "sha256": sha256_file(path)})
    return files


def inventory_at(fd, record):
    name = record["name"]
    if not eligible(name) or Path(name).name != name:
        raise ValueError(f"Unexpected deletion target: {name}")
    with os.fdopen(os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd), "rb") as stream:
        info = os.fstat(stream.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != record["bytes"]
                or hashlib.file_digest(stream, "sha256").hexdigest() != record["sha256"]):
            raise ValueError(f"Legacy target changed since planning: {name}")
    return info


def apply_confirmed(plan):
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Legacy checkpoint deletion is Ubuntu/Linux only")
    fd = os.open(LEGACY, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY)
    removed = []
    try:
        infos = {entry["name"]: inventory_at(fd, entry) for entry in plan["files"]}
        if LEGACY != LEGACY.resolve() or not os.path.samestat(os.fstat(fd), LEGACY.stat()):
            raise ValueError("Legacy directory changed while verifying")
        for entry in plan["files"]:
            name = entry["name"]
            current = os.stat(name, dir_fd=fd, follow_symlinks=False)
            previous = infos[name]
            if not os.path.samestat(current, previous) or current.st_ctime_ns != previous.st_ctime_ns:
                raise ValueError(f"Deletion target changed: {name}")
            os.unlink(name, dir_fd=fd)
            removed.append(entry)
    finally:
        os.close(fd)
        # Keep a receipt even if the operation was interrupted after some unlinks.
        return_path = OUTPUT / "00_metadata" / f"legacy_checkpoint_cleanup_{fingerprint(plan)[:16]}.json"
        atomic_json(return_path, {"plan_sha256": fingerprint(plan), "removed": removed,
                                 "total_removed_bytes": sum(entry["bytes"] for entry in removed),
                                 "completed": len(removed) == len(plan["files"])})
    return return_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", type=Path, help="Write inventory only")
    mode.add_argument("--apply", type=Path, help="Delete exactly the verified files in this plan")
    parser.add_argument("--confirm-sha256")
    args = parser.parse_args()
    directory = OUTPUT / "00_metadata"
    path = (args.plan or args.apply).absolute()
    if (path.suffix != ".json" or not path.is_relative_to(directory) or path != path.resolve()
            or path.parent != directory or not path.name.startswith("legacy_checkpoint_plan")):
        parser.error(f"Use {directory}/legacy_checkpoint_plan*.json")
    if args.apply and (not args.confirm_sha256 or not sys.platform.startswith("linux")):
        parser.error("--apply requires Linux and --confirm-sha256 from the reviewed plan")
    with report_lock(directory / ".balanced_benchmark.lock"):
        proof = balanced_proof()
        files = old_inventory(LEGACY)
        plan = {"version": 1, "legacy_checkpoint_directory": str(LEGACY), "balanced_checkpoint_directory": str(BALANCED),
                "balanced_checkpoint_set_sha256": proof, "files": files, "total_bytes": sum(file["bytes"] for file in files)}
        if args.plan:
            if path.exists():
                raise FileExistsError(path)
            atomic_json(path, plan)
            print(json.dumps({"plan": str(path), "files": len(files), "total_bytes": plan["total_bytes"],
                              "plan_file_sha256": sha256_file(path), "removed": 0}, indent=2))
        else:
            if sha256_file(path) != args.confirm_sha256 or read_json(path) != plan:
                raise ValueError("Plan digest or checkpoint inventories changed; create and review a new plan")
            print(apply_confirmed(plan))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
