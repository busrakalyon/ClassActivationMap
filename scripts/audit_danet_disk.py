"""Read-only Ubuntu disk/RAM snapshot and IMD2020 cleanup review. Never deletes."""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path


def imd_name(value):
    return bool(re.search(r"imd[-_ ]?2020|imd2020_real_life", value, re.I))


def processes(roots):
    observations, unreadable = [], 0
    for proc in Path("/proc").iterdir():
        if not proc.name.isdecimal() or int(proc.name) == os.getpid():
            continue
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            args = (proc / "cmdline").read_bytes().decode(errors="replace").split("\0")
            cwd = (proc / "cwd").readlink()
            files = []
            for fd in (proc / "fd").iterdir():
                try:
                    files.append(str(fd.readlink()).removesuffix(" (deleted)"))
                except FileNotFoundError:
                    continue
            relevant = [str(path) for path in (cwd, *files) if Path(path).is_absolute()
                        and any(Path(path).is_relative_to(root) for root in roots)]
            if relevant or any(imd_name(arg) for arg in args):
                observations.append((proc.name, (proc / "comm").read_text().strip(), relevant,
                                     any(imd_name(text) for text in (*args, *relevant))))
        except (FileNotFoundError, ProcessLookupError):
            continue
        except OSError:
            unreadable += 1
    return observations, unreadable


def size(path):
    return int(subprocess.check_output(["du", "-s", "-x", "-B1", "--", str(path)], text=True).split(maxsplit=1)[0])


def snapshot(repo, data):
    results = repo / "results"
    mcg = results / "06_shared_sop/mcg_reconstructed"
    subprocess.run(["df", "-h", "--", str(repo), str(data)], check=True)
    subprocess.run(["free", "-h"], check=True)
    for folder in (results, results / "01_shared_training/checkpoints",
                   results / "01_balanced_training/checkpoints", mcg, data):
        if folder.is_dir() and not folder.is_symlink() and folder.resolve() == folder:
            print(f"\nLargest entries: {folder}", flush=True)
            measured = subprocess.check_output(["du", "-a", "-x", "-B1", "-d", "1", "--", str(folder)], text=True)
            print("\n".join(sorted(measured.splitlines(), key=lambda line: int(line.split(maxsplit=1)[0]),
                                   reverse=True)[:16]), flush=True)
        else:
            print(f"Missing or linked (not audited): {folder}", flush=True)
    open_processes, unreadable = processes((repo, data))
    print("\nOwn processes with project/data handles (PID, program, IMD2020 indication):")
    for pid, program, _, is_imd in open_processes:
        print(pid, program, is_imd)
    print(f"Inaccessible own process records: {unreadable}")
    active = any(entry[3] for entry in open_processes)
    print("IMD2020:", "activity detected" if active else "no matching activity observed; not proof a job has stopped")
    print("\nReview only (allocated bytes; empty reclaim does not authorize deletion):")
    def open_under(path):
        return any(Path(handle) == path or Path(handle).is_relative_to(path)
                   for _, _, handles, _ in open_processes for handle in handles)

    for path in data.iterdir():
        if (imd_name(path.name) and path.is_file() and not path.is_symlink()
                and path.lstat().st_uid == os.getuid()):
            status = ("in use / uncertain" if open_under(path) or active or unreadable
                      else "possible top-level copy — verify provenance and redundancy")
            print(f"{size(path)}\t{path}\t{status}", flush=True)
    for root in (results, data / "downloads", data / "archives", Path.home() / "edgecam_archive"):
        if not root.is_dir() or root.resolve() != root or root.stat().st_uid != os.getuid():
            continue
        for directory, dirs, names in os.walk(root, followlinks=False):
            current = Path(directory)
            dirs[:] = [name for name in dirs if name not in {".git", ".venv"}
                       and not (current / name).is_symlink()
                       and (current / name).lstat().st_uid == os.getuid()]
            for name in [*dirs, *names]:
                path = current / name
                staging = path.is_dir() and (name == ".mcg_work" or ".pending." in name)
                if (not (imd_name(name) or staging) or path.is_symlink()
                        or path.lstat().st_uid != os.getuid()):
                    continue
                # Scope to recognizable scratch/staging or potential archives.
                # Treat broader result dirs as inventory; they may contain permanent metrics.
                scratch = any(part == ".mcg_work" or ".pending." in part for part in path.parts)
                archive = path.is_file() and name.lower().endswith((".zip", ".7z", ".tar", ".tar.gz", ".tgz"))
                used = open_under(path)
                status = ("in use / uncertain" if used or active or unreadable else
                          "scratch/partial — confirm no resume or future use" if scratch else
                          "archive — confirm redundant copy" if archive else "inventory only — may contain permanent results")
                print(f"{size(path)}\t{path}\t{status}", flush=True)
    print("Authorized reclaim: 0 bytes. No files were removed. Paths can be nested; do not sum inventory sizes.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--data", type=Path, default=Path.home() / "edgecam_data")
    args = parser.parse_args()
    if not sys.platform.startswith("linux"):
        parser.error("Run directly on the Ubuntu host")
    for scope in (args.repo, args.data):
        if (not scope.is_dir() or scope.absolute() != scope.resolve() or scope.stat().st_uid != os.getuid()
                or not scope.is_relative_to(Path.home()) or scope == Path.home()):
            parser.error(f"Expected a nonlinked directory under your home: {scope}")
    snapshot(args.repo, args.data)


if __name__ == "__main__":
    main()
