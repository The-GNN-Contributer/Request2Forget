from __future__ import annotations
import hashlib
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile


def validate_code_lock(code_lock: dict) -> None:
    if not isinstance(code_lock, dict) or not code_lock:
        raise ValueError("The scientific-source lock must be a nonempty object.")
    for name, digest in code_lock.items():
        if (not isinstance(name, str) or not name.endswith(".py")
                or PurePosixPath(name).name != name or "\\" in name
                or ":" in name or not isinstance(digest, str)
                or re.fullmatch(r"[0-9a-f]{64}", digest) is None):
            raise ValueError("Invalid scientific-source lock entry.")


def locked_source_directory(project: Path, run: Path, code_lock: dict) -> Path:
    validate_code_lock(code_lock)
    snapshot = run / "provenance/executable_source"
    candidates = [snapshot]
    if snapshot.is_dir() and not snapshot.is_symlink():
        candidates.extend(sorted(snapshot.iterdir()))
    candidates.append(project / "request2forget")
    if project.is_dir():
        candidates.extend(sorted(project.iterdir()))
    seen = set()
    for directory in candidates:
        if directory in seen or directory.is_symlink() or not directory.is_dir():
            continue
        seen.add(directory)
        files = {path.name: path for path in directory.glob("*.py")}
        if set(files) != set(code_lock) or any(path.is_symlink() for path in files.values()):
            continue
        if all(hashlib.sha256(files[name].read_bytes()).hexdigest() == digest
               for name, digest in code_lock.items()):
            return directory
    raise RuntimeError("No scientific-source directory matches the run's exact code lock. "
                       "Supply its original source snapshot; do not replace its code lock.")


def locked_archive_prefix(archive: ZipFile, code_lock: dict) -> str:
    validate_code_lock(code_lock)
    names = archive.namelist()
    if len(names) != len(set(names)):
        raise ValueError("Duplicate archive members prevent unambiguous source verification.")
    prefixes = {str(PurePosixPath(name).parent) + "/" for name in names
                if name.startswith("source/") and PurePosixPath(name).name in code_lock}
    matches = []
    for prefix in sorted(prefixes):
        files = {name[len(prefix):] for name in names if name.startswith(prefix)
                 and "/" not in name[len(prefix):] and name.endswith(".py")}
        if files != set(code_lock):
            continue
        if all(hashlib.sha256(archive.read(prefix + name)).hexdigest() == digest
               for name, digest in code_lock.items()):
            matches.append(prefix)
    if len(matches) != 1:
        raise ValueError("Expected one archived scientific-source directory matching every locked hash; "
                         f"found {len(matches)}.")
    return matches[0]
