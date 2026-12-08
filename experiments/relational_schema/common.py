"""Small, dependency-free integrity and persistence helpers."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any, Iterable

from . import STUDY_ID

ROOT = Path(__file__).resolve().parents[2]
_ACTIVE_STUDY = ROOT / ".ai" / "research" / "studies" / STUDY_ID
_ARCHIVED_STUDY = ROOT / ".ai" / "research" / "archive" / STUDY_ID
STUDY = _ACTIVE_STUDY if _ACTIVE_STUDY.exists() else _ARCHIVED_STUDY


class IntegrityError(RuntimeError):
    """A frozen scientific or execution invariant was violated."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise IntegrityError(message)


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def append_jsonl(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()


def load_configs() -> tuple[dict, dict, dict]:
    directory = STUDY / "configs"
    return tuple(read_json(directory / name) for name in ("base.json", "prompts.json", "sweep.json"))


def source_hash() -> str:
    base, prompts, sweep = load_configs()
    return digest({"base": base, "prompts": prompts, "sweep": sweep})


def implementation_hash() -> str:
    paths = sorted((ROOT / "experiments" / "relational_schema").glob("*.py"))
    paths += sorted(p for p in (ROOT / "scripts" / "slurm" / "relational_schema").glob("*") if p.is_file())
    return digest({str(path.relative_to(ROOT)): file_hash(path) for path in paths})


def git_commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def git_clean(paths: Iterable[str] | None = None) -> bool:
    command = ["git", "status", "--porcelain"]
    if paths:
        command += ["--", *paths]
    return not subprocess.check_output(command, cwd=ROOT, text=True).strip()


def manifest(root: Path, exclude: Iterable[str] = ()) -> list[dict]:
    excluded = set(exclude)
    rows = []
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.name not in excluded and not p.name.endswith(".tmp")):
        rows.append({"path": str(path.relative_to(root)), "bytes": path.stat().st_size, "sha256": file_hash(path)})
    return rows


def verify_manifest(root: Path, rows: list[dict]) -> None:
    for row in rows:
        path = root / row["path"]
        require(path.is_file(), f"Missing artifact: {path}")
        require(path.stat().st_size == row["bytes"], f"Artifact size changed: {path}")
        require(file_hash(path) == row["sha256"], f"Artifact hash changed: {path}")


@contextmanager
def writer_lease(root: Path):
    """One process may mutate a run/output root at a time."""
    import fcntl

    root.mkdir(parents=True, exist_ok=True)
    lock = (root / ".writer.lock").open("a")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        lock.close()
        raise IntegrityError(f"Another writer owns {root}") from exc
    try:
        yield
    finally:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()


def opaque(prefix: str, namespace: str, index: int, width: int = 12) -> str:
    token = hashlib.sha256(f"{STUDY_ID}|{namespace}|{prefix}|{index}".encode()).hexdigest()[:width]
    return f"{prefix}_{token}"
