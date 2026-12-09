"""Bounded, host-trusted deliverable declarations for evaluator outputs."""

from __future__ import annotations

import errno
import json
import os
import re
import stat
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from src.investigation.evaluation_evidence import EVIDENCE_FILENAME

TASK_DELIVERABLES_FILENAME = "task_deliverables.json"
TASK_DELIVERABLES_SCHEMA_VERSION = 1
MAX_DELIVERABLES_MANIFEST_BYTES = 64 * 1024
MAX_PROMOTABLE_DELIVERABLES = 64
MAX_DELIVERABLE_DEPTH = 4
MAX_DELIVERABLE_PATH_LENGTH = 256

_SAFE_DELIVERABLE_COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_MANIFEST_FIELDS = frozenset({"schema_version", "deliverables"})
_DIR_OPEN_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
_FILE_OPEN_FLAGS = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)

# Fixed harness, evaluator, and candidate roots that declared deliverables may never occupy.
RESERVED_DELIVERABLE_ROOTS = frozenset(
    {
        "_results.json",
        "metrics.json",
        "correct.json",
        EVIDENCE_FILENAME,
        "rubric_status.json",
        "harness_evaluate_stdout.log",
        "harness_evaluate_stderr.log",
        "evaluation_manifest.json",
        "evaluation_failure.json",
        "qualification.json",
        "stdout.log",
        "stderr.log",
        "analysis",
        "runs",
        "program_spec.toml",
        "src",
    }
)


def validate_deliverable_path(value: object, *, label: str = "deliverable") -> str:
    """Validate one safe POSIX-relative deliverable file path."""
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    if not value or value != value.strip() or not value.isascii():
        raise ValueError(f"{label} must be a non-empty ASCII relative path without padding")
    if len(value) > MAX_DELIVERABLE_PATH_LENGTH:
        raise ValueError(f"{label} exceeds {MAX_DELIVERABLE_PATH_LENGTH} characters")
    if "\\" in value or value.startswith("/") or value.endswith("/") or "//" in value:
        raise ValueError(f"{label} must be a normalized POSIX relative file path: {value!r}")
    parts = value.split("/")
    if len(parts) > MAX_DELIVERABLE_DEPTH:
        raise ValueError(f"{label} exceeds max depth ({MAX_DELIVERABLE_DEPTH}): {value!r}")
    for part in parts:
        if _SAFE_DELIVERABLE_COMPONENT.fullmatch(part) is None:
            raise ValueError(f"{label} contains an unsafe path component: {value!r}")
    if parts[0] in RESERVED_DELIVERABLE_ROOTS:
        raise ValueError(f"{label} collides with reserved path root {parts[0]!r}: {value!r}")
    return value


def normalize_deliverable_paths(
    paths: Iterable[object], *, label: str = "deliverables"
) -> tuple[str, ...]:
    """Validate, deduplicate-check, overlap-check, and sort deliverable relative paths."""
    validated: list[str] = []
    seen: set[str] = set()
    for index, raw in enumerate(paths):
        if len(validated) >= MAX_PROMOTABLE_DELIVERABLES:
            raise ValueError(
                f"{label} exceeds the maximum of {MAX_PROMOTABLE_DELIVERABLES} declared files"
            )
        normalized = validate_deliverable_path(raw, label=f"{label}[{index}]")
        if normalized in seen:
            raise ValueError(f"{label} contains duplicate path: {normalized!r}")
        seen.add(normalized)
        validated.append(normalized)
    validated.sort()
    parent_dirs = deliverable_parent_dirs(validated)
    overlap = seen.intersection(parent_dirs)
    if overlap:
        raise ValueError(
            f"{label} cannot declare both a file and its parent directory: "
            + ", ".join(sorted(overlap))
        )
    return tuple(validated)


def deliverable_parent_dirs(deliverable_paths: Iterable[str]) -> frozenset[str]:
    """Return every ancestor relative directory implied by normalized deliverable file paths."""
    parents: set[str] = set()
    for relative in deliverable_paths:
        parts = relative.split("/")
        for depth in range(1, len(parts)):
            parents.add("/".join(parts[:depth]))
    return frozenset(parents)


def deliverable_root_names(deliverable_paths: Iterable[str]) -> tuple[str, ...]:
    """Return sorted unique top-level path entries owned by normalized deliverable paths."""
    return tuple(sorted({relative.split("/", 1)[0] for relative in deliverable_paths}))


def reject_overlapping_task_and_bundle(task_source_dir: Path, task_bundle_dir: Path) -> None:
    """Reject task_source_dir overlapping agent-writable task_bundle_dir."""
    resolved_task = task_source_dir.resolve()
    resolved_bundle = task_bundle_dir.resolve()
    if (
        resolved_task == resolved_bundle
        or resolved_task.is_relative_to(resolved_bundle)
        or resolved_bundle.is_relative_to(resolved_task)
    ):
        raise ValueError("task_source_dir must not overlap task_bundle_dir")


def prune_empty_deliverable_dirs(
    results_dir: Path, deliverable_paths: Iterable[str]
) -> None:
    """Remove empty optional deliverable ancestor directories deepest-first."""
    normalized = normalize_deliverable_paths(deliverable_paths)
    for relative in sorted(
        deliverable_parent_dirs(normalized),
        key=lambda item: item.count("/"),
        reverse=True,
    ):
        directory = results_dir / relative
        if directory.is_dir() and not directory.is_symlink():
            try:
                directory.rmdir()
            except OSError as exc:
                if exc.errno not in {errno.ENOTEMPTY, errno.ENOENT}:
                    raise


def _validate_internal_relative_path(relative: str) -> tuple[str, ...]:
    """Validate an internal relative POSIX file path before descriptor traversal."""
    if (
        not isinstance(relative, str)
        or not relative
        or not relative.isascii()
        or "\\" in relative
        or relative.startswith("/")
        or relative.endswith("/")
        or "//" in relative
    ):
        raise ValueError(f"unsafe relative file path: {relative!r}")
    parts = tuple(relative.split("/"))
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"unsafe relative file path: {relative!r}")
    return parts


def _open_optional_regular_fd(root: Path, relative: str) -> int | None:
    """Open an optional regular file under root without following any symlinks."""
    parts = _validate_internal_relative_path(relative)
    current_fd = os.open(root, _DIR_OPEN_FLAGS)
    try:
        for part in parts[:-1]:
            try:
                next_fd = os.open(part, _DIR_OPEN_FLAGS, dir_fd=current_fd)
            except FileNotFoundError:
                return None
            except OSError as exc:
                if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
                    metadata = os.stat(part, dir_fd=current_fd, follow_symlinks=False)
                    if stat.S_ISLNK(metadata.st_mode):
                        raise RuntimeError(f"sandbox produced unsafe output: {relative}") from exc
                    raise RuntimeError(f"sandbox produced unexpected output: {relative}") from exc
                raise
            os.close(current_fd)
            current_fd = next_fd
        leaf = parts[-1]
        try:
            leaf_fd = os.open(leaf, _FILE_OPEN_FLAGS, dir_fd=current_fd)
        except FileNotFoundError:
            return None
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise RuntimeError(f"sandbox produced unsafe output: {relative}") from exc
            if exc.errno == errno.EISDIR:
                raise RuntimeError(f"sandbox produced unexpected output: {relative}") from exc
            raise
    finally:
        os.close(current_fd)
    return leaf_fd


def _open_exclusive_dest_fd(destination_root: Path, relative: str) -> tuple[int, str, int]:
    """Create parent dirs under destination_root and open a new file with O_EXCL | O_NOFOLLOW."""
    parts = _validate_internal_relative_path(relative)
    current_fd = os.open(destination_root, _DIR_OPEN_FLAGS)
    try:
        for part in parts[:-1]:
            try:
                os.mkdir(part, 0o755, dir_fd=current_fd)
            except FileExistsError:
                pass
            next_fd = os.open(part, _DIR_OPEN_FLAGS, dir_fd=current_fd)
            os.close(current_fd)
            current_fd = next_fd
        descriptor = os.open(
            parts[-1],
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
            0o644,
            dir_fd=current_fd,
        )
    except BaseException:
        os.close(current_fd)
        raise
    return current_fd, parts[-1], descriptor


def read_optional_regular_file(root: Path, relative: str, *, max_bytes: int) -> bytes | None:
    """Descriptor-safely read an optional regular file under root without following symlinks.

    Returns ``None`` when the leaf or any intermediate directory does not exist.
    Raises ``RuntimeError`` when any component is a symlink, a non-directory ancestor,
    a non-regular leaf, or when the file exceeds ``max_bytes``.
    """
    if max_bytes < 0:
        raise RuntimeError("sandbox output exceeds the 64 MiB promotion limit")
    leaf_fd = _open_optional_regular_fd(root, relative)
    if leaf_fd is None:
        return None
    try:
        metadata = os.fstat(leaf_fd)
        if stat.S_ISDIR(metadata.st_mode):
            raise RuntimeError(f"sandbox produced unexpected output: {relative}")
        if not stat.S_ISREG(metadata.st_mode):
            raise RuntimeError(f"sandbox produced unsafe output: {relative}")
        if metadata.st_size > max_bytes:
            raise RuntimeError("sandbox output exceeds the 64 MiB promotion limit")
        chunks: list[bytes] = []
        total = 0
        while chunk := os.read(leaf_fd, min(1024 * 1024, max_bytes + 1 - total)):
            chunks.append(chunk)
            total += len(chunk)
            if total > max_bytes:
                raise RuntimeError("sandbox output exceeds the 64 MiB promotion limit")
        return b"".join(chunks)
    finally:
        os.close(leaf_fd)


def write_exclusive_file(
    destination_root: Path, relative: str, payload: bytes | memoryview
) -> None:
    """Descriptor-safely create a new regular file under destination_root without symlinks."""
    parent_fd, leaf_name, descriptor = _open_exclusive_dest_fd(destination_root, relative)
    try:
        view = memoryview(payload)
        while view:
            written = os.write(descriptor, view)
            view = view[written:]
    except BaseException:
        os.close(descriptor)
        try:
            os.unlink(leaf_name, dir_fd=parent_fd)
        except OSError:
            pass
        os.close(parent_fd)
        raise
    os.close(descriptor)
    os.close(parent_fd)


def copy_optional_regular_file(
    source_root: Path,
    destination_root: Path,
    relative: str,
    *,
    max_bytes: int,
) -> int | None:
    """Stream an optional regular file from source_root to destination_root without symlinks.

    Returns the number of bytes copied, or ``None`` if the file does not exist.
    """
    if max_bytes < 0:
        raise RuntimeError("sandbox output exceeds the 64 MiB promotion limit")
    source_fd = _open_optional_regular_fd(source_root, relative)
    if source_fd is None:
        return None
    try:
        metadata = os.fstat(source_fd)
        if stat.S_ISDIR(metadata.st_mode):
            raise RuntimeError(f"sandbox produced unexpected output: {relative}")
        if not stat.S_ISREG(metadata.st_mode):
            raise RuntimeError(f"sandbox produced unsafe output: {relative}")
        if metadata.st_size > max_bytes:
            raise RuntimeError("sandbox output exceeds the 64 MiB promotion limit")
        parent_fd, leaf_name, dest_fd = _open_exclusive_dest_fd(destination_root, relative)
        total = 0
        try:
            while chunk := os.read(source_fd, min(1024 * 1024, max_bytes + 1 - total)):
                total += len(chunk)
                if total > max_bytes:
                    raise RuntimeError("sandbox output exceeds the 64 MiB promotion limit")
                view = memoryview(chunk)
                while view:
                    written = os.write(dest_fd, view)
                    view = view[written:]
        except BaseException:
            os.close(dest_fd)
            try:
                os.unlink(leaf_name, dir_fd=parent_fd)
            except OSError:
                pass
            os.close(parent_fd)
            raise
        os.close(dest_fd)
        os.close(parent_fd)
        return total
    finally:
        os.close(source_fd)


def promoted_deliverables_in_dir(
    results_dir: Path, deliverable_paths: Iterable[str]
) -> tuple[str, ...]:
    """Return sorted declared deliverables present as non-symlink regular files in results_dir."""
    normalized = normalize_deliverable_paths(deliverable_paths)
    present: list[str] = []
    for relative in normalized:
        current = results_dir
        parts = relative.split("/")
        exists = True
        for part in parts[:-1]:
            current = current / part
            if current.is_symlink() or not current.is_dir():
                exists = False
                break
        if not exists:
            continue
        leaf = current / parts[-1]
        if not leaf.is_symlink() and leaf.is_file():
            present.append(relative)
    return tuple(present)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    mapping: dict[str, Any] = {}
    for key, value in pairs:
        if key in mapping:
            raise ValueError(f"duplicate JSON key in deliverables manifest: {key}")
        mapping[key] = value
    return mapping


def load_deliverables_manifest(manifest_path: Path) -> tuple[str, ...]:
    """Load and strictly validate a host-owned task_deliverables.json manifest."""
    try:
        descriptor = os.open(manifest_path, _FILE_OPEN_FLAGS)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"deliverables manifest must not be a symlink: {manifest_path}") from exc
        raise ValueError(f"failed to open deliverables manifest: {manifest_path}") from exc
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise ValueError(f"deliverables manifest must be a regular file: {manifest_path}")
        if metadata.st_size > MAX_DELIVERABLES_MANIFEST_BYTES:
            raise ValueError(
                f"deliverables manifest exceeds {MAX_DELIVERABLES_MANIFEST_BYTES} bytes"
            )
        chunks: list[bytes] = []
        total = 0
        while chunk := os.read(
            descriptor, min(64 * 1024, MAX_DELIVERABLES_MANIFEST_BYTES + 1 - total)
        ):
            chunks.append(chunk)
            total += len(chunk)
            if total > MAX_DELIVERABLES_MANIFEST_BYTES:
                raise ValueError(
                    f"deliverables manifest exceeds {MAX_DELIVERABLES_MANIFEST_BYTES} bytes"
                )
        raw = b"".join(chunks)
    finally:
        os.close(descriptor)
    try:
        payload = json.loads(raw.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"invalid deliverables manifest JSON: {manifest_path}") from exc
    if not isinstance(payload, dict):
        raise ValueError("deliverables manifest must be a JSON object")
    missing = _MANIFEST_FIELDS - payload.keys()
    unexpected = payload.keys() - _MANIFEST_FIELDS
    if missing:
        raise ValueError(f"deliverables manifest missing field(s): {', '.join(sorted(missing))}")
    if unexpected:
        raise ValueError(
            f"deliverables manifest has unexpected field(s): {', '.join(sorted(unexpected))}"
        )
    version = payload["schema_version"]
    if type(version) is not int or version != TASK_DELIVERABLES_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported deliverables manifest schema_version={version!r}; "
            f"expected {TASK_DELIVERABLES_SCHEMA_VERSION}"
        )
    raw_deliverables = payload["deliverables"]
    if not isinstance(raw_deliverables, list):
        raise ValueError("deliverables manifest 'deliverables' must be an array")
    return normalize_deliverable_paths(raw_deliverables, label="deliverables")


def load_task_deliverables(task_source_dir: Path) -> tuple[str, ...]:
    """Load host-trusted deliverable paths from task_contract.json or task_deliverables.json."""
    from src.investigation.task_contract import (
        TASK_CONTRACT_FILENAME,
        TaskContractError,
        load_task_contract,
    )

    contract_path = task_source_dir / TASK_CONTRACT_FILENAME
    manifest_path = task_source_dir / TASK_DELIVERABLES_FILENAME
    has_contract = contract_path.exists() or contract_path.is_symlink()
    has_manifest = manifest_path.exists() or manifest_path.is_symlink()
    if has_contract:
        if has_manifest:
            raise ValueError(
                "contracted tasks must declare deliverables in task_contract.json, "
                f"not {TASK_DELIVERABLES_FILENAME}"
            )
        try:
            contract = load_task_contract(contract_path)
        except TaskContractError as exc:
            raise ValueError(f"invalid task contract for deliverables: {exc}") from exc
        return contract.evaluators.deliverables
    if has_manifest:
        return load_deliverables_manifest(manifest_path)
    return ()
