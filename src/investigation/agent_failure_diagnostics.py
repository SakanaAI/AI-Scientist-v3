"""Safe, bounded failure-detail extraction from wrapper and agent logs."""

from __future__ import annotations

import json
import os
import re
import stat
from pathlib import Path
from typing import Any

from .checkpoint_security import redact_sensitive_text

_MAX_LOG_TAIL_BYTES = 64 * 1024
_DEFAULT_MAX_DETAIL_CHARS = 300
_LOGGING_TO_RE = re.compile(r"^Logging to:\s*(.+?)\s*$")
_WRAPPER_BANNER_PREFIXES = (
    "Idea directory:",
    "Experiment directory:",
    "Agent config directory:",
    "Logging to:",
    "Latest run manifest:",
    "Max program evals per attempt:",
    "Harness evaluated attempt:",
    "Agent model override:",
    "Agent reasoning effort override:",
    "Containerized run:",
    "Container home directory:",
    "Container session:",
    "Container env file:",
    "Tokens ·",
    "[wrapper] unmanaged_evaluation_outputs_removed",
)


def _is_regular_in_directory(candidate: Path, workspace_root: Path) -> bool:
    try:
        if candidate.is_symlink():
            return False
        if candidate.parent.resolve() != workspace_root:
            return False
        return stat.S_ISREG(candidate.lstat().st_mode)
    except OSError:
        return False


def find_agent_log_path(wrapper_output: str, workspace: Path | None) -> Path | None:
    """Locate the regular agent log file created directly inside ``workspace``."""
    if workspace is None:
        return None
    try:
        workspace_root = workspace.resolve()
    except OSError:
        return None
    if not workspace_root.is_dir():
        return None

    for line in wrapper_output.splitlines():
        match = _LOGGING_TO_RE.match(line.strip())
        if not match:
            continue
        candidate = Path(match.group(1))
        if not (
            candidate.name.endswith(".log")
            and candidate.name.startswith(("idea_agent_", "agent_"))
        ):
            continue
        if _is_regular_in_directory(candidate, workspace_root):
            return workspace_root / candidate.name

    candidates: list[tuple[int, str, Path]] = []
    try:
        entries = list(os.scandir(workspace_root))
    except OSError:
        return None
    for entry in entries:
        name = entry.name
        if not name.endswith(".log"):
            continue
        if not (name.startswith("idea_agent_") or name.startswith("agent_")):
            continue
        try:
            metadata = entry.stat(follow_symlinks=False)
        except OSError:
            continue
        if not stat.S_ISREG(metadata.st_mode):
            continue
        candidates.append((metadata.st_mtime_ns, name, Path(entry.path)))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][2]


def read_log_tail_no_follow(path: Path, *, max_bytes: int = _MAX_LOG_TAIL_BYTES) -> str:
    """Read at most ``max_bytes`` from the end of a regular non-symlink log file."""
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)
    file_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    parent_fd = -1
    file_fd = -1
    try:
        parent_fd = os.open(path.parent, dir_flags)
        file_fd = os.open(path.name, file_flags, dir_fd=parent_fd)
        metadata = os.fstat(file_fd)
        if not stat.S_ISREG(metadata.st_mode):
            return ""
        start_offset = max(0, metadata.st_size - max_bytes)
        if start_offset:
            os.lseek(file_fd, start_offset, os.SEEK_SET)
        chunks: list[bytes] = []
        remaining = max_bytes
        while remaining > 0:
            chunk = os.read(file_fd, min(8192, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
        if start_offset > 0:
            newline_index = raw.find(b"\n")
            if newline_index < 0:
                return ""
            raw = raw[newline_index + 1 :]
        return raw.decode("utf-8", errors="replace")
    except OSError:
        return ""
    finally:
        if file_fd >= 0:
            os.close(file_fd)
        if parent_fd >= 0:
            os.close(parent_fd)


def _first_nonempty_str(values: list[Any]) -> str:
    for item in values:
        if isinstance(item, str) and item.strip():
            return item.strip()
        if isinstance(item, dict):
            for key in ("message", "detail", "error"):
                nested = item.get(key)
                if isinstance(nested, str) and nested.strip():
                    return nested.strip()
    return ""


def _extract_json_error(record: dict[str, Any]) -> str:
    is_error = record.get("is_error") is True
    record_type = str(record.get("type") or "").strip().lower()
    subtype = str(record.get("subtype") or "").strip().lower()
    has_error_marker = (
        is_error
        or record_type == "error"
        or record_type.endswith(".error")
        or subtype.startswith("error")
        or record.get("error") not in (None, "", False)
    )
    if not has_error_marker:
        return ""

    result = record.get("result")
    if isinstance(result, str) and result.strip() and (is_error or subtype.startswith("error")):
        return result.strip()

    errors = record.get("errors")
    if isinstance(errors, list):
        extracted = _first_nonempty_str(errors)
        if extracted:
            return extracted

    error_field = record.get("error")
    if isinstance(error_field, str) and error_field.strip():
        return error_field.strip()
    if isinstance(error_field, dict):
        for key in ("message", "detail", "type"):
            nested = error_field.get(key)
            if isinstance(nested, str) and nested.strip():
                return nested.strip()

    message = record.get("message")
    if isinstance(message, str) and message.strip():
        return message.strip()
    if isinstance(message, dict):
        for key in ("error", "message", "detail"):
            nested = message.get(key)
            if isinstance(nested, str) and nested.strip():
                return nested.strip()

    return subtype if subtype.startswith("error") else ""


def _sanitize_detail(value: str, *, max_chars: int = _DEFAULT_MAX_DETAIL_CHARS) -> str:
    collapsed = " ".join(value.split())
    if not collapsed:
        return ""
    redacted = redact_sensitive_text(collapsed)
    if len(redacted) <= max_chars:
        return redacted
    return redacted[: max_chars - 1].rstrip() + "…"


def extract_failure_detail(text: str, *, max_chars: int = _DEFAULT_MAX_DETAIL_CHARS) -> str:
    """Return one concise, credential-redacted diagnostic line from failure output."""
    if not text:
        return ""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""

    # Pass 1: prefer structured error payloads emitted by agent CLIs / headless.
    for line in reversed(lines):
        if not (line.startswith("{") and line.endswith("}")):
            continue
        try:
            parsed = json.loads(line)
        except (json.JSONDecodeError, RecursionError):
            continue
        if not isinstance(parsed, dict):
            continue
        extracted = _extract_json_error(parsed)
        if extracted:
            return _sanitize_detail(extracted, max_chars=max_chars)

    # Pass 2: fall back to the last plain-text diagnostic line (skipping setup banners).
    for line in reversed(lines):
        if line.startswith("{") and line.endswith("}"):
            try:
                if isinstance(json.loads(line), dict):
                    continue
            except (json.JSONDecodeError, RecursionError):
                pass
        if any(line.startswith(prefix) for prefix in _WRAPPER_BANNER_PREFIXES):
            continue
        return _sanitize_detail(line, max_chars=max_chars)

    return ""


def _last_result_succeeded(text: str) -> bool:
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if not (stripped.startswith("{") and stripped.endswith("}")):
            continue
        try:
            parsed = json.loads(stripped)
        except (json.JSONDecodeError, RecursionError):
            continue
        if not isinstance(parsed, dict):
            continue
        if str(parsed.get("type") or "").strip().lower() != "result":
            continue
        subtype = str(parsed.get("subtype") or "").strip().lower()
        if (
            parsed.get("is_error") is True
            or parsed.get("error") not in (None, "", False)
            or subtype.startswith("error")
        ):
            return False
        return parsed.get("is_error") is False or subtype == "success"
    return False


def diagnose_agent_process_failure(
    wrapper_output: str,
    workspace: Path | None,
    *,
    max_chars: int = _DEFAULT_MAX_DETAIL_CHARS,
) -> tuple[str, Path | None]:
    """Extract a redacted failure detail from wrapper output or the agent log."""
    agent_log_path = find_agent_log_path(wrapper_output, workspace)
    wrapper_detail = extract_failure_detail(wrapper_output, max_chars=max_chars)
    if wrapper_detail:
        return wrapper_detail, agent_log_path
    if agent_log_path is not None:
        agent_tail = read_log_tail_no_follow(agent_log_path)
        if not _last_result_succeeded(agent_tail):
            detail = extract_failure_detail(agent_tail, max_chars=max_chars)
            if detail:
                return detail, agent_log_path
    return "", agent_log_path
