"""Regression tests for agent failure diagnostics and terminal error surfacing."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from unittest.mock import patch

from src.investigation import cli as investigation_cli
from src.investigation.agent_failure_diagnostics import (
    _MAX_LOG_TAIL_BYTES,
    diagnose_agent_process_failure,
    extract_failure_detail,
    find_agent_log_path,
    read_log_tail_no_follow,
)
from src.investigation.checkpoint_security import redact_sensitive_text
from src.investigation.event_logging import EventLogger
from tests.investigation.test_investigation_cli import CLI, _main_setup, _write_idea_workspace


def test_extract_failure_detail_prefers_structured_errors_and_redacts_secrets() -> None:
    claude_log = "\n".join(
        [
            json.dumps({"type": "system", "subtype": "init", "model": "claude-opus-5-5"}),
            json.dumps(
                {
                    "type": "result",
                    "subtype": "error_during_execution",
                    "is_error": True,
                    "result": "OAuth token has expired. Please run `claude login`.",
                }
            ),
            json.dumps({"type": "usage", "output_tokens": 0}),
        ]
    )
    assert (
        extract_failure_detail(claude_log)
        == "OAuth token has expired. Please run `claude login`."
    )

    nested_error_log = json.dumps(
        {"type": "error", "error": {"type": "authentication_error", "message": "401 Unauthorized"}}
    )
    assert extract_failure_detail(nested_error_log) == "401 Unauthorized"

    wrapper_banner_only = "\n".join(
        [
            "Idea directory: /tmp/idea",
            "Logging to: /tmp/idea/idea_agent_claude_20261125_173932.log",
            "Containerized run: image=agentic-scientist/agent-cli:latest network=bridge",
            "Tokens · idea generation · 0 output · run 5.0k",
        ]
    )
    assert extract_failure_detail(wrapper_banner_only) == ""

    secret_error = "Authentication failed with token sk-ant-secretvalue1234567890abcdef"
    redacted = extract_failure_detail(secret_error)
    assert "sk-ant-secretvalue1234567890abcdef" not in redacted
    assert "<redacted-sensitive-text:" in redacted


def test_redact_sensitive_text_covers_http_auth_cookies_and_oauth_tokens() -> None:
    samples = [
        ("Authorization: Bearer super_secret_bearer_token_12345", "super_secret_bearer_token_12345"),
        ("Authorization: Basic dXNlcjpwYXNzMTIzNDU2", "dXNlcjpwYXNzMTIzNDU2"),
        ("Proxy-Authorization: Basic cHJveHk6c2VjcmV0OTk=", "cHJveHk6c2VjcmV0OTk="),
        ("Cookie: session_id=abc123def456ghi789; theme=dark", "abc123def456ghi789"),
        ("Set-Cookie: sid=xyz987uvw654rst321; HttpOnly", "xyz987uvw654rst321"),
        ("Header failed: Bearer AbCdEfGhIjKlMnOpQrSt1234", "AbCdEfGhIjKlMnOpQrSt1234"),
        ("Google error with ya29.a0AfH6SMB_example_token_1234567890", "ya29.a0AfH6SMB_example_token_1234567890"),
        ("id_token=opaque_id_token_value_123456", "opaque_id_token_value_123456"),
        ('{"oauth_token": "opaque_oauth_value_987654"}', "opaque_oauth_value_987654"),
        ("session_token: opaque_session_value_abcdef", "opaque_session_value_abcdef"),
    ]
    for sample, leaked in samples:
        redacted = redact_sensitive_text(sample)
        assert leaked not in redacted, sample
        assert "<redacted-sensitive-text:" in redacted, sample
    assert "<redacted-sensitive-text:" in extract_failure_detail(
        "HTTP 401 Authorization: Bearer super_secret_bearer_token_12345"
    )


def test_diagnose_agent_process_failure_reads_agent_log_and_rejects_symlinks(tmp_path: Path) -> None:
    workspace = tmp_path / "idea_ws"
    workspace.mkdir()
    agent_log = workspace / "idea_agent_claude_20261125_173932.log"
    agent_log.write_text(
        json.dumps({"type": "system", "subtype": "init"})
        + "\n"
        + json.dumps(
            {
                "type": "result",
                "is_error": True,
                "result": "Failed to authenticate. API Error: 401",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    wrapper_output = (
        f"Idea directory: {workspace}\n"
        f"Logging to: {agent_log}\n"
        "Containerized run: image=test network=bridge\n"
    )

    detail, found_log = diagnose_agent_process_failure(wrapper_output, workspace)
    assert found_log == agent_log
    assert detail == "Failed to authenticate. API Error: 401"

    # Symlinked agent log outside workspace is rejected
    outside = tmp_path / "outside.log"
    outside.write_text("should never be read\n", encoding="utf-8")
    symlink_ws = tmp_path / "symlink_ws"
    symlink_ws.mkdir()
    linked = symlink_ws / "idea_agent_claude_20261125_173932.log"
    linked.symlink_to(outside)

    assert find_agent_log_path(f"Logging to: {linked}\n", symlink_ws) is None
    detail, found_log = diagnose_agent_process_failure(
        f"Logging to: {linked}\ndocker: Error response from daemon: container stopped\n",
        symlink_ws,
    )
    assert found_log is None
    assert detail == "docker: Error response from daemon: container stopped"


def test_read_log_tail_drops_truncated_leading_line_handles_fifo_and_recursion(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "large_ws"
    workspace.mkdir()
    agent_log = workspace / "agent_claude_20261125_174000.log"
    # Giant JSON line whose secret key falls before start_offset, leaving only value bytes at cut point
    pad = "a" * (_MAX_LOG_TAIL_BYTES + 2048)
    chopped_secret = "secret_value_without_key_prefix_9876543210"
    giant_json = json.dumps({"type": "system", "pad": pad, "api_key": chopped_secret})
    tail_event = json.dumps({"type": "usage", "output_tokens": 0})
    agent_log.write_text(giant_json + "\n" + tail_event + "\n", encoding="utf-8")

    tail = read_log_tail_no_follow(agent_log)
    assert chopped_secret not in tail
    assert extract_failure_detail(tail) == ""

    # Single giant line > _MAX_LOG_TAIL_BYTES with no newline returns empty string
    no_newline_log = workspace / "agent_claude_nonl.log"
    no_newline_log.write_text("x" * (_MAX_LOG_TAIL_BYTES + 4096), encoding="utf-8")
    assert read_log_tail_no_follow(no_newline_log) == ""

    # FIFO does not block read_log_tail_no_follow
    fifo_log = workspace / "agent_claude_fifo.log"
    os.mkfifo(fifo_log)
    assert read_log_tail_no_follow(fifo_log) == ""

    # Deeply nested JSON triggering RecursionError does not crash
    deep = "{" * 2000 + "}" * 2000
    assert extract_failure_detail(deep + "\nreal failure line\n") == "real failure line"


def test_wrapper_validation_timeout_and_canonical_workspace_precedence(tmp_path: Path) -> None:
    real_ws = tmp_path / "real_ws"
    real_ws.mkdir()
    link_ws = tmp_path / "link_ws"
    link_ws.symlink_to(real_ws, target_is_directory=True)

    agent_log = real_ws / "idea_agent_claude_20261125_174100.log"
    agent_log.write_text(
        "some earlier stderr noise\n"
        + json.dumps({"type": "result", "subtype": "success", "is_error": False})
        + "\n",
        encoding="utf-8",
    )

    # Non-agent filenames in Logging to: are rejected; symlinked workspace resolves canonically
    other_file = real_ws / "prompt.md"
    other_file.write_text("not a log\n", encoding="utf-8")
    assert find_agent_log_path(f"Logging to: {other_file}\n", real_ws) == agent_log
    assert find_agent_log_path(f"Logging to: {link_ws / agent_log.name}\n", link_ws) == agent_log

    # Post-agent validation error is not shadowed by the agent log
    wrapper_validation = (
        f"Idea directory: {link_ws}\n"
        f"Logging to: {link_ws / agent_log.name}\n"
        "Invalid idea artifacts: missing target_rubrics\n"
    )
    detail, found = diagnose_agent_process_failure(wrapper_validation, link_ws)
    assert found == agent_log
    assert detail == "Invalid idea artifacts: missing target_rubrics"

    # Wrapper timeout is not shadowed by the agent log
    wrapper_timeout = (
        f"Logging to: {agent_log}\n"
        "[wrapper] src/scripts/idea.sh timed out after 3600 seconds; grace=10 seconds; elapsed=3600.1s.\n"
    )
    detail, _ = diagnose_agent_process_failure(wrapper_timeout, real_ws)
    assert "timed out after 3600 seconds" in detail

    # Agent log whose last result succeeded is not misreported as an error when wrapper has only banners
    wrapper_banners = (
        f"Logging to: {agent_log}\n"
        "[wrapper] unmanaged_evaluation_outputs_removed roots=1 bytes=128\n"
    )
    detail, _ = diagnose_agent_process_failure(wrapper_banners, real_ws)
    assert detail == ""

    # Unmanaged-output cleanup banner does not hide an actual agent failure
    failed_log = real_ws / "agent_claude_20261125_174200.log"
    failed_log.write_text(
        json.dumps({"type": "result", "is_error": True, "result": "401 authentication_error"}) + "\n",
        encoding="utf-8",
    )
    wrapper_with_cleanup = (
        f"Logging to: {failed_log}\n"
        "[wrapper] unmanaged_evaluation_outputs_removed roots=2 bytes=512\n"
    )
    detail, found = diagnose_agent_process_failure(wrapper_with_cleanup, real_ws)
    assert found == failed_log
    assert detail == "401 authentication_error"

    # Claude Code auth failures emit subtype="success" with is_error=True; must not be suppressed
    auth_failed_log = real_ws / "agent_claude_20261125_184016.log"
    auth_failed_log.write_text(
        "\n".join(
            [
                json.dumps({"type": "system", "subtype": "init", "apiKeySource": "none"}),
                json.dumps(
                    {
                        "type": "assistant",
                        "error": "authentication_failed",
                        "is_api_error_message": True,
                        "message": {"content": [{"type": "text", "text": "Not logged in · Please run /login"}]},
                    }
                ),
                json.dumps(
                    {
                        "type": "result",
                        "subtype": "success",
                        "is_error": True,
                        "terminal_reason": "api_error",
                        "result": "Not logged in · Please run /login",
                    }
                ),
                "--- final message ---",
                "Not logged in · Please run /login",
                json.dumps({"usage": {"agent": "claude", "outputTokens": 0}}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    detail, found = diagnose_agent_process_failure(f"Logging to: {auth_failed_log}\n", real_ws)
    assert found == auth_failed_log
    assert detail == "Not logged in · Please run /login"


def test_human_renderer_surfaces_detail_and_agent_log_path_on_process_failures(
    tmp_path: Path,
) -> None:
    stream = io.StringIO()
    logger = EventLogger(
        log_format="human",
        verbose=False,
        heartbeat_seconds=0,
        results_dir=tmp_path,
        worker_index=0,
        stream=stream,
        session_id="session-test",
        timestamp_fn=lambda: "2026-11-25T17:39:00.000Z",
    )
    idea_log = tmp_path / "_idea_generation" / "c2" / "wrapper_output.log"
    idea_agent_log = tmp_path / "_idea_generation" / "c2" / "idea_agent_claude_1.log"
    logger.emit(
        "idea_generation_failed",
        cycle=2,
        exit=1,
        reason="idea_generation_exit_nonzero",
        error="OAuth token expired",
        log_path=idea_log,
        agent_log_path=idea_agent_log,
    )
    attempt_log = tmp_path / "ideas" / "01_test" / "wrapper_output.log"
    attempt_agent_log = tmp_path / "ideas" / "01_test" / "agent_claude_1.log"
    logger.emit(
        "attempt_summary",
        cycle=1,
        elapsed="4.9s",
        exit=1,
        combined_score=None,
        correct=None,
        rubric_valid=False,
        attempt_status="fail",
        failure_reason="process",
        process_error="API Error: 401 authentication_error",
        log_path=attempt_log,
        agent_log_path=attempt_agent_log,
    )
    logger.close()

    rendered = stream.getvalue()
    assert "ERROR: idea_generation_exit_nonzero" in rendered
    assert "  detail: OAuth token expired" in rendered
    assert "  log_path: _idea_generation/c2/wrapper_output.log" in rendered
    assert "  agent_log_path: _idea_generation/c2/idea_agent_claude_1.log" in rendered
    assert "  Outcome: FAILED — agent process exited 1" in rendered
    assert "  Detail: API Error: 401 authentication_error" in rendered
    assert "  log_path: ideas/01_test/wrapper_output.log" in rendered
    assert "  agent_log_path: ideas/01_test/agent_claude_1.log" in rendered


def test_campaign_loop_records_agent_log_detail_on_attempt_and_idea_failures(
    tmp_path: Path,
) -> None:
    root = tmp_path / "campaign_diag"
    _, results_dir, cfg = _main_setup(root, max_idea_cycles=2)
    idea_ws = _write_idea_workspace(
        root / "cycle1_idea",
        idea_id="c01_test",
        title="Test idea",
        hypothesis="test",
        plan=["step"],
        rubrics=[{"id": "score", "description": "improve", "type": "metric"}],
        notes="",
    )
    attempt_dir = results_dir / "ideas" / "01_test_idea"
    attempt_dir.mkdir(parents=True)
    attempt_agent_log = attempt_dir / "agent_claude_20261125_173900.log"
    attempt_agent_log.write_text(
        json.dumps({"type": "result", "is_error": True, "result": "OAuth refresh failed"}) + "\n",
        encoding="utf-8",
    )

    def _fake_idea_gen(**kwargs: object) -> investigation_cli.IdeaGenerationResult:
        cycle_index = kwargs["cycle_index"]
        output_dir = Path(str(kwargs["output_dir"]))
        if cycle_index == 1:
            return investigation_cli.IdeaGenerationResult("ok", 0, idea_ws)
        output_dir.mkdir(parents=True, exist_ok=True)
        agent_log = output_dir / "idea_agent_claude_20261125_173930.log"
        agent_log.write_text("Error: invalid_grant refresh token revoked\n", encoding="utf-8")
        return investigation_cli.IdeaGenerationResult(
            f"Logging to: {agent_log}\n", 1, output_dir
        )

    with (
        patch(f"{CLI}.load_config", return_value=cfg),
        patch(f"{CLI}.run_idea_generation", side_effect=_fake_idea_gen),
        patch(
            f"{CLI}.run_single_attempt",
            return_value=investigation_cli.RunAttemptResult(
                f"Logging to: {attempt_agent_log}\n", 1, attempt_dir
            ),
        ),
    ):
        exit_code = investigation_cli.main()

    assert exit_code == 2
    attempt_records = [
        json.loads(line)
        for line in (results_dir / "attempts_history.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert attempt_records[0]["process_error"] == "OAuth refresh failed"
    assert attempt_records[0]["agent_log_path"] == str(attempt_agent_log)

    idea_failures = [
        json.loads(line)
        for line in (results_dir / "idea_generation_failures.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(idea_failures) == 2
    assert idea_failures[0]["detail"] == "Error: invalid_grant refresh token revoked"
    assert idea_failures[0]["agent_log_path"].endswith("idea_agent_claude_20261125_173930.log")
