"""Unit and security regression tests for evaluator-exported deliverable promotion."""

from __future__ import annotations

import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from unittest.mock import patch

import pytest

from src.investigation.evaluator_tree import managed_evaluator_tree_digest
from src.investigation.harness_eval import (
    SealedHarnessConfig,
    bootstrap_native_incumbent,
    run_harness_evaluation,
)
from src.investigation.harness_incumbent import seed_matches_validated_baseline
from src.investigation.program_clone import clone_program_dir
from src.investigation.task_contract import TaskContractError, load_task_contract
from src.investigation.task_contract_lint import task_contract_preflight_findings
from src.pipeline.downstream_selection import _code_excludes
from src.variants_pipeline import sandbox_outputs, sandbox_runner
from src.variants_pipeline.deliverables import (
    MAX_DELIVERABLES_MANIFEST_BYTES,
    MAX_PROMOTABLE_DELIVERABLES,
    TASK_DELIVERABLES_FILENAME,
    load_deliverables_manifest,
    load_task_deliverables,
    normalize_deliverable_paths,
    validate_deliverable_path,
)
from src.variants_pipeline.host_eval import discard_evaluation_artifacts, evaluate_variant_program
from src.variants_pipeline.native_eval import evaluate_variant_program_natively
from src.variants_pipeline.sandbox_outputs import (
    _PROTOCOL_MAGIC,
    build_promotable_frame,
    canonicalize_results,
    copy_promotable_results,
    extract_promotable_frame,
    validate_promotable_results,
)
from tests.program_testutils import make_program_dir
from tests.task_drafting.test_task_contract import _valid_contract, _write_scaffold
from tests.variants.test_variants_host_eval import ENVIRONMENT

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_deliverables_manifest(task_dir: Path, deliverables: list[str]) -> Path:
    path = task_dir / TASK_DELIVERABLES_FILENAME
    path.write_text(
        json.dumps({"schema_version": 1, "deliverables": deliverables}, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def _make_results(
    tmp_path: Path,
    *,
    files: dict[str, bytes | str] | None = None,
) -> Path:
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "metrics.json").write_text(
        json.dumps(
            {
                "combined_score": 0.91,
                "private": {
                    "test_block_format_valid": True,
                    "predictions_exported": "/results/predictions.csv",
                },
            }
        ),
        encoding="utf-8",
    )
    (results_dir / "correct.json").write_text(json.dumps({"correct": True}), encoding="utf-8")
    for rel, content in (files or {}).items():
        target = results_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_text(content, encoding="utf-8")
    return results_dir


def _pack_frame(entries: list[tuple[str, bytes]]) -> bytes:
    output = bytearray(_PROTOCOL_MAGIC)
    output.extend(struct.pack("!H", len(entries)))
    for name, content in entries:
        encoded = name.encode("ascii")
        output.extend(struct.pack("!H", len(encoded)))
        output.extend(encoded)
        output.extend(struct.pack("!Q", len(content)))
        output.extend(content)
    return bytes(output)


# ── path validation and manifest/contract loading ─────────────────


def test_deliverable_path_validation_accepts_safe_and_rejects_unsafe_paths() -> None:
    assert normalize_deliverable_paths(
        ["deliverables/fold_0/preds.csv", "predictions.csv"]
    ) == ("deliverables/fold_0/preds.csv", "predictions.csv")

    bad_paths: list[object] = [
        "",
        " ",
        " predictions.csv",
        "predictions.csv ",
        "../escape.csv",
        "a/../b.csv",
        "./predictions.csv",
        ".",
        "..",
        "/results/predictions.csv",
        "deliverables/",
        "deliverables//predictions.csv",
        "deliverables\\predictions.csv",
        ".hidden.csv",
        "deliverables/.secret",
        "café.csv",
        "bad name.csv",
        "a/b/c/d/e.csv",  # exceeds depth 4
        "a" * 257,  # exceeds max length
        "metrics.json",
        "correct.json",
        "analysis",
        "analysis/extra.csv",
        "evaluation_manifest.json",
        "program_spec.toml",
        "src",
        "src/program.py",
        "runs",
        "runs/predictions.csv",
        "stdout.log",
        "stderr.log",
        123,
    ]
    for candidate in bad_paths:
        with pytest.raises(ValueError):
            validate_deliverable_path(candidate)

    with pytest.raises(ValueError, match="duplicate"):
        normalize_deliverable_paths(["predictions.csv", "predictions.csv"])

    with pytest.raises(ValueError, match="parent directory"):
        normalize_deliverable_paths(["deliverables", "deliverables/predictions.csv"])

    too_many = [f"file_{i}.csv" for i in range(MAX_PROMOTABLE_DELIVERABLES + 1)]
    with pytest.raises(ValueError, match="maximum"):
        normalize_deliverable_paths(too_many)


def test_deliverables_manifest_strict_loading_and_contract_integration(tmp_path: Path) -> None:
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    assert load_task_deliverables(task_dir) == ()

    manifest = _write_deliverables_manifest(task_dir, ["predictions.csv", "exports/preds.parquet"])
    assert load_task_deliverables(task_dir) == ("exports/preds.parquet", "predictions.csv")

    # Symlink manifest rejected.
    target = tmp_path / "external.json"
    target.write_text(manifest.read_text(encoding="utf-8"), encoding="utf-8")
    symlink_dir = tmp_path / "symlink_task"
    symlink_dir.mkdir()
    (symlink_dir / TASK_DELIVERABLES_FILENAME).symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        load_task_deliverables(symlink_dir)

    # Oversized manifest rejected.
    big = tmp_path / "big.json"
    big.write_text(" " * (MAX_DELIVERABLES_MANIFEST_BYTES + 1), encoding="utf-8")
    with pytest.raises(ValueError, match="exceeds"):
        load_deliverables_manifest(big)

    # Duplicate keys, bad schema version, and unexpected keys rejected.
    for name, raw in (
        ("dup", '{"schema_version": 1, "deliverables": [], "deliverables": []}'),
        ("version", '{"schema_version": 2, "deliverables": []}'),
        ("bool_version", '{"schema_version": true, "deliverables": []}'),
        ("extra", '{"schema_version": 1, "deliverables": [], "extra": 1}'),
        ("not_list", '{"schema_version": 1, "deliverables": "predictions.csv"}'),
    ):
        bad = tmp_path / f"{name}.json"
        bad.write_text(raw, encoding="utf-8")
        with pytest.raises(ValueError):
            load_deliverables_manifest(bad)

    # Contracted task supports optional evaluators.deliverables and rejects dual manifest.
    contract_dir = tmp_path / "contract_task"
    _write_scaffold(contract_dir)
    contract_path = contract_dir / "task_contract.json"
    payload: dict[str, object] = _valid_contract(contract_dir)
    contract_path.write_text(json.dumps(payload), encoding="utf-8")
    assert load_task_contract(contract_path).evaluators.deliverables == ()

    evaluators_block = payload["evaluators"]
    assert isinstance(evaluators_block, dict)
    evaluators_block["deliverables"] = ["predictions.csv"]
    contract_path.write_text(json.dumps(payload), encoding="utf-8")
    assert load_task_contract(contract_path).evaluators.deliverables == ("predictions.csv",)
    assert load_task_deliverables(contract_dir) == ("predictions.csv",)
    assert task_contract_preflight_findings(contract_path) == ()

    _write_deliverables_manifest(contract_dir, ["predictions.csv"])
    with pytest.raises(ValueError, match="task_contract.json"):
        load_task_deliverables(contract_dir)
    assert any(
        TASK_DELIVERABLES_FILENAME in finding
        for finding in task_contract_preflight_findings(contract_path)
    )
    (contract_dir / TASK_DELIVERABLES_FILENAME).unlink()

    evaluators_block["deliverables"] = ["../escape.csv"]
    contract_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(TaskContractError):
        load_task_contract(contract_path)
    findings = task_contract_preflight_findings(contract_path)
    assert any("evaluators.deliverables" in finding for finding in findings)


# ── sandbox_outputs & AGENTIC_RESULTS_V1 frame invariants ─────────


def test_declared_deliverables_round_trip_and_undeclared_files_excluded(tmp_path: Path) -> None:
    deliverables = ("predictions.csv", "deliverables/fold_0.csv")
    csv_body = "compound_id,predicted_logs\ncmp_1,-2.31\n"
    fold_body = "id,score\n0,0.95\n"
    results_dir = _make_results(
        tmp_path / "src",
        files={
            "predictions.csv": csv_body,
            "deliverables/fold_0.csv": fold_body,
            "undeclared.txt": "must not be promoted",
            "deliverables/undeclared_sibling.txt": "also excluded",
        },
    )
    canonicalize_results(results_dir, "program_1", ENVIRONMENT)

    staging = tmp_path / "staging"
    staging.mkdir()
    copy_promotable_results(results_dir, staging, deliverable_paths=deliverables)
    validate_promotable_results(staging, ENVIRONMENT, "program_1", deliverable_paths=deliverables)

    frame = build_promotable_frame(staging, deliverable_paths=deliverables)
    extracted = tmp_path / "extracted"
    extract_promotable_frame(frame, extracted, deliverable_paths=deliverables)
    validate_promotable_results(extracted, ENVIRONMENT, "program_1", deliverable_paths=deliverables)

    assert (extracted / "predictions.csv").read_text(encoding="utf-8") == csv_body
    assert (extracted / "deliverables/fold_0.csv").read_text(encoding="utf-8") == fold_body
    assert not (extracted / "undeclared.txt").exists()
    assert not (extracted / "deliverables/undeclared_sibling.txt").exists()

    # Backwards-compatible default: without deliverable_paths, the same frame is rejected.
    with pytest.raises(RuntimeError, match="invalid promotion frame"):
        extract_promotable_frame(frame, tmp_path / "rejected_default")
    assert not (tmp_path / "rejected_default").exists()

    # Depth-4 nested and sibling deliverables round-trip cleanly.
    nested_deliverables = (
        "exports/fold_0/split/preds.csv",
        "exports/fold_0/split/summary.json",
    )
    nested_src = _make_results(
        tmp_path / "nested_src",
        files={
            "exports/fold_0/split/preds.csv": "id,y\n1,2\n",
            "exports/fold_0/split/summary.json": '{"ok": true}',
        },
    )
    canonicalize_results(nested_src, "program_1", ENVIRONMENT)
    nested_stage = tmp_path / "nested_stage"
    nested_stage.mkdir()
    copy_promotable_results(nested_src, nested_stage, deliverable_paths=nested_deliverables)
    validate_promotable_results(
        nested_stage, ENVIRONMENT, "program_1", deliverable_paths=nested_deliverables
    )
    nested_out = tmp_path / "nested_out"
    extract_promotable_frame(
        build_promotable_frame(nested_stage, deliverable_paths=nested_deliverables),
        nested_out,
        deliverable_paths=nested_deliverables,
    )
    assert (nested_out / "exports/fold_0/split/preds.csv").read_text(encoding="utf-8") == (
        "id,y\n1,2\n"
    )
    assert (nested_out / "exports/fold_0/split/summary.json").read_text(encoding="utf-8") == (
        '{"ok": true}'
    )


def test_optional_declared_deliverable_absence_is_allowed(tmp_path: Path) -> None:
    results_dir = _make_results(tmp_path / "absent")
    canonicalize_results(results_dir, "program_1", ENVIRONMENT)
    staging = tmp_path / "staging"
    staging.mkdir()
    deliverables = ("predictions.csv", "deliverables/fold_0.csv")

    copy_promotable_results(results_dir, staging, deliverable_paths=deliverables)
    validate_promotable_results(staging, ENVIRONMENT, "program_1", deliverable_paths=deliverables)
    frame = build_promotable_frame(staging, deliverable_paths=deliverables)
    extracted = tmp_path / "extracted"
    extract_promotable_frame(frame, extracted, deliverable_paths=deliverables)
    validate_promotable_results(extracted, ENVIRONMENT, "program_1", deliverable_paths=deliverables)
    assert not (extracted / "predictions.csv").exists()
    assert not (extracted / "deliverables").exists()


def test_security_rejects_symlinks_non_regular_files_forged_frames_and_oversized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")

    # 1. Symlink leaf at declared deliverable path.
    sym_leaf = _make_results(tmp_path / "sym_leaf")
    canonicalize_results(sym_leaf, "program_1", ENVIRONMENT)
    (sym_leaf / "predictions.csv").symlink_to(outside)
    staging = tmp_path / "sym_leaf_staging"
    staging.mkdir()
    with pytest.raises(RuntimeError, match="unsafe output"):
        copy_promotable_results(sym_leaf, staging, deliverable_paths=("predictions.csv",))
    with pytest.raises(RuntimeError, match="unsafe output"):
        build_promotable_frame(sym_leaf, deliverable_paths=("predictions.csv",))

    # 2. Symlink parent directory for nested deliverable.
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "preds.csv").write_text("secret", encoding="utf-8")
    sym_parent = _make_results(tmp_path / "sym_parent")
    canonicalize_results(sym_parent, "program_1", ENVIRONMENT)
    (sym_parent / "deliverables").symlink_to(outside_dir)
    staging_parent = tmp_path / "sym_parent_staging"
    staging_parent.mkdir()
    with pytest.raises(RuntimeError, match="unsafe output"):
        copy_promotable_results(
            sym_parent, staging_parent, deliverable_paths=("deliverables/preds.csv",)
        )
    with pytest.raises(RuntimeError, match="unsafe output"):
        build_promotable_frame(sym_parent, deliverable_paths=("deliverables/preds.csv",))

    # 3. Directory or FIFO at declared deliverable leaf path.
    dir_leaf = _make_results(tmp_path / "dir_leaf")
    canonicalize_results(dir_leaf, "program_1", ENVIRONMENT)
    (dir_leaf / "predictions.csv").mkdir()
    staging_dir_leaf = tmp_path / "dir_leaf_staging"
    staging_dir_leaf.mkdir()
    with pytest.raises(RuntimeError, match="unexpected output"):
        copy_promotable_results(dir_leaf, staging_dir_leaf, deliverable_paths=("predictions.csv",))

    fifo_leaf = _make_results(tmp_path / "fifo_leaf")
    canonicalize_results(fifo_leaf, "program_1", ENVIRONMENT)
    os.mkfifo(fifo_leaf / "predictions.csv")
    staging_fifo = tmp_path / "fifo_staging"
    staging_fifo.mkdir()
    with pytest.raises(RuntimeError, match="unsafe output"):
        copy_promotable_results(fifo_leaf, staging_fifo, deliverable_paths=("predictions.csv",))

    # 4. Forged frames: undeclared file, path traversal, directory name, duplicate, trailing bytes.
    for index, forged in enumerate(
        (
            _pack_frame([("undeclared.csv", b"x")]),
            _pack_frame([("../escape.csv", b"x")]),
            _pack_frame([("deliverables", b"not-a-file")]),
            _pack_frame([("analysis", b"not-a-file")]),
            _pack_frame([("predictions.csv", b"1"), ("predictions.csv", b"2")]),
            _pack_frame([("predictions.csv", b"1")]) + b"trailing",
        )
    ):
        rejected = tmp_path / f"forged_{index}"
        with pytest.raises(RuntimeError, match="invalid promotion frame"):
            extract_promotable_frame(
                forged, rejected, deliverable_paths=("predictions.csv", "deliverables/preds.csv")
            )
        assert not rejected.exists()

    # 5. Oversized single and cumulative deliverables rejected on copy, build, and extract.
    oversized = _make_results(tmp_path / "oversized", files={"predictions.csv": b"0123456789"})
    canonicalize_results(oversized, "program_1", ENVIRONMENT)
    small_staging = tmp_path / "small_staging"
    small_staging.mkdir()
    monkeypatch.setattr(sandbox_outputs, "MAX_SANDBOX_OUTPUT_BYTES", 8)
    with pytest.raises(RuntimeError, match="64 MiB"):
        copy_promotable_results(oversized, small_staging, deliverable_paths=("predictions.csv",))
    with pytest.raises(RuntimeError, match="64 MiB"):
        build_promotable_frame(oversized, deliverable_paths=("predictions.csv",))
    oversized_frame = _pack_frame([("predictions.csv", b"0123456789")])
    with pytest.raises(RuntimeError, match="64 MiB"):
        extract_promotable_frame(
            oversized_frame, tmp_path / "oversized_out", deliverable_paths=("predictions.csv",)
        )
    cumulative_frame = _pack_frame([("a.csv", b"12345"), ("b.csv", b"67890")])
    with pytest.raises(RuntimeError, match="64 MiB"):
        extract_promotable_frame(
            cumulative_frame, tmp_path / "cumulative_out", deliverable_paths=("a.csv", "b.csv")
        )


def test_sandbox_runner_isolated_cli_promotes_only_declared_deliverables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Verify sandbox_runner.py and deliverables.py import cleanly under `python -I -S`.
    help_run = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            str(REPO_ROOT / "src/variants_pipeline/sandbox_runner.py"),
            "--help",
        ],
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert help_run.returncode == 0, help_run.stderr.decode("utf-8", errors="replace")
    assert b"--deliverable" in help_run.stdout

    evaluator = tmp_path / "evaluate.py"
    evaluator.write_text(
        textwrap.dedent(
            """\
            import argparse, json
            from pathlib import Path
            p = argparse.ArgumentParser()
            p.add_argument("--program_path", required=True)
            p.add_argument("--results_dir", required=True)
            args = p.parse_args()
            out = Path(args.results_dir)
            (out / "metrics.json").write_text(json.dumps({"combined_score": 0.75}))
            (out / "correct.json").write_text(json.dumps({"correct": True}))
            (out / "predictions.csv").write_text("compound_id,predicted_logs\\nc1,-1.2\\n")
            (out / "scratch_unlisted.csv").write_text("should be dropped\\n")
            """
        ),
        encoding="utf-8",
    )
    program = tmp_path / "program.py"
    program.write_text("pass\n", encoding="utf-8")
    results = tmp_path / "results"
    results.mkdir()

    for key, value in ENVIRONMENT.items():
        monkeypatch.setenv(key, value)
    stdout_buffer = io.BytesIO()

    class _FakeStdout:
        def __init__(self, buf: io.BytesIO) -> None:
            self.buffer = buf

    argv = [
        "sandbox_runner.py",
        "--evaluator",
        str(evaluator),
        "--evaluator-python",
        sys.executable,
        "--program",
        str(program),
        "--program-name",
        "program_1",
        "--results",
        str(results),
        "--evaluator-uid",
        str(os.getuid()),
        "--evaluator-gid",
        str(os.getgid()),
        "--deliverable",
        "predictions.csv",
    ]
    with (
        patch.object(sys, "argv", argv),
        patch.object(sandbox_runner.sys, "stdout", _FakeStdout(stdout_buffer)),
        patch.object(sandbox_runner, "_drop_evaluator_privileges", lambda *_a: None),
        patch.object(sandbox_runner, "_terminate_remaining_processes", lambda *_a: None),
    ):
        returncode = sandbox_runner.main()

    assert returncode == 0
    extracted = tmp_path / "extracted"
    extract_promotable_frame(
        stdout_buffer.getvalue(), extracted, deliverable_paths=("predictions.csv",)
    )
    validate_promotable_results(
        extracted, ENVIRONMENT, "program_1", deliverable_paths=("predictions.csv",)
    )
    assert (extracted / "predictions.csv").read_text(encoding="utf-8") == (
        "compound_id,predicted_logs\nc1,-1.2\n"
    )
    assert not (extracted / "scratch_unlisted.csv").exists()


# ── host_eval, native_eval, harness_eval, and program_clone ───────


def test_host_eval_promotes_declared_deliverables_and_blocks_tampering(tmp_path: Path) -> None:
    recovery_root = tmp_path / "recovery"
    recovery_root.mkdir(mode=0o700)
    task_bundle = tmp_path / "bundle"
    task_source = tmp_path / "task_source"
    evaluator_source = tmp_path / "evaluator_source"
    for directory in (task_bundle, task_source, evaluator_source):
        directory.mkdir(parents=True)
    make_program_dir(task_bundle / "program_1")
    (evaluator_source / "evaluate.py").write_text("# sealed evaluator\n", encoding="utf-8")
    _write_deliverables_manifest(task_source, ["predictions.csv", "exports/preds.json"])

    # Overlapping task_source_dir and task_bundle_dir is rejected (prevents untrusted manifest).
    with (
        patch("src.variants_pipeline.host_eval._private_sandbox_root", return_value=recovery_root),
        pytest.raises(ValueError, match="must not overlap"),
    ):
        evaluate_variant_program(
            task_bundle_dir=task_bundle,
            evaluator_source_dir=evaluator_source,
            task_source_dir=task_bundle,
            program_index=1,
            python_bin=Path(sys.executable),
            sandbox_image="sha256:test",
            timeout_seconds=10,
            environment=ENVIRONMENT,
        )

    # Agent pre-planting a declared deliverable in program_1 is rejected before sandbox launch.
    (task_bundle / "program_1" / "predictions.csv").write_text("forged\n", encoding="utf-8")
    with (
        patch("src.variants_pipeline.host_eval._private_sandbox_root", return_value=recovery_root),
        pytest.raises(ValueError, match="candidate contains evaluator artifact"),
    ):
        evaluate_variant_program(
            task_bundle_dir=task_bundle,
            evaluator_source_dir=evaluator_source,
            task_source_dir=task_source,
            program_index=1,
            python_bin=Path(sys.executable),
            sandbox_image="sha256:test",
            timeout_seconds=10,
            environment=ENVIRONMENT,
        )
    (task_bundle / "program_1" / "predictions.csv").unlink()

    commands: list[list[str]] = []

    class _DeliverableSandbox:
        def __init__(self, create_cmd: list[str]) -> None:
            self.returncode = 0
            with tempfile.TemporaryDirectory() as temporary:
                temp_dir = Path(temporary)
                (temp_dir / "metrics.json").write_text(
                    json.dumps(
                        {
                            "combined_score": 0.88,
                            "private": {"predictions_exported": "/results/predictions.csv"},
                        }
                    ),
                    encoding="utf-8",
                )
                (temp_dir / "correct.json").write_text('{"correct": true}', encoding="utf-8")
                (temp_dir / "predictions.csv").write_text(
                    "compound_id,predicted_logs\nc1,-1.5\n", encoding="utf-8"
                )
                (temp_dir / "exports").mkdir()
                (temp_dir / "exports/preds.json").write_text('{"n": 1}', encoding="utf-8")
                sandbox_env = {
                    create_cmd[i + 1].split("=", 1)[0]: create_cmd[i + 1].split("=", 1)[1]
                    for i, value in enumerate(create_cmd)
                    if value == "--env"
                }
                canonicalize_results(temp_dir, "program_1", sandbox_env)
                self.payload = build_promotable_frame(
                    temp_dir, deliverable_paths=("predictions.csv", "exports/preds.json")
                )

        def communicate(self, timeout: int | None = None):
            del timeout
            return self.payload, b""

        def poll(self) -> int:
            return 0

    def _create(command: list[str]) -> None:
        commands.append(command)

    with (
        patch("src.variants_pipeline.host_eval._private_sandbox_root", return_value=recovery_root),
        patch("src.variants_pipeline.host_eval._create_sandbox", side_effect=_create),
        patch("src.variants_pipeline.host_eval._force_remove_sandbox", return_value=True),
        patch(
            "src.variants_pipeline.host_eval.subprocess.Popen",
            side_effect=lambda *_, **__: _DeliverableSandbox(commands[-1]),
        ),
    ):
        result = evaluate_variant_program(
            task_bundle_dir=task_bundle,
            evaluator_source_dir=evaluator_source,
            task_source_dir=task_source,
            program_index=1,
            python_bin=Path(sys.executable),
            sandbox_image="sha256:test",
            timeout_seconds=10,
            environment=ENVIRONMENT,
        )

    assert result.correct is True
    assert result.metrics["combined_score"] == 0.88
    assert "--deliverable" in commands[0]
    deliverable_args = [
        commands[0][i + 1] for i, token in enumerate(commands[0]) if token == "--deliverable"
    ]
    assert deliverable_args == ["exports/preds.json", "predictions.csv"]

    program_1 = task_bundle / "program_1"
    assert (program_1 / "predictions.csv").read_text(encoding="utf-8") == (
        "compound_id,predicted_logs\nc1,-1.5\n"
    )
    assert (program_1 / "exports/preds.json").read_text(encoding="utf-8") == '{"n": 1}'
    manifest = json.loads((program_1 / "evaluation_manifest.json").read_text(encoding="utf-8"))
    assert manifest["promoted_deliverables"] == ["exports/preds.json", "predictions.csv"]

    # Cloning program_1 -> program_2 excludes promoted deliverables even when include = ["**"],
    # and ignores tampered reserved roots like "src" or "program_spec.toml" in the manifest.
    spec_text = (program_1 / "program_spec.toml").read_text(encoding="utf-8")
    (program_1 / "program_spec.toml").write_text(
        spec_text.replace("include = []", 'include = ["**"]'), encoding="utf-8"
    )
    clone_program_dir(src_dir=program_1, dst_dir=task_bundle / "program_2")
    assert (task_bundle / "program_2/src/program.py").is_file()
    assert not (task_bundle / "program_2/predictions.csv").exists()
    assert not (task_bundle / "program_2/exports").exists()

    # Incumbent baseline source comparison and downstream excludes match cloned sources.
    assert seed_matches_validated_baseline(task_bundle / "program_2", program_1)
    assert "/predictions.csv" in _code_excludes(program_1)
    assert "/exports" in _code_excludes(program_1)

    tampered_manifest = dict(manifest)
    tampered_manifest["promoted_deliverables"] = ["src", "program_spec.toml", "predictions.csv"]
    (program_1 / "evaluation_manifest.json").write_text(
        json.dumps(tampered_manifest), encoding="utf-8"
    )
    clone_program_dir(src_dir=program_1, dst_dir=task_bundle / "program_3")
    assert (task_bundle / "program_3/src/program.py").is_file()
    assert (task_bundle / "program_3/program_spec.toml").is_file()
    assert not (task_bundle / "program_3/predictions.csv").exists()

    # discard_evaluation_artifacts removes declared deliverable files and directories safely.
    outside = tmp_path / "preserved.txt"
    outside.write_text("keep", encoding="utf-8")
    discard_evaluation_artifacts(
        program_1, deliverable_paths=("predictions.csv", "exports/preds.json")
    )
    assert not (program_1 / "predictions.csv").exists()
    assert not (program_1 / "exports").exists()
    assert outside.read_text(encoding="utf-8") == "keep"

    # Forged sandbox frame smuggling an undeclared file is rejected and leaves no artifacts behind.
    class _SmugglingSandbox:
        returncode = 0

        def communicate(self, timeout: int | None = None):
            del timeout
            return _pack_frame([("metrics.json", b"{}"), ("smuggled.csv", b"evil")]), b""

        def poll(self) -> int:
            return 0

    with (
        patch("src.variants_pipeline.host_eval._private_sandbox_root", return_value=recovery_root),
        patch("src.variants_pipeline.host_eval._create_sandbox"),
        patch("src.variants_pipeline.host_eval._force_remove_sandbox", return_value=True),
        patch(
            "src.variants_pipeline.host_eval.subprocess.Popen",
            side_effect=lambda *_, **__: _SmugglingSandbox(),
        ),
        pytest.raises(RuntimeError, match="invalid promotion frame"),
    ):
        evaluate_variant_program(
            task_bundle_dir=task_bundle,
            evaluator_source_dir=evaluator_source,
            task_source_dir=task_source,
            program_index=1,
            python_bin=Path(sys.executable),
            sandbox_image="sha256:test",
            timeout_seconds=10,
            environment=ENVIRONMENT,
        )
    assert not (program_1 / "smuggled.csv").exists()
    assert not (program_1 / "evaluation_manifest.json").exists()
    assert not (program_1 / ".harness_results").exists()

    # task_deliverables.json is covered by managed_evaluator_tree_digest (tamper-evident).
    (task_source / "evaluate.py").write_text("# sealed evaluator\n", encoding="utf-8")
    digest_before = managed_evaluator_tree_digest(task_source)
    _write_deliverables_manifest(task_source, ["predictions.csv", "other.csv"])
    digest_after = managed_evaluator_tree_digest(task_source)
    assert digest_before != digest_after


def test_native_eval_and_direct_harness_eval_deliverables_consistency(tmp_path: Path) -> None:
    # 1. Native variant evaluation promotes declared deliverables and excludes undeclared files.
    bundle = tmp_path / "native_bundle"
    evaluator = tmp_path / "native_eval"
    task = tmp_path / "native_task"
    for directory in (bundle, evaluator, task):
        directory.mkdir()
    make_program_dir(bundle / "program_1")
    _write_deliverables_manifest(task, ["predictions.csv"])
    (evaluator / "evaluate.py").write_text(
        textwrap.dedent(
            """\
            import argparse, json
            from pathlib import Path
            p = argparse.ArgumentParser()
            p.add_argument("--program_path", required=True)
            p.add_argument("--results_dir", required=True)
            args = p.parse_args()
            out = Path(args.results_dir)
            (out / "metrics.json").write_text(json.dumps({"combined_score": 0.9}))
            (out / "correct.json").write_text(json.dumps({"correct": True}))
            (out / "predictions.csv").write_text("compound_id,predicted_logs\\nc1,-1.0\\n")
            (out / "undeclared.csv").write_text("drop me\\n")
            """
        ),
        encoding="utf-8",
    )

    native_result = evaluate_variant_program_natively(
        task_bundle_dir=bundle,
        evaluator_source_dir=evaluator,
        task_source_dir=task,
        program_index=1,
        python_bin=Path(sys.executable),
        timeout_seconds=30,
        environment=ENVIRONMENT,
    )
    assert native_result.correct is True
    assert (bundle / "program_1/predictions.csv").read_text(encoding="utf-8") == (
        "compound_id,predicted_logs\nc1,-1.0\n"
    )
    assert not (bundle / "program_1/undeclared.csv").exists()
    native_manifest = json.loads(
        (bundle / "program_1/evaluation_manifest.json").read_text(encoding="utf-8")
    )
    assert native_manifest["promoted_deliverables"] == ["predictions.csv"]

    # 2. Direct harness evaluation loads deliverables from TASK_SOURCE_DIR (never agent-writable
    # experiment_dir), rejects pre-planted deliverables, and records promoted ones.
    exp_dir = tmp_path / "direct_exp"
    exp_dir.mkdir()
    make_program_dir(exp_dir / "program_1")
    (exp_dir / "evaluate.py").write_text((evaluator / "evaluate.py").read_text(), encoding="utf-8")
    # Forged manifest in agent-writable experiment_dir must be ignored when TASK_SOURCE_DIR is unset.
    _write_deliverables_manifest(exp_dir, ["forged.csv"])
    rubrics_path = tmp_path / "rubrics.json"
    rubrics_path.write_text("[]", encoding="utf-8")

    (exp_dir / "program_1/predictions.csv").write_text("forged\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="agent-created evaluator artifact is forbidden"):
        run_harness_evaluation(
            experiment_dir=exp_dir,
            attempt_id="a1",
            idea_id="i1",
            rubrics_path=rubrics_path,
            python_bin=sys.executable,
            global_memory_md=tmp_path / "mem.md",
            global_memory_jsonl=tmp_path / "mem.jsonl",
            timeout_seconds=30,
            environment={**os.environ, "TASK_SOURCE_DIR": str(task)},
        )
    (exp_dir / "program_1/predictions.csv").unlink()

    rc = run_harness_evaluation(
        experiment_dir=exp_dir,
        attempt_id="a1",
        idea_id="i1",
        rubrics_path=rubrics_path,
        python_bin=sys.executable,
        global_memory_md=tmp_path / "mem.md",
        global_memory_jsonl=tmp_path / "mem.jsonl",
        timeout_seconds=30,
        environment={**os.environ, "TASK_SOURCE_DIR": str(task)},
    )
    assert rc == 0
    assert (exp_dir / "program_1/predictions.csv").is_file()
    direct_manifest = json.loads(
        (exp_dir / "program_1/evaluation_manifest.json").read_text(encoding="utf-8")
    )
    assert direct_manifest["promoted_deliverables"] == ["predictions.csv"]

    # Direct bootstrap_native_incumbent also records promoted deliverables from task_dir.
    bootstrap_exp = tmp_path / "bootstrap_exp"
    bootstrap_exp.mkdir()
    make_program_dir(bootstrap_exp / "program_0")
    (task / "evaluate.py").write_text((evaluator / "evaluate.py").read_text(), encoding="utf-8")
    assert (
        bootstrap_native_incumbent(
            program_dir=bootstrap_exp / "program_0",
            task_dir=task,
            python_bin=sys.executable,
            timeout_seconds=30,
            environment=os.environ,
            gpu_evaluation=False,
        )
        == 0
    )
    boot_manifest = json.loads(
        (bootstrap_exp / "program_0/evaluation_manifest.json").read_text(encoding="utf-8")
    )
    assert boot_manifest["promoted_deliverables"] == ["predictions.csv"]

    # Empty deliverables list omits promoted_deliverables from manifest.
    empty_task = tmp_path / "empty_task"
    empty_task.mkdir()
    _write_deliverables_manifest(empty_task, [])
    empty_bundle = tmp_path / "empty_bundle"
    empty_bundle.mkdir()
    make_program_dir(empty_bundle / "program_1")
    evaluate_variant_program_natively(
        task_bundle_dir=empty_bundle,
        evaluator_source_dir=evaluator,
        task_source_dir=empty_task,
        program_index=1,
        python_bin=Path(sys.executable),
        timeout_seconds=30,
        environment=ENVIRONMENT,
    )
    empty_manifest = json.loads(
        (empty_bundle / "program_1/evaluation_manifest.json").read_text(encoding="utf-8")
    )
    assert "promoted_deliverables" not in empty_manifest
    assert not (empty_bundle / "program_1/predictions.csv").exists()

    # 3. Sealed harness evaluation also forbids pre-planted declared deliverables.
    sealed_exp = tmp_path / "sealed_exp"
    sealed_exp.mkdir()
    make_program_dir(sealed_exp / "program_1")
    (sealed_exp / "evaluate.py").write_text("# placeholder\n", encoding="utf-8")
    (sealed_exp / "program_1/predictions.csv").write_text("forged\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="agent-created evaluator artifact is forbidden"):
        run_harness_evaluation(
            experiment_dir=sealed_exp,
            attempt_id="a1",
            idea_id="i1",
            rubrics_path=rubrics_path,
            python_bin=sys.executable,
            global_memory_md=tmp_path / "mem2.md",
            global_memory_jsonl=tmp_path / "mem2.jsonl",
            timeout_seconds=30,
            sealed_config=SealedHarnessConfig(
                task_source_dir=task,
                sandbox_image="sha256:test",
                sandbox_gpus=None,
                environment=ENVIRONMENT,
            ),
        )


def test_brokered_search_promotes_contract_deliverables_and_rejects_undeclared(
    tmp_path: Path,
) -> None:
    from src.variants_pipeline.host_eval import _evaluate_brokered_search_locked
    from tests.variants.test_variants_host_eval import IMAGE, _FakeBroker, _contract_workspace

    broker_root = tmp_path / "broker_root"
    broker_root.mkdir(mode=0o700)

    task_source, _base_contract, program_dir = _contract_workspace(
        tmp_path / "allowed", metrics=["combined_score"], reset_sequence=[1]
    )
    contract_path = task_source / "task_contract.json"
    payload = json.loads(contract_path.read_text(encoding="utf-8"))
    payload["evaluators"]["deliverables"] = ["predictions.csv", "exports/optional.csv"]
    contract_path.write_text(json.dumps(payload), encoding="utf-8")
    contract = load_task_contract(contract_path)

    def _run_writing(*, extra_file: str, create_empty_exports: bool = False) -> object:
        def _run(command: list[str], **_: object) -> subprocess.CompletedProcess[bytes]:
            mount = next(
                v for v in command if v.startswith("type=bind,src=") and v.endswith(",dst=/results")
            )
            results = Path(mount.removeprefix("type=bind,src=").removesuffix(",dst=/results"))
            (results / "metrics.json").write_text(
                json.dumps({"combined_score": 0.92}), encoding="utf-8"
            )
            (results / "correct.json").write_text(json.dumps({"correct": True}), encoding="utf-8")
            (results / extra_file).write_text("compound_id,predicted_logs\nc1,-1.1\n", encoding="utf-8")
            if create_empty_exports:
                (results / "exports").mkdir()
            return subprocess.CompletedProcess(command, 0, b"", b"")

        return _run

    with (
        patch("src.variants_pipeline.host_eval._uses_image_managed_runtime", return_value=True),
        patch("src.variants_pipeline.host_eval._ensure_broker_recovery_root", return_value=broker_root),
        patch("src.variants_pipeline.host_eval._recover_broker_directory"),
        patch("src.variants_pipeline.host_eval._force_remove_container"),
        patch("src.variants_pipeline.host_eval.CandidateBroker", _FakeBroker),
        patch(
            "src.variants_pipeline.host_eval.run_bounded_process",
            side_effect=_run_writing(extra_file="predictions.csv", create_empty_exports=True),
        ),
    ):
        result = _evaluate_brokered_search_locked(
            task_source_dir=task_source,
            evaluator_source_dir=task_source,
            program_dir=program_dir,
            entrypoint=program_dir / "src/program.py",
            python_bin=task_source / ".venv/bin/python",
            sandbox_image=IMAGE,
            timeout_seconds=10,
            environment=ENVIRONMENT,
            sandbox_gpus=None,
            contract=contract,
        )

    assert result.correct is True
    assert (program_dir / "predictions.csv").read_text(encoding="utf-8") == (
        "compound_id,predicted_logs\nc1,-1.1\n"
    )
    assert not (program_dir / "exports").exists()
    manifest = json.loads((program_dir / "evaluation_manifest.json").read_text(encoding="utf-8"))
    assert manifest["promoted_deliverables"] == ["predictions.csv"]

    # Undeclared output in brokered search is still rejected and artifacts are discarded.
    task_source_2, contract_2, program_dir_2 = _contract_workspace(
        tmp_path / "rejected", metrics=["combined_score"], reset_sequence=[1]
    )
    with (
        patch("src.variants_pipeline.host_eval._uses_image_managed_runtime", return_value=True),
        patch("src.variants_pipeline.host_eval._ensure_broker_recovery_root", return_value=broker_root),
        patch("src.variants_pipeline.host_eval._recover_broker_directory"),
        patch("src.variants_pipeline.host_eval._force_remove_container"),
        patch("src.variants_pipeline.host_eval.CandidateBroker", _FakeBroker),
        patch(
            "src.variants_pipeline.host_eval.run_bounded_process",
            side_effect=_run_writing(extra_file="predictions.csv"),
        ),
        pytest.raises(RuntimeError, match="unexpected output: predictions.csv"),
    ):
        _evaluate_brokered_search_locked(
            task_source_dir=task_source_2,
            evaluator_source_dir=task_source_2,
            program_dir=program_dir_2,
            entrypoint=program_dir_2 / "src/program.py",
            python_bin=task_source_2 / ".venv/bin/python",
            sandbox_image=IMAGE,
            timeout_seconds=10,
            environment=ENVIRONMENT,
            sandbox_gpus=None,
            contract=contract_2,
        )
    assert not (program_dir_2 / "predictions.csv").exists()
    assert not (program_dir_2 / "metrics.json").exists()
