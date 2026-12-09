"""Unit and security regression tests for deliverable declarations and promotion frames."""

from __future__ import annotations

import io
import json
import os
import struct
import subprocess
import sys
import textwrap
from pathlib import Path
from unittest.mock import patch

import pytest

from src.investigation.task_contract import TaskContractError, load_task_contract
from src.investigation.task_contract_lint import task_contract_preflight_findings
from src.variants_pipeline import sandbox_outputs, sandbox_runner
from src.variants_pipeline.deliverables import (
    MAX_DELIVERABLES_MANIFEST_BYTES,
    MAX_PROMOTABLE_DELIVERABLES,
    TASK_DELIVERABLES_FILENAME,
    load_deliverables_manifest,
    load_task_deliverables,
    normalize_deliverable_paths,
    read_optional_regular_file,
    validate_deliverable_path,
    write_exclusive_file,
)
from src.variants_pipeline.sandbox_outputs import (
    _PROTOCOL_MAGIC,
    build_promotable_frame,
    canonicalize_results,
    copy_promotable_results,
    extract_promotable_frame,
    validate_promotable_results,
)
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


def test_deliverable_path_validation_and_internal_descriptor_guards(tmp_path: Path) -> None:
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
        "a/b/c/d/e.csv",
        "a" * 257,
        "metrics.json",
        "correct.json",
        "qualification.json",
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

    # Low-level descriptor helpers reject traversal and malformed relative paths internally.
    for unsafe_rel in ("", "../escape", "/abs/file", "a//b", "a\\b", "a/./b", "dir/"):
        with pytest.raises(ValueError, match="unsafe relative file path"):
            read_optional_regular_file(tmp_path, unsafe_rel, max_bytes=1024)
        with pytest.raises(ValueError, match="unsafe relative file path"):
            write_exclusive_file(tmp_path, unsafe_rel, b"x")


def test_deliverables_manifest_strict_loading_and_contract_integration(tmp_path: Path) -> None:
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    assert load_task_deliverables(task_dir) == ()

    manifest = _write_deliverables_manifest(task_dir, ["predictions.csv", "exports/preds.parquet"])
    assert load_task_deliverables(task_dir) == ("exports/preds.parquet", "predictions.csv")

    target = tmp_path / "external.json"
    target.write_text(manifest.read_text(encoding="utf-8"), encoding="utf-8")
    symlink_dir = tmp_path / "symlink_task"
    symlink_dir.mkdir()
    (symlink_dir / TASK_DELIVERABLES_FILENAME).symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        load_task_deliverables(symlink_dir)

    big = tmp_path / "big.json"
    big.write_text(" " * (MAX_DELIVERABLES_MANIFEST_BYTES + 1), encoding="utf-8")
    with pytest.raises(ValueError, match="exceeds"):
        load_deliverables_manifest(big)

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
    assert any(
        "evaluators.deliverables" in finding
        for finding in task_contract_preflight_findings(contract_path)
    )


def test_declared_deliverables_round_trip_nested_optional_and_undeclared(tmp_path: Path) -> None:
    deliverables = (
        "predictions.csv",
        "deliverables/fold_0.csv",
        "exports/fold_0/split/preds.csv",
        "exports/fold_0/split/summary.json",
    )
    results_dir = _make_results(
        tmp_path / "src",
        files={
            "predictions.csv": "compound_id,predicted_logs\ncmp_1,-2.31\n",
            "deliverables/fold_0.csv": "id,score\n0,0.95\n",
            "exports/fold_0/split/preds.csv": "id,y\n1,2\n",
            "exports/fold_0/split/summary.json": '{"ok": true}',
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

    assert (extracted / "predictions.csv").read_text(encoding="utf-8").endswith("-2.31\n")
    assert (extracted / "exports/fold_0/split/preds.csv").read_text(encoding="utf-8") == "id,y\n1,2\n"
    assert not (extracted / "undeclared.txt").exists()
    assert not (extracted / "deliverables/undeclared_sibling.txt").exists()

    # Backwards-compatible default rejects frames containing deliverables when none declared.
    with pytest.raises(RuntimeError, match="invalid promotion frame"):
        extract_promotable_frame(frame, tmp_path / "rejected_default")
    assert not (tmp_path / "rejected_default").exists()

    # Absent optional deliverables succeed cleanly without creating empty directories.
    absent_dir = _make_results(tmp_path / "absent")
    canonicalize_results(absent_dir, "program_1", ENVIRONMENT)
    absent_stage = tmp_path / "absent_stage"
    absent_stage.mkdir()
    copy_promotable_results(absent_dir, absent_stage, deliverable_paths=deliverables)
    validate_promotable_results(absent_stage, ENVIRONMENT, "program_1", deliverable_paths=deliverables)
    absent_out = tmp_path / "absent_out"
    extract_promotable_frame(
        build_promotable_frame(absent_stage, deliverable_paths=deliverables),
        absent_out,
        deliverable_paths=deliverables,
    )
    assert not (absent_out / "predictions.csv").exists()
    assert not (absent_out / "exports").exists()


def test_security_rejects_symlinks_enotdir_special_files_forged_frames_and_cumulative_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")

    # 1. Symlink leaf.
    sym_leaf = _make_results(tmp_path / "sym_leaf")
    canonicalize_results(sym_leaf, "program_1", ENVIRONMENT)
    (sym_leaf / "predictions.csv").symlink_to(outside)
    for fn in (copy_promotable_results,):
        stage = tmp_path / "sym_leaf_stage"
        stage.mkdir()
        with pytest.raises(RuntimeError, match="unsafe output"):
            fn(sym_leaf, stage, deliverable_paths=("predictions.csv",))
    with pytest.raises(RuntimeError, match="unsafe output"):
        build_promotable_frame(sym_leaf, deliverable_paths=("predictions.csv",))

    # 2. Symlink parent dir.
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "preds.csv").write_text("secret", encoding="utf-8")
    sym_parent = _make_results(tmp_path / "sym_parent")
    canonicalize_results(sym_parent, "program_1", ENVIRONMENT)
    (sym_parent / "deliverables").symlink_to(outside_dir)
    sym_parent_stage = tmp_path / "sym_parent_stage"
    sym_parent_stage.mkdir()
    with pytest.raises(RuntimeError, match="unsafe output"):
        copy_promotable_results(
            sym_parent, sym_parent_stage, deliverable_paths=("deliverables/preds.csv",)
        )
    with pytest.raises(RuntimeError, match="unsafe output"):
        build_promotable_frame(sym_parent, deliverable_paths=("deliverables/preds.csv",))

    # 3. ENOTDIR: regular file planted where a parent directory is expected.
    enotdir_src = _make_results(tmp_path / "enotdir")
    canonicalize_results(enotdir_src, "program_1", ENVIRONMENT)
    (enotdir_src / "deliverables").write_text("not a dir", encoding="utf-8")
    enotdir_stage = tmp_path / "enotdir_stage"
    enotdir_stage.mkdir()
    with pytest.raises(RuntimeError, match="unexpected output"):
        copy_promotable_results(
            enotdir_src, enotdir_stage, deliverable_paths=("deliverables/preds.csv",)
        )
    with pytest.raises(RuntimeError, match="unexpected output"):
        build_promotable_frame(enotdir_src, deliverable_paths=("deliverables/preds.csv",))

    # 4. Directory and FIFO at leaf.
    dir_leaf = _make_results(tmp_path / "dir_leaf")
    canonicalize_results(dir_leaf, "program_1", ENVIRONMENT)
    (dir_leaf / "predictions.csv").mkdir()
    dir_stage = tmp_path / "dir_stage"
    dir_stage.mkdir()
    with pytest.raises(RuntimeError, match="unexpected output"):
        copy_promotable_results(dir_leaf, dir_stage, deliverable_paths=("predictions.csv",))

    fifo_leaf = _make_results(tmp_path / "fifo_leaf")
    canonicalize_results(fifo_leaf, "program_1", ENVIRONMENT)
    os.mkfifo(fifo_leaf / "predictions.csv")
    fifo_stage = tmp_path / "fifo_stage"
    fifo_stage.mkdir()
    with pytest.raises(RuntimeError, match="unsafe output"):
        copy_promotable_results(fifo_leaf, fifo_stage, deliverable_paths=("predictions.csv",))

    # 5. Forged frames leave destination untouched (atomic parse-before-write).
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

    # 6. Cumulative MAX_SANDBOX_OUTPUT_BYTES across fixed files + analysis + multiple deliverables.
    cum_src = _make_results(
        tmp_path / "cumulative",
        files={"a.csv": b"A" * 100, "b.csv": b"B" * 100},
    )
    canonicalize_results(cum_src, "program_1", ENVIRONMENT)
    fixed_bytes = sum(
        p.stat().st_size for p in cum_src.rglob("*") if p.is_file() and p.name not in {"a.csv", "b.csv"}
    )
    # Budget fits fixed files + a.csv, but exceeds when b.csv is added.
    monkeypatch.setattr(sandbox_outputs, "MAX_SANDBOX_OUTPUT_BYTES", fixed_bytes + 150)
    cum_stage = tmp_path / "cum_stage"
    cum_stage.mkdir()
    with pytest.raises(RuntimeError, match="64 MiB"):
        copy_promotable_results(cum_src, cum_stage, deliverable_paths=("a.csv", "b.csv"))
    with pytest.raises(RuntimeError, match="64 MiB"):
        build_promotable_frame(cum_src, deliverable_paths=("a.csv", "b.csv"))

    monkeypatch.setattr(sandbox_outputs, "MAX_SANDBOX_OUTPUT_BYTES", 8)
    with pytest.raises(RuntimeError, match="64 MiB"):
        extract_promotable_frame(
            _pack_frame([("a.csv", b"12345"), ("b.csv", b"67890")]),
            tmp_path / "cumulative_extract",
            deliverable_paths=("a.csv", "b.csv"),
        )


def test_sandbox_runner_isolated_cli_promotes_only_declared_deliverables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
