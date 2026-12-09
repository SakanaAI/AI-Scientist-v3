"""Integration tests for deliverables across host_eval, execute, native_eval, and harness_eval."""

from __future__ import annotations

import json
import os
import struct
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
from src.variants_pipeline import execute as variants_execute
from src.variants_pipeline import host_eval
from src.variants_pipeline.constants import REQUIRED_RUBRIC_IDS
from src.variants_pipeline.deliverables import TASK_DELIVERABLES_FILENAME
from src.variants_pipeline.host_eval import (
    HostEvaluationResult,
    SandboxEvaluationError,
    discard_evaluation_artifacts,
    evaluate_variant_program,
)
from src.variants_pipeline.models import VariantSpec
from src.variants_pipeline.native_eval import evaluate_variant_program_natively
from src.variants_pipeline.sandbox_outputs import (
    _PROTOCOL_MAGIC,
    build_promotable_frame,
    canonicalize_results,
)
from tests.program_testutils import make_program_dir
from tests.variants.test_variants_host_eval import ENVIRONMENT


def _write_deliverables_manifest(task_dir: Path, deliverables: list[str]) -> Path:
    path = task_dir / TASK_DELIVERABLES_FILENAME
    path.write_text(
        json.dumps({"schema_version": 1, "deliverables": deliverables}, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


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


def test_host_eval_deliverables_overlap_before_lease_symlink_cleanup_and_stale_recovery(
    tmp_path: Path,
) -> None:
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

    # Overlap check must trigger BEFORE _sandbox_lease / _recover_stale_sandbox.
    with (
        patch("src.variants_pipeline.host_eval._sandbox_lease") as mock_lease,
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
    mock_lease.assert_not_called()

    # Pre-planted deliverable rejected before sandbox launch.
    (task_bundle / "program_1/predictions.csv").write_text("forged\n", encoding="utf-8")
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
    (task_bundle / "program_1/predictions.csv").unlink()

    commands: list[list[str]] = []

    class _DeliverableSandbox:
        def __init__(self, create_cmd: list[str]) -> None:
            self.returncode = 0
            with tempfile.TemporaryDirectory() as temporary:
                temp_dir = Path(temporary)
                (temp_dir / "metrics.json").write_text(
                    json.dumps({"combined_score": 0.88}), encoding="utf-8"
                )
                (temp_dir / "correct.json").write_text('{"correct": true}', encoding="utf-8")
                (temp_dir / "predictions.csv").write_text("id,y\nc1,-1.5\n", encoding="utf-8")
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

    with (
        patch("src.variants_pipeline.host_eval._private_sandbox_root", return_value=recovery_root),
        patch("src.variants_pipeline.host_eval._create_sandbox", side_effect=commands.append),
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
    deliverable_args = [
        commands[0][i + 1] for i, token in enumerate(commands[0]) if token == "--deliverable"
    ]
    assert deliverable_args == ["exports/preds.json", "predictions.csv"]
    program_1 = task_bundle / "program_1"
    assert (program_1 / "predictions.csv").read_text(encoding="utf-8") == "id,y\nc1,-1.5\n"
    assert (program_1 / "exports/preds.json").read_text(encoding="utf-8") == '{"n": 1}'
    manifest = json.loads((program_1 / "evaluation_manifest.json").read_text(encoding="utf-8"))
    assert manifest["promoted_deliverables"] == ["exports/preds.json", "predictions.csv"]

    # Symlink-safe discard_evaluation_artifacts unlinks a planted symlink without touching target.
    outside = tmp_path / "preserved.txt"
    outside.write_text("keep", encoding="utf-8")
    (program_1 / "predictions.csv").unlink()
    (program_1 / "predictions.csv").symlink_to(outside)
    discard_evaluation_artifacts(
        program_1, deliverable_paths=("predictions.csv", "exports/preds.json")
    )
    assert not (program_1 / "predictions.csv").exists()
    assert not (program_1 / "predictions.csv").is_symlink()
    assert not (program_1 / "exports").exists()
    assert outside.read_text(encoding="utf-8") == "keep"

    # Stale sandbox recovery discards stale promoted deliverables before re-evaluating.
    (program_1 / "predictions.csv").write_text("stale\n", encoding="utf-8")
    with (
        patch("src.variants_pipeline.host_eval._private_sandbox_root", return_value=recovery_root),
        patch("src.variants_pipeline.host_eval._recover_stale_sandbox", return_value=True),
        patch("src.variants_pipeline.host_eval._create_sandbox", side_effect=commands.append),
        patch("src.variants_pipeline.host_eval._force_remove_sandbox", return_value=True),
        patch(
            "src.variants_pipeline.host_eval.subprocess.Popen",
            side_effect=lambda *_, **__: _DeliverableSandbox(commands[-1]),
        ),
    ):
        recovered = evaluate_variant_program(
            task_bundle_dir=task_bundle,
            evaluator_source_dir=evaluator_source,
            task_source_dir=task_source,
            program_index=1,
            python_bin=Path(sys.executable),
            sandbox_image="sha256:test",
            timeout_seconds=10,
            environment=ENVIRONMENT,
        )
    assert recovered.correct is True
    assert (program_1 / "predictions.csv").read_text(encoding="utf-8") == "id,y\nc1,-1.5\n"

    # Smuggling frame rejected and all artifacts discarded.
    discard_evaluation_artifacts(
        program_1, deliverable_paths=("predictions.csv", "exports/preds.json")
    )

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

    # task_deliverables.json is covered by managed_evaluator_tree_digest.
    (task_source / "evaluate.py").write_text("# sealed evaluator\n", encoding="utf-8")
    before = managed_evaluator_tree_digest(task_source)
    _write_deliverables_manifest(task_source, ["predictions.csv", "other.csv"])
    assert managed_evaluator_tree_digest(task_source) != before
    assert host_eval._best_effort_task_deliverables(tmp_path / "nonexistent") == ()


def test_execute_tamper_cleanup_uses_pre_eval_trusted_deliverables(tmp_path: Path) -> None:
    variant_dir = tmp_path / "variants/ablation_1"
    task_bundle = variant_dir / "task_bundle"
    task_source = tmp_path / "task_source"
    evaluator_source = tmp_path / "evaluator_source"
    for directory in (task_bundle, task_source, evaluator_source):
        directory.mkdir(parents=True)
    make_program_dir(task_bundle / "program_0")
    make_program_dir(task_bundle / "program_1")
    (task_source / "evaluate.py").write_text("# sealed\n", encoding="utf-8")
    (evaluator_source / "evaluate.py").write_text("# sealed\n", encoding="utf-8")
    _write_deliverables_manifest(evaluator_source, ["predictions.csv"])
    digest = managed_evaluator_tree_digest(evaluator_source)
    (variant_dir / "variant_spec.json").write_text(
        json.dumps({"variant_id": "ablation_1", "kind": "ablation", "title": "t"}),
        encoding="utf-8",
    )
    (variant_dir / "target_rubrics.json").write_text(
        json.dumps([{"id": rid} for rid in REQUIRED_RUBRIC_IDS]),
        encoding="utf-8",
    )
    spec = VariantSpec(
        variant_id="ablation_1",
        title="t",
        kind="ablation",
        base_program="program_0",
        variant_dir=variant_dir,
    )

    def _tampering_eval(**kwargs: object) -> HostEvaluationResult:
        del kwargs
        (task_bundle / "program_1/predictions.csv").write_text("id,y\n1,2\n", encoding="utf-8")
        (task_bundle / "program_1/metrics.json").write_text('{"combined_score": 1.0}')
        # Tamper with task_deliverables.json before post-eval digest verification runs!
        (evaluator_source / TASK_DELIVERABLES_FILENAME).unlink()
        return HostEvaluationResult(returncode=0, correct=True, metrics={"combined_score": 1.0})

    with (
        patch.object(variants_execute, "resolve_sandbox_image", return_value="sha256:test"),
        patch.object(variants_execute, "resolve_host_python", return_value=Path(sys.executable)),
        patch.object(variants_execute, "validate_reference_workspace"),
        patch(
            "src.investigation.script_runners._execute_script_command",
            return_value=("", 0),
        ),
        patch.object(variants_execute, "evaluate_variant_program", side_effect=_tampering_eval),
    ):
        results = variants_execute.execute_variant_agents(
            variant_specs=[spec],
            variants_run_dir=tmp_path / "variants",
            containerize=True,
            agent="claude",
            agent_model=None,
            timeout_seconds=60,
            timeout_grace_seconds=5,
            max_evals_per_variant=1,
            sandbox_image="sha256:test",
            evaluator_source_dir=evaluator_source,
            evaluator_source_digest=digest,
            task_source_dir=None,
            venv_dir=None,
        )

    assert len(results) == 1
    assert results[0].exit_code == 1
    # Even though task_deliverables.json was deleted before post-eval check, predictions.csv is removed!
    assert not (task_bundle / "program_1/predictions.csv").exists()
    assert not (task_bundle / "program_1/metrics.json").exists()


def test_native_eval_and_harness_eval_parity_and_failure_cleanup(tmp_path: Path) -> None:
    bundle, evaluator, task = tmp_path / "nb", tmp_path / "ne", tmp_path / "nt"
    for directory in (bundle, evaluator, task):
        directory.mkdir()
    make_program_dir(bundle / "program_1")
    _write_deliverables_manifest(task, ["predictions.csv", "exports/fold_0.csv"])
    (evaluator / "evaluate.py").write_text(
        textwrap.dedent(
            """\
            import argparse, json, os, sys
            from pathlib import Path
            p = argparse.ArgumentParser()
            p.add_argument("--program_path", required=True)
            p.add_argument("--results_dir", required=True)
            args = p.parse_args()
            out = Path(args.results_dir)
            (out / "predictions.csv").write_text("id,y\\nc1,-1.0\\n")
            (out / "exports").mkdir(exist_ok=True)
            (out / "exports/fold_0.csv").write_text("id,y\\nc1,-1.0\\n")
            if os.environ.get("FAIL_EVAL") == "1":
                sys.exit(2)
            (out / "metrics.json").write_text(json.dumps({"combined_score": 0.9}))
            (out / "correct.json").write_text(json.dumps({"correct": True}))
            (out / "undeclared.csv").write_text("drop me\\n")
            """
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="must not overlap"):
        evaluate_variant_program_natively(
            task_bundle_dir=bundle,
            evaluator_source_dir=evaluator,
            task_source_dir=bundle,
            program_index=1,
            python_bin=Path(sys.executable),
            timeout_seconds=30,
            environment=ENVIRONMENT,
        )
    (bundle / "program_1/predictions.csv").write_text("planted\n", encoding="utf-8")
    with pytest.raises(ValueError, match="candidate contains evaluator artifact"):
        evaluate_variant_program_natively(
            task_bundle_dir=bundle,
            evaluator_source_dir=evaluator,
            task_source_dir=task,
            program_index=1,
            python_bin=Path(sys.executable),
            timeout_seconds=30,
            environment=ENVIRONMENT,
        )
    (bundle / "program_1/predictions.csv").unlink()

    with pytest.raises(SandboxEvaluationError):
        evaluate_variant_program_natively(
            task_bundle_dir=bundle,
            evaluator_source_dir=evaluator,
            task_source_dir=task,
            program_index=1,
            python_bin=Path(sys.executable),
            timeout_seconds=30,
            environment={**ENVIRONMENT, "FAIL_EVAL": "1"},
        )
    assert not (bundle / "program_1/predictions.csv").exists()
    assert not (bundle / "program_1/exports").exists()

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
    assert (bundle / "program_1/exports/fold_0.csv").is_file()
    assert not (bundle / "program_1/undeclared.csv").exists()
    assert json.loads((bundle / "program_1/evaluation_manifest.json").read_text())[
        "promoted_deliverables"
    ] == ["exports/fold_0.csv", "predictions.csv"]

    # Direct harness_eval: when TASK_SOURCE_DIR is UNSET, forged experiment_dir manifest is ignored.
    exp_unset = tmp_path / "direct_unset"
    exp_unset.mkdir()
    make_program_dir(exp_unset / "program_1")
    (exp_unset / "evaluate.py").write_text((evaluator / "evaluate.py").read_text(), encoding="utf-8")
    _write_deliverables_manifest(exp_unset, ["predictions.csv"])
    rubrics_path = tmp_path / "rubrics.json"
    rubrics_path.write_text("[]", encoding="utf-8")
    clean_env = {k: v for k, v in os.environ.items() if k != "TASK_SOURCE_DIR"}
    assert (
        run_harness_evaluation(
            experiment_dir=exp_unset,
            attempt_id="a0",
            idea_id="i0",
            rubrics_path=rubrics_path,
            python_bin=sys.executable,
            global_memory_md=tmp_path / "m0.md",
            global_memory_jsonl=tmp_path / "m0.jsonl",
            timeout_seconds=30,
            environment=clean_env,
        )
        == 0
    )
    assert "promoted_deliverables" not in json.loads(
        (exp_unset / "program_1/evaluation_manifest.json").read_text()
    )

    # Direct harness_eval with TASK_SOURCE_DIR cleans up partial deliverables on failure.
    exp_fail = tmp_path / "direct_fail"
    exp_fail.mkdir()
    make_program_dir(exp_fail / "program_1")
    (exp_fail / "evaluate.py").write_text((evaluator / "evaluate.py").read_text(), encoding="utf-8")
    rc = run_harness_evaluation(
        experiment_dir=exp_fail,
        attempt_id="a1",
        idea_id="i1",
        rubrics_path=rubrics_path,
        python_bin=sys.executable,
        global_memory_md=tmp_path / "m1.md",
        global_memory_jsonl=tmp_path / "m1.jsonl",
        timeout_seconds=30,
        environment={**clean_env, "TASK_SOURCE_DIR": str(task), "FAIL_EVAL": "1"},
    )
    assert rc == 2
    assert not (exp_fail / "program_1/predictions.csv").exists()
    assert not (exp_fail / "program_1/exports").exists()

    # bootstrap_native_incumbent clears stale deliverables before run and records promoted ones.
    boot_exp = tmp_path / "boot_exp"
    boot_exp.mkdir()
    make_program_dir(boot_exp / "program_0")
    (boot_exp / "program_0/predictions.csv").write_text("stale\n", encoding="utf-8")
    (task / "evaluate.py").write_text((evaluator / "evaluate.py").read_text(), encoding="utf-8")
    assert (
        bootstrap_native_incumbent(
            program_dir=boot_exp / "program_0",
            task_dir=task,
            python_bin=sys.executable,
            timeout_seconds=30,
            environment=clean_env,
            gpu_evaluation=False,
        )
        == 0
    )
    assert (boot_exp / "program_0/predictions.csv").read_text(encoding="utf-8") == "id,y\nc1,-1.0\n"
    assert json.loads((boot_exp / "program_0/evaluation_manifest.json").read_text())[
        "promoted_deliverables"
    ] == ["exports/fold_0.csv", "predictions.csv"]

    # Sealed harness_eval rejects pre-planted declared deliverables.
    sealed_exp = tmp_path / "sealed_exp"
    sealed_exp.mkdir()
    make_program_dir(sealed_exp / "program_1")
    (sealed_exp / "evaluate.py").write_text("# placeholder\n", encoding="utf-8")
    (sealed_exp / "program_1/predictions.csv").write_text("forged\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="agent-created evaluator artifact is forbidden"):
        run_harness_evaluation(
            experiment_dir=sealed_exp,
            attempt_id="a2",
            idea_id="i2",
            rubrics_path=rubrics_path,
            python_bin=sys.executable,
            global_memory_md=tmp_path / "m2.md",
            global_memory_jsonl=tmp_path / "m2.jsonl",
            timeout_seconds=30,
            sealed_config=SealedHarnessConfig(
                task_source_dir=task,
                sandbox_image="sha256:test",
                sandbox_gpus=None,
                environment=ENVIRONMENT,
            ),
        )
