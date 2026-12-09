"""Trust-boundary tests for cloning, incumbent matching, downstream selection, and final eval."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from src.final_evaluation.runner import (
    FinalEvaluationError,
    _file_digest,
    _seal_results,
    _tree_digest,
    _validate_metrics,
    verify_final_manifest,
)
from src.investigation.evaluation_evidence import evidence_metadata
from src.investigation.evaluation_usage import compute_usage
from src.investigation.harness_incumbent import seed_matches_validated_baseline
from src.investigation.program_clone import _spec_protected_roots, clone_program_dir
from src.investigation.program_spec import (
    ProgramCopySpec,
    ProgramEntrypoint,
    ProgramIntegrationSpec,
    ProgramSpec,
)
from src.investigation.task_contract import load_task_contract, task_scaffold_fingerprint
from src.pipeline.config import (
    investigation_completion_payload,
    investigation_completion_receipt_path,
)
from src.pipeline.downstream_selection import (
    load_downstream_selection,
    prepare_downstream_selection,
)
from src.variants_pipeline.deliverables import TASK_DELIVERABLES_FILENAME
from src.variants_pipeline.host_eval import _evaluate_brokered_search_locked
from tests.program_testutils import make_program_dir
from tests.variants.test_variants_host_eval import (
    ENVIRONMENT,
    IMAGE,
    _FakeBroker,
    _contract_workspace,
)


def _write_deliverables_manifest(task_dir: Path, deliverables: list[str]) -> Path:
    path = task_dir / TASK_DELIVERABLES_FILENAME
    path.write_text(
        json.dumps({"schema_version": 1, "deliverables": deliverables}, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def test_trusted_exclusions_ignore_tampered_manifest_in_clone_incumbent_and_downstream(
    tmp_path: Path,
) -> None:
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    _write_deliverables_manifest(task_dir, ["predictions.csv", "exports/fold_0.csv"])

    # _spec_protected_roots protects code_root and entrypoint root in addition to src/spec.
    custom_spec = ProgramSpec(
        schema_version=1,
        code_root="app",
        entrypoint=ProgramEntrypoint(path="runner.py", language="python", type="script"),
        copy=ProgramCopySpec(exclude=(), include=()),
        integration=ProgramIntegrationSpec(kind="generic", notes="", extra={}),
    )
    assert {"src", "program_spec.toml", "app", "runner.py"} <= _spec_protected_roots(custom_spec)

    # Fallback clone protects src, program_spec.toml, and entrypoint root against tampered manifest,
    # while excluding valid deliverables even when program_spec.toml sets include = ["**"].
    src_prog = tmp_path / "prog_custom"
    make_program_dir(src_prog)
    spec_text = (src_prog / "program_spec.toml").read_text(encoding="utf-8")
    (src_prog / "program_spec.toml").write_text(
        spec_text.replace("include = []", 'include = ["**"]'), encoding="utf-8"
    )
    (src_prog / "predictions.csv").write_text("id,y\n1,2\n", encoding="utf-8")
    (src_prog / "evaluation_manifest.json").write_text(
        json.dumps(
            {"promoted_deliverables": ["src", "program_spec.toml", "program.py", "predictions.csv"]}
        ),
        encoding="utf-8",
    )
    dst_prog = tmp_path / "prog_custom_clone"
    clone_program_dir(src_dir=src_prog, dst_dir=dst_prog)
    assert (dst_prog / "src/program.py").is_file()
    assert (dst_prog / "program_spec.toml").is_file()
    assert not (dst_prog / "predictions.csv").exists()

    # seed_matches_validated_baseline trusts ONLY task_source_dir, NEVER evaluation_manifest.json.
    baseline = tmp_path / "baseline"
    make_program_dir(baseline)
    (baseline / "predictions.csv").write_text("id,y\n1,2\n", encoding="utf-8")
    frozen = tmp_path / "frozen"
    clone_program_dir(src_dir=baseline, dst_dir=frozen, task_source_dir=task_dir)
    assert seed_matches_validated_baseline(frozen, baseline, task_source_dir=task_dir)

    # Tampered evaluation_manifest.json trying to hide an injected file or symlink fails match!
    (frozen / "evil.py").write_text("injected\n", encoding="utf-8")
    (frozen / "evaluation_manifest.json").write_text(
        json.dumps({"promoted_deliverables": ["evil.py"]}), encoding="utf-8"
    )
    assert not seed_matches_validated_baseline(frozen, baseline, task_source_dir=task_dir)
    (frozen / "evil.py").unlink()
    (frozen / "evil_link").symlink_to(tmp_path)
    (frozen / "evaluation_manifest.json").write_text(
        json.dumps({"promoted_deliverables": ["evil_link"]}), encoding="utf-8"
    )
    assert not seed_matches_validated_baseline(frozen, baseline, task_source_dir=task_dir)

    # downstream_selection uses host-owned run_dir/task, ignoring tampered evaluation_manifest.json.
    run_dir = tmp_path / "run"
    inv_dir = run_dir / "investigation"
    inv_dir.mkdir(parents=True)
    run_task = run_dir / "task"
    run_task.mkdir()
    _write_deliverables_manifest(run_task, ["predictions.csv"])
    prog = inv_dir / "exp_1/program_1"
    make_program_dir(prog)
    (prog / "helper.py").write_text("x = 1\n", encoding="utf-8")
    (prog / "predictions.csv").write_text("id,y\n1,2\n", encoding="utf-8")
    (prog / "metrics.json").write_text(json.dumps({"combined_score": 0.9}), encoding="utf-8")
    (prog / "correct.json").write_text(json.dumps({"correct": True}), encoding="utf-8")
    (prog / "rubric_status.json").write_text(json.dumps({"overall_pass": False}), encoding="utf-8")
    # Attacker tries to strip helper.py via evaluation_manifest.json: must be ignored!
    (prog / "evaluation_manifest.json").write_text(
        json.dumps(
            {
                "producer": "harness_eval",
                "program_id": "program_1",
                "attempt_id": "a1",
                "idea_id": "a1",
                "command": ["evaluate"],
                "started_at": "2026-01-01T00:00:00+00:00",
                "finished_at": "2026-01-01T00:00:01+00:00",
                "exit_code": 0,
                "returncode": 0,
                "promoted_deliverables": ["helper.py"],
            }
        ),
        encoding="utf-8",
    )
    baseline_prog = inv_dir / ".baseline/program_0"
    make_program_dir(baseline_prog)
    best_manifest = {
        "program_dir": str(baseline_prog),
        "entrypoint_path": "src/program.py",
        "combined_score": 0.5,
        "correct": True,
        "source_attempt_id": "bootstrap",
    }
    (inv_dir / "best_program_manifest.json").write_text(
        json.dumps(best_manifest), encoding="utf-8"
    )
    (inv_dir / "attempts_history.jsonl").write_text(
        json.dumps(
            {
                "experiment_dir": str(inv_dir / "exp_1"),
                "attempt_id": "a1",
                "metrics": {"combined_score": 0.9, "correct": True},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    investigation_completion_receipt_path(inv_dir).write_text(
        json.dumps(investigation_completion_payload(inv_dir)), encoding="utf-8"
    )

    selection = prepare_downstream_selection(inv_dir)
    assert selection is not None
    assert selection["selection_kind"] == "non_winner_candidate"
    assert selection["excluded_deliverables"] == ["predictions.csv"]
    frozen_downstream = run_dir / "downstream/program"
    assert (frozen_downstream / "helper.py").is_file()
    assert not (frozen_downstream / "predictions.csv").exists()
    assert load_downstream_selection(inv_dir) == selection


def test_brokered_search_and_final_evaluation_deliverables(tmp_path: Path) -> None:
    broker_root = tmp_path / "broker_root"
    broker_root.mkdir(mode=0o700)

    task_source, _base, program_dir = _contract_workspace(
        tmp_path / "allowed", metrics=["combined_score"], reset_sequence=[1]
    )
    contract_path = task_source / "task_contract.json"
    payload = json.loads(contract_path.read_text(encoding="utf-8"))
    payload["evaluators"]["deliverables"] = ["predictions.csv", "exports/optional.csv"]
    contract_path.write_text(json.dumps(payload), encoding="utf-8")
    contract = load_task_contract(contract_path)

    def _run_writing(*, extra_file: str, create_empty_exports: bool = False):
        def _run(command: list[str], **_: object) -> subprocess.CompletedProcess[bytes]:
            mount = next(
                v for v in command if v.startswith("type=bind,src=") and v.endswith(",dst=/results")
            )
            results = Path(mount.removeprefix("type=bind,src=").removesuffix(",dst=/results"))
            (results / "metrics.json").write_text(
                json.dumps({"combined_score": 0.92}), encoding="utf-8"
            )
            (results / "correct.json").write_text(json.dumps({"correct": True}), encoding="utf-8")
            (results / extra_file).write_text("id,y\nc1,-1.1\n", encoding="utf-8")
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
    assert (program_dir / "predictions.csv").read_text(encoding="utf-8") == "id,y\nc1,-1.1\n"
    assert not (program_dir / "exports").exists()
    assert json.loads((program_dir / "evaluation_manifest.json").read_text())[
        "promoted_deliverables"
    ] == ["predictions.csv"]

    # Final evaluation _validate_metrics and verify_final_manifest support evaluators.deliverables.
    final_out = tmp_path / "final_out"
    final_results = final_out / "results"
    (final_results / "exports").mkdir(parents=True)
    final_metric_names = tuple(m.name for m in contract.metrics.final)
    final_metrics = {name: 0.95 for name in final_metric_names}
    (final_results / "metrics.json").write_text(json.dumps(final_metrics), encoding="utf-8")
    (final_results / "correct.json").write_text(json.dumps({"correct": True}), encoding="utf-8")
    (final_results / "predictions.csv").write_text("id,y\nt1,-0.5\n", encoding="utf-8")
    (final_results / "exports/optional.csv").write_text("id,y\nt2,-0.7\n", encoding="utf-8")

    # Undeclared file or symlink rejected; declared regular deliverables accepted.
    (final_results / "extra.txt").write_text("bad\n", encoding="utf-8")
    with pytest.raises(FinalEvaluationError, match="undeclared"):
        _validate_metrics(
            final_results, final_metric_names, deliverable_paths=contract.evaluators.deliverables
        )
    (final_results / "extra.txt").unlink()

    outside = tmp_path / "outside_final.csv"
    outside.write_text("secret\n", encoding="utf-8")
    (final_results / "predictions.csv").unlink()
    (final_results / "predictions.csv").symlink_to(outside)
    with pytest.raises(FinalEvaluationError, match="undeclared"):
        _validate_metrics(
            final_results, final_metric_names, deliverable_paths=contract.evaluators.deliverables
        )
    (final_results / "predictions.csv").unlink()
    (final_results / "predictions.csv").write_text("id,y\nt1,-0.5\n", encoding="utf-8")

    assert _validate_metrics(
        final_results, final_metric_names, deliverable_paths=contract.evaluators.deliverables
    ) == (final_metrics, True)

    # Sealed final_manifest.json verifies both WITH and WITHOUT task_dir.
    results_digest = _tree_digest(final_results)
    expected_evidence = evidence_metadata(final_results)
    expected_evidence.pop("path", None)
    _seal_results(final_results)
    program_clean = tmp_path / "final_prog"
    make_program_dir(program_clean)
    invocation = {
        "schema_version": 1,
        "status": "started",
        "started_at": "2026-01-01T00:00:00+00:00",
        "task_tree_sha256": task_scaffold_fingerprint(task_source),
        "evaluator_sha256": _file_digest(task_source / contract.evaluators.final),
        "program_tree_sha256": _tree_digest(program_clean),
    }
    (final_out / "invocation.json").write_text(json.dumps(invocation), encoding="utf-8")
    final_manifest = {
        **invocation,
        "schema_version": 3,
        "status": "completed",
        "completed_at": "2026-01-01T00:01:00+00:00",
        "correct": True,
        "outcome": "qualified",
        "metrics": final_metrics,
        "declared_final_metrics": list(final_metric_names),
        "results_tree_sha256": results_digest,
        "evaluation_evidence": expected_evidence,
        "compute_usage": compute_usage(
            wall_clock_limit_seconds=contract.compute.final.wall_clock_seconds,
            elapsed_seconds=1.0,
            max_rpc_calls=contract.compute.final.max_candidate_rpc_calls,
            rpc_calls=1,
            outcome="completed",
        ),
        "promoted_deliverables": ["exports/optional.csv", "predictions.csv"],
    }
    (final_out / "final_manifest.json").write_text(json.dumps(final_manifest), encoding="utf-8")
    assert verify_final_manifest(final_out)["promoted_deliverables"] == [
        "exports/optional.csv",
        "predictions.csv",
    ]
    assert verify_final_manifest(final_out, task_dir=task_source, program_dir=program_clean)[
        "promoted_deliverables"
    ] == ["exports/optional.csv", "predictions.csv"]

    # Manifest listing an undeclared deliverable relative to task contract is rejected!
    (final_out / "final_manifest.json").write_text(
        json.dumps({**final_manifest, "promoted_deliverables": ["not_in_contract.csv"]}),
        encoding="utf-8",
    )
    with pytest.raises(FinalEvaluationError, match="undeclared"):
        verify_final_manifest(final_out, task_dir=task_source, program_dir=program_clean)
