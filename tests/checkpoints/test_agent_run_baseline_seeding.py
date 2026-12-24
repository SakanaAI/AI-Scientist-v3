"""Edge-case and parallel-aggregation tests for agent-run baseline seeding."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.investigation.files import evaluation_results_complete
from src.investigation.harness_incumbent import reconcile_agent_run_incumbent
from src.investigation.main_entry import _freeze_seed_program
from src.investigation.parallel_helpers import (
    ParallelWorkerPlan,
    ParallelWorkerResult,
    aggregate_parallel_worker_outputs,
)
from src.orchestrator import state as state_store
from src.pipeline.config import investigation_completion_payload
from tests.program_testutils import write_program_entrypoint, write_program_spec_toml


def _program(program_dir: Path, body: str = "print('ok')\n") -> Path:
    write_program_spec_toml(program_dir, entrypoint="program.py")
    write_program_entrypoint(program_dir, body, entrypoint="program.py")
    return program_dir


def test_agent_run_resume_handles_manifestless_oversized_legacy_root_and_missing_spec(
    tmp_path: Path,
) -> None:
    task_dir = tmp_path / "task"
    seed = _program(task_dir / "program_0")
    results_dir = tmp_path / "results"
    frozen = _freeze_seed_program(seed, results_dir)

    # manifest-less (legacy) superior candidate is preserved and legacy program_path is dropped
    manifestless = _program(results_dir / "ideas" / "01_legacy" / "program_1")
    (manifestless / "metrics.json").write_text(json.dumps({"combined_score": 0.8}), encoding="utf-8")
    (manifestless / "correct.json").write_text('{"correct": true}', encoding="utf-8")
    best: dict[str, Any] = {
        "program_path": str(manifestless / "src" / "program.py"),
        "combined_score": 0.8,
        "correct": True,
        "source_attempt_id": "idea_0001_attempt_01",
    }
    outer: dict[str, Any] = {}
    assert reconcile_agent_run_incumbent(
        task_dir=task_dir,
        results_dir=results_dir,
        seed_program_dir=frozen,
        baseline_score=0.6,
        baseline_correct=True,
        best_manifest=best,
        outer_state=outer,
        validated_baseline_program_dir=frozen,
    )
    assert best["program_dir"] == str(manifestless.resolve())
    assert best["source_attempt_id"] == "idea_0001_attempt_01"
    assert "program_path" not in best

    # > 1 MiB evaluation_manifest.json fails closed rather than bypassing program_id checks
    oversized = _program(results_dir / "ideas" / "02_big" / "program_1")
    (oversized / "metrics.json").write_text(json.dumps({"combined_score": 0.99}), encoding="utf-8")
    (oversized / "correct.json").write_text('{"correct": true}', encoding="utf-8")
    (oversized / "evaluation_manifest.json").write_text(
        json.dumps(
            {
                "producer": "isolated_evaluator",
                "schema_version": 1,
                "program_id": "program_9",
                "output_dir": "../.evaluation_outputs/program_1/attempt_1",
                "returncode": 0,
                "published_summaries": ["metrics.json", "correct.json"],
                "padding": "x" * (1024 * 1024 + 64),
            }
        ),
        encoding="utf-8",
    )
    oversized_best: dict[str, Any] = {
        "program_dir": str(oversized),
        "combined_score": 0.99,
        "correct": True,
        "source_attempt_id": "idea_0002_attempt_01",
    }
    assert reconcile_agent_run_incumbent(
        task_dir=task_dir,
        results_dir=results_dir,
        seed_program_dir=frozen,
        baseline_score=0.6,
        baseline_correct=True,
        best_manifest=oversized_best,
        outer_state={},
        validated_baseline_program_dir=frozen,
    )
    assert oversized_best["program_dir"] == str(frozen)
    assert oversized_best["source_attempt_id"] == "bootstrap"

    # results_dir itself and candidates missing program_spec/entrypoint are rejected
    (results_dir / "metrics.json").write_text(json.dumps({"combined_score": 9.0}), encoding="utf-8")
    (results_dir / "correct.json").write_text('{"correct": true}', encoding="utf-8")
    write_program_spec_toml(results_dir, entrypoint="program.py")
    write_program_entrypoint(results_dir, "print('root')\n", entrypoint="program.py")
    root_best: dict[str, Any] = {
        "program_dir": str(results_dir),
        "combined_score": 9.0,
        "correct": True,
        "source_attempt_id": "attempt_root",
    }
    assert reconcile_agent_run_incumbent(
        task_dir=task_dir,
        results_dir=results_dir,
        seed_program_dir=frozen,
        baseline_score=0.6,
        baseline_correct=True,
        best_manifest=root_best,
        outer_state={},
        validated_baseline_program_dir=frozen,
    )
    assert root_best["source_attempt_id"] == "bootstrap"

    no_entry = _program(results_dir / "ideas" / "03_broken" / "program_1")
    (no_entry / "src" / "program.py").unlink()
    (no_entry / "metrics.json").write_text(json.dumps({"combined_score": 9.0}), encoding="utf-8")
    (no_entry / "correct.json").write_text('{"correct": true}', encoding="utf-8")
    broken_best: dict[str, Any] = {
        "program_dir": str(no_entry),
        "combined_score": 9.0,
        "correct": True,
        "source_attempt_id": "attempt_broken",
    }
    assert reconcile_agent_run_incumbent(
        task_dir=task_dir,
        results_dir=results_dir,
        seed_program_dir=frozen,
        baseline_score=0.6,
        baseline_correct=True,
        best_manifest=broken_best,
        outer_state={},
        validated_baseline_program_dir=frozen,
    )
    assert broken_best["source_attempt_id"] == "bootstrap"


def test_evaluation_results_complete_rejects_bool_returncode_and_unhashable_summaries(
    tmp_path: Path,
) -> None:
    bool_rc = tmp_path / "bool_rc"
    bool_rc.mkdir()
    (bool_rc / "evaluation_manifest.json").write_text(
        json.dumps(
            {
                "producer": "isolated_evaluator",
                "schema_version": 1,
                "output_dir": "../out",
                "returncode": False,
                "published_summaries": ["metrics.json", "correct.json"],
            }
        ),
        encoding="utf-8",
    )
    assert not evaluation_results_complete(bool_rc)

    unhashable = tmp_path / "unhashable"
    unhashable.mkdir()
    (unhashable / "evaluation_manifest.json").write_text(
        json.dumps(
            {
                "producer": "isolated_evaluator",
                "schema_version": 1,
                "output_dir": "../out",
                "returncode": 0,
                "published_summaries": [{"name": "metrics.json"}, "correct.json"],
            }
        ),
        encoding="utf-8",
    )
    assert not evaluation_results_complete(unhashable)


def test_parallel_aggregation_preserves_seeded_baseline_and_promotes_superior_worker(
    tmp_path: Path,
) -> None:
    def _worker_result(results_dir: Path, worker_index: int) -> ParallelWorkerResult:
        worker_dir = results_dir / f"worker_{worker_index:02d}"
        worker_dir.mkdir(parents=True, exist_ok=True)
        plan = ParallelWorkerPlan(
            worker_index=worker_index,
            assigned_cycles=1,
            cycle_start=worker_index,
            cycle_end=worker_index,
            results_dir=worker_dir,
            command=["python", "-m", "src.investigation.cli"],
        )
        return ParallelWorkerResult(
            plan=plan,
            exit_code=0,
            log_path=worker_dir / "worker.log",
            elapsed_seconds=1.0,
            output_tail="",
        )

    # all workers retain seeded baseline -> completed_no_winner
    no_win_root = tmp_path / "parallel_no_winner"
    seed = _program(no_win_root / "task" / "program_0")
    results_dir = no_win_root / "investigation"
    root_seed = _freeze_seed_program(seed, results_dir)
    workers = [_worker_result(results_dir, 1), _worker_result(results_dir, 2)]
    for worker in workers:
        worker_seed = _freeze_seed_program(root_seed, worker.plan.results_dir)
        best = state_store.load_or_init_best_manifest(worker.plan.results_dir, worker_seed, False)
        outer = state_store.load_or_init_outer_state(worker.plan.results_dir, worker_seed, False)
        assert reconcile_agent_run_incumbent(
            task_dir=no_win_root / "task",
            results_dir=worker.plan.results_dir,
            seed_program_dir=worker_seed,
            baseline_score=0.6286,
            baseline_correct=True,
            best_manifest=best,
            outer_state=outer,
            validated_baseline_program_dir=worker_seed,
        )
        state_store.save_best_manifest(worker.plan.results_dir, best)

    aggregate_parallel_worker_outputs(
        results_dir=results_dir,
        seed_program_dir=root_seed,
        worker_results=workers,
        log_event_fn=lambda *_args, **_kwargs: None,
    )
    no_win_manifest = state_store.load_json(results_dir / state_store.BEST_MANIFEST_FILE)
    assert isinstance(no_win_manifest, dict)
    assert no_win_manifest["source_attempt_id"] == "bootstrap"
    assert no_win_manifest["combined_score"] == 0.6286
    no_win_completion = investigation_completion_payload(results_dir)
    assert no_win_completion is not None
    assert no_win_completion["outcome"] == "completed_no_winner"

    # one worker beats baseline -> winner
    win_root = tmp_path / "parallel_winner"
    win_seed = _program(win_root / "task" / "program_0")
    win_results = win_root / "investigation"
    win_root_seed = _freeze_seed_program(win_seed, win_results)
    w1, w2 = _worker_result(win_results, 1), _worker_result(win_results, 2)
    w1_seed = _freeze_seed_program(win_root_seed, w1.plan.results_dir)
    w1_best = state_store.load_or_init_best_manifest(w1.plan.results_dir, w1_seed, False)
    assert reconcile_agent_run_incumbent(
        task_dir=win_root / "task",
        results_dir=w1.plan.results_dir,
        seed_program_dir=w1_seed,
        baseline_score=0.6286,
        baseline_correct=True,
        best_manifest=w1_best,
        outer_state={},
        validated_baseline_program_dir=w1_seed,
    )
    state_store.save_best_manifest(w1.plan.results_dir, w1_best)

    w2_cand = _program(w2.plan.results_dir / "ideas" / "01_a" / "program_1")
    state_store.save_best_manifest(
        w2.plan.results_dir,
        {
            "program_dir": str(w2_cand),
            "entrypoint_path": "src/program.py",
            "combined_score": 0.72,
            "correct": True,
            "source_attempt_id": "idea_0002_attempt_01",
        },
    )
    aggregate_parallel_worker_outputs(
        results_dir=win_results,
        seed_program_dir=win_root_seed,
        worker_results=[w1, w2],
        log_event_fn=lambda *_args, **_kwargs: None,
    )
    win_manifest = state_store.load_json(win_results / state_store.BEST_MANIFEST_FILE)
    assert isinstance(win_manifest, dict)
    assert win_manifest["source_attempt_id"] == "idea_0002_attempt_01"
    assert win_manifest["combined_score"] == 0.72
    win_completion = investigation_completion_payload(win_results)
    assert win_completion is not None
    assert win_completion["outcome"] == "winner"
