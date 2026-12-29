"""A retried prune must not overwrite already archived history with reset files."""

import os

import pytest

import src.orchestrator.state as state


def _interrupt_before_memory_lock(monkeypatch):
    real_open = state._open_regular_file_at

    def failing_open(directory_fd, name, flags, *args, **kwargs):
        if name == state.MEMORY_LOCK_FILE:
            raise OSError("injected interruption before memory archive")
        return real_open(directory_fd, name, flags, *args, **kwargs)

    monkeypatch.setattr(state, "_open_regular_file_at", failing_open)


@pytest.mark.parametrize(
    ("prune_fn", "archive_name"),
    [
        (state.archive_for_prune, "chapter_001"),
        (state.archive_for_parallel_prune, "round_001"),
    ],
)
def test_retry_after_interrupted_prune_preserves_archive(
    tmp_path, monkeypatch, prune_fn, archive_name
):
    results = tmp_path / "results"
    memory = tmp_path / "memory"
    results.mkdir()
    memory.mkdir()
    original_ideas = '{"idea": "valuable"}\n'
    original_memory = "old memory\n"
    (results / state.IDEAS_HISTORY_FILE).write_text(original_ideas, encoding="utf-8")
    (memory / state.GLOBAL_MEMORY_MD_FILE).write_text(original_memory, encoding="utf-8")

    _interrupt_before_memory_lock(monkeypatch)
    with pytest.raises(OSError, match="injected interruption"):
        prune_fn(results, memory, 1)
    monkeypatch.undo()

    archive_dir = results / "_pruned" / archive_name
    assert (archive_dir / state.IDEAS_HISTORY_FILE).read_text(encoding="utf-8") == original_ideas

    prune_fn(results, memory, 1)

    assert (archive_dir / state.IDEAS_HISTORY_FILE).read_text(encoding="utf-8") == original_ideas
    assert (
        archive_dir / state.GLOBAL_MEMORY_MD_FILE
    ).read_text(encoding="utf-8") == original_memory
    assert (results / state.IDEAS_HISTORY_FILE).read_text(encoding="utf-8") == ""


def test_retry_does_not_duplicate_rows_after_failed_clear(tmp_path, monkeypatch):
    results = tmp_path / "results"
    memory = tmp_path / "memory"
    results.mkdir()
    memory.mkdir()
    original_ideas = '{"idea": "valuable"}\n'
    (results / state.IDEAS_HISTORY_FILE).write_text(original_ideas, encoding="utf-8")

    _interrupt_before_memory_lock(monkeypatch)
    with pytest.raises(OSError, match="injected interruption"):
        state.archive_for_prune(results, memory, 1)
    monkeypatch.undo()

    real_replace = state._replace_file_content_at

    def fail_clear(directory_fd, name, content, previous_stat):
        if name == state.IDEAS_HISTORY_FILE:
            raise OSError("injected interruption before reset")
        return real_replace(directory_fd, name, content, previous_stat)

    monkeypatch.setattr(state, "_replace_file_content_at", fail_clear)
    with pytest.raises(OSError, match="injected interruption before reset"):
        state.archive_for_prune(results, memory, 1)
    monkeypatch.undo()

    state.archive_for_prune(results, memory, 1)

    archive_dir = results / "_pruned" / "chapter_001"
    assert (
        archive_dir / state.IDEAS_HISTORY_FILE
    ).read_text(encoding="utf-8") == original_ideas
    assert (results / state.IDEAS_HISTORY_FILE).read_text(encoding="utf-8") == ""


def test_preserve_existing_still_populates_empty_archive_destination(tmp_path):
    archive_dir = tmp_path / "archive"
    source_dir = tmp_path / "source"
    archive_dir.mkdir()
    source_dir.mkdir()
    (archive_dir / state.IDEAS_HISTORY_FILE).write_text("", encoding="utf-8")
    (source_dir / state.IDEAS_HISTORY_FILE).write_text('{"idea": "fresh"}\n', encoding="utf-8")

    source_fd = state._open_memory_directory_no_follow(source_dir)
    archive_fd = state._open_memory_directory_no_follow(archive_dir)
    try:
        state._archive_regular_file_at(
            source_fd,
            state.IDEAS_HISTORY_FILE,
            archive_fd,
            preserve_existing=True,
        )
    finally:
        os.close(source_fd)
        os.close(archive_fd)

    assert (
        archive_dir / state.IDEAS_HISTORY_FILE
    ).read_text(encoding="utf-8") == '{"idea": "fresh"}\n'


def test_preserve_existing_rejects_non_regular_source(tmp_path):
    archive_dir = tmp_path / "archive"
    source_dir = tmp_path / "source"
    archive_dir.mkdir()
    source_dir.mkdir()
    outside = tmp_path / "outside.jsonl"
    outside.write_text("untouched\n", encoding="utf-8")
    (archive_dir / state.IDEAS_HISTORY_FILE).write_text('{"idea": "archived"}\n', encoding="utf-8")
    (source_dir / state.IDEAS_HISTORY_FILE).symlink_to(outside)

    source_fd = state._open_memory_directory_no_follow(source_dir)
    archive_fd = state._open_memory_directory_no_follow(archive_dir)
    try:
        result = state._archive_regular_file_at(
            source_fd,
            state.IDEAS_HISTORY_FILE,
            archive_fd,
            preserve_existing=True,
        )
    finally:
        os.close(source_fd)
        os.close(archive_fd)

    assert result is None
    assert (archive_dir / state.IDEAS_HISTORY_FILE).read_text(
        encoding="utf-8"
    ) == '{"idea": "archived"}\n'
    assert outside.read_text(encoding="utf-8") == "untouched\n"
