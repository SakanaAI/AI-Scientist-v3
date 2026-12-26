"""Tests for the orchestrator-managed LaTeX watermark block."""

from __future__ import annotations

from src.orchestrator import paper_watermark as pw

_DOC_PREFIX = "\\documentclass{article}\n"
_DOC_SUFFIX = "\\begin{document}x\\end{document}\n"
_OLD_BLOCK = (
    f"{pw.WATERMARK_BLOCK_START}\nOLD\n{pw.WATERMARK_BLOCK_END}\n"
)


def test_add_watermark_inserts_once_when_absent() -> None:
    result = pw.add_watermark(_DOC_PREFIX + _DOC_SUFFIX)
    assert result.count(pw.WATERMARK_BLOCK_START) == 1
    assert result.count("\\newlength{\\watermarkTextWidth}") == 1
    assert result.startswith(_DOC_PREFIX)
    assert result.endswith(_DOC_SUFFIX)


def test_add_watermark_is_idempotent_for_single_block() -> None:
    once = pw.add_watermark(_DOC_PREFIX + _DOC_SUFFIX)
    assert pw.add_watermark(once) == once


def test_add_watermark_normalizes_adjacent_managed_blocks() -> None:
    src = _DOC_PREFIX + pw.build_watermark_block() * 2 + _DOC_SUFFIX
    result = pw.add_watermark(src)
    assert result.count(pw.WATERMARK_BLOCK_START) == 1
    assert result.count("\\newlength{\\watermarkTextWidth}") == 1
    assert result.count("\\usepackage{draftwatermark}") == 1
    assert pw.add_watermark(result) == result


def test_add_watermark_regenerates_all_stale_managed_blocks() -> None:
    src = _DOC_PREFIX + _OLD_BLOCK * 2 + _DOC_SUFFIX
    result = pw.add_watermark(src)
    assert result.count(pw.WATERMARK_BLOCK_START) == 1
    assert "OLD" not in result
    assert pw.add_watermark(result) == result


def test_add_watermark_normalizes_separated_blocks_and_keeps_text() -> None:
    src = (
        _DOC_PREFIX
        + pw.build_watermark_block()
        + "Some manuscript text.\n"
        + _OLD_BLOCK
        + _DOC_SUFFIX
    )
    result = pw.add_watermark(src)
    assert result.count(pw.WATERMARK_BLOCK_START) == 1
    assert "Some manuscript text." in result
    assert "OLD" not in result
    assert pw.add_watermark(result) == result


def test_strip_managed_block_removes_all_and_keeps_other_setups() -> None:
    other = "\\SetWatermarkText{Author setup}\n"
    src = _DOC_PREFIX + _OLD_BLOCK * 2 + other + _DOC_SUFFIX
    result = pw.strip_managed_block(src)
    assert pw.WATERMARK_BLOCK_START not in result
    assert "OLD" not in result
    assert other in result


def test_strip_managed_block_removes_separated_blocks_exactly() -> None:
    src = _DOC_PREFIX + _OLD_BLOCK + "Some manuscript text.\n" + _OLD_BLOCK + _DOC_SUFFIX
    # The regex's leading "\n?" consumes the newline directly before each marker.
    assert pw.strip_managed_block(src) == (
        "\\documentclass{article}" + "Some manuscript text." + _DOC_SUFFIX
    )


def test_add_watermark_keeps_placement_without_documentclass() -> None:
    src = "\\section{Fragment}\n" + _OLD_BLOCK * 2 + "tail\n"
    result = pw.add_watermark(src)
    assert result == "\\section{Fragment}" + pw.build_watermark_block() + "tail\n"
    assert pw.add_watermark(result) == result


def test_add_watermark_exact_output_for_separated_blocks() -> None:
    block = pw.build_watermark_block()
    src = _DOC_PREFIX + block + "Some manuscript text.\n" + _OLD_BLOCK + _DOC_SUFFIX
    assert pw.add_watermark(src) == _DOC_PREFIX + block + "Some manuscript text." + _DOC_SUFFIX
