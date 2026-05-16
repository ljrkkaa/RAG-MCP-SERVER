"""Tests for MinerU batch preparse command construction."""

from __future__ import annotations

from pathlib import Path

from scripts.preparse_mineru import (
    build_mineru_command,
    build_mineru_env,
    build_pending_mineru_commands,
    discover_pdf_files,
    has_mineru_cache,
)


def test_discover_pdf_files_accepts_file_and_directory(tmp_path: Path) -> None:
    pdf_a = tmp_path / "a.pdf"
    pdf_b = tmp_path / "nested" / "b.PDF"
    txt = tmp_path / "skip.txt"
    pdf_b.parent.mkdir()
    pdf_a.write_bytes(b"%PDF-a")
    pdf_b.write_bytes(b"%PDF-b")
    txt.write_text("skip", encoding="utf-8")

    assert discover_pdf_files(pdf_a) == [pdf_a]
    assert discover_pdf_files(tmp_path) == [pdf_a, pdf_b]


def test_build_mineru_command_uses_expected_defaults(tmp_path: Path) -> None:
    input_path = tmp_path / "pdfs"
    output_dir = tmp_path / "out"

    command = build_mineru_command(
        input_path=input_path,
        output_dir=output_dir,
        backend="hybrid-auto-engine",
        method="auto",
        lang="ch",
        formula=True,
        table=True,
        image_analysis=True,
    )

    assert command[:3] == [str(Path(command[0])), "-m", "mineru.cli.client"]
    assert command[command.index("--path") + 1] == str(input_path)
    assert command[command.index("--output") + 1] == str(output_dir)
    assert command[command.index("--backend") + 1] == "hybrid-auto-engine"
    assert command[command.index("--method") + 1] == "auto"
    assert command[command.index("--lang") + 1] == "ch"
    assert command[command.index("--formula") + 1] == "true"
    assert command[command.index("--table") + 1] == "true"
    assert command[command.index("--image-analysis") + 1] == "true"


def test_build_mineru_command_appends_extra_args(tmp_path: Path) -> None:
    command = build_mineru_command(
        input_path=tmp_path / "pdfs",
        output_dir=tmp_path / "out",
        extra_args=["--data-parallel-size", "2"],
    )

    assert command[-2:] == ["--data-parallel-size", "2"]


def test_build_mineru_env_sets_concurrency() -> None:
    env = build_mineru_env(concurrency=2, base_env={"KEEP": "yes"})

    assert env["KEEP"] == "yes"
    assert env["MINERU_API_MAX_CONCURRENT_REQUESTS"] == "2"
    assert env["CUDA_VISIBLE_DEVICES"] == "1,3"


def test_build_mineru_env_preserves_existing_cuda_visible_devices() -> None:
    env = build_mineru_env(concurrency=1, base_env={"CUDA_VISIBLE_DEVICES": "0"})

    assert env["CUDA_VISIBLE_DEVICES"] == "0"


def test_build_mineru_env_allows_cuda_visible_devices_override() -> None:
    env = build_mineru_env(
        concurrency=1,
        base_env={"CUDA_VISIBLE_DEVICES": "0"},
        cuda_visible_devices="3",
    )

    assert env["CUDA_VISIBLE_DEVICES"] == "3"


def test_has_mineru_cache_detects_existing_content_list(tmp_path: Path) -> None:
    pdf = tmp_path / "report.pdf"
    output_dir = tmp_path / "mineru"
    cache_dir = output_dir / "report" / "hybrid_auto"
    cache_dir.mkdir(parents=True)
    pdf.write_bytes(b"%PDF-report")
    (cache_dir / "report_content_list_v2.json").write_text("[]", encoding="utf-8")

    assert has_mineru_cache(pdf, output_dir)


def test_build_pending_mineru_commands_skips_cached_pdfs(tmp_path: Path) -> None:
    pdf_dir = tmp_path / "pdfs"
    output_dir = tmp_path / "mineru"
    cached_pdf = pdf_dir / "cached.pdf"
    missing_pdf = pdf_dir / "missing.pdf"
    cache_dir = output_dir / "cached" / "hybrid_auto"
    pdf_dir.mkdir()
    cache_dir.mkdir(parents=True)
    cached_pdf.write_bytes(b"%PDF-cached")
    missing_pdf.write_bytes(b"%PDF-missing")
    (cache_dir / "cached.md").write_text("# cached", encoding="utf-8")

    pending, skipped, commands = build_pending_mineru_commands(
        pdf_files=[cached_pdf, missing_pdf],
        output_dir=output_dir,
        extra_args=["--data-parallel-size", "1"],
    )

    assert pending == [missing_pdf]
    assert skipped == [cached_pdf]
    assert len(commands) == 1
    assert commands[0][commands[0].index("--path") + 1] == str(missing_pdf)
