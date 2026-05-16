#!/usr/bin/env python
"""Batch preparse PDFs with MinerU and cache Markdown/content_list outputs."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

DEFAULT_BACKEND = "hybrid-auto-engine"
DEFAULT_METHOD = "auto"
DEFAULT_LANG = "ch"
DEFAULT_CONCURRENCY = 2
DEFAULT_CUDA_VISIBLE_DEVICES = "1,3"
DEFAULT_DATA_PARALLEL_SIZE = 2
DEFAULT_TENSOR_PARALLEL_SIZE = 1
DEFAULT_GPU_MEMORY_UTILIZATION = 0.75


def discover_pdf_files(path: str | Path) -> list[Path]:
    """Discover PDF files from a file or directory."""
    input_path = Path(path)
    if input_path.is_file():
        if input_path.suffix.lower() != ".pdf":
            raise ValueError(f"Input file is not a PDF: {input_path}")
        return [input_path]
    if input_path.is_dir():
        return sorted(
            item
            for item in input_path.rglob("*")
            if item.is_file() and item.suffix.lower() == ".pdf"
        )
    raise FileNotFoundError(f"Input path not found: {input_path}")


def build_mineru_command(
    input_path: str | Path,
    output_dir: str | Path,
    backend: str = DEFAULT_BACKEND,
    method: str = DEFAULT_METHOD,
    lang: str = DEFAULT_LANG,
    formula: bool = True,
    table: bool = True,
    image_analysis: bool = True,
    python_executable: str | None = None,
    extra_args: Sequence[str] | None = None,
) -> list[str]:
    """Build the MinerU CLI command."""
    command = [
        python_executable or sys.executable,
        "-m",
        "mineru.cli.client",
        "--path",
        str(input_path),
        "--output",
        str(output_dir),
        "--backend",
        backend,
        "--method",
        method,
        "--lang",
        lang,
        "--formula",
        _bool_cli_value(formula),
        "--table",
        _bool_cli_value(table),
        "--image-analysis",
        _bool_cli_value(image_analysis),
    ]
    if extra_args:
        command.extend(str(arg) for arg in extra_args)
    return command


def build_mineru_env(
    concurrency: int = DEFAULT_CONCURRENCY,
    base_env: Mapping[str, str] | None = None,
    cuda_visible_devices: str | None = None,
) -> dict[str, str]:
    """Build environment variables for the MinerU subprocess."""
    if concurrency < 1:
        raise ValueError("--concurrency must be >= 1")
    env = dict(base_env or os.environ)
    env["MINERU_API_MAX_CONCURRENT_REQUESTS"] = str(concurrency)
    if cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
    elif not env.get("CUDA_VISIBLE_DEVICES"):
        env["CUDA_VISIBLE_DEVICES"] = DEFAULT_CUDA_VISIBLE_DEVICES
    return env


def has_mineru_cache(
    pdf_path: str | Path,
    output_dir: str | Path,
    backend: str = DEFAULT_BACKEND,
    method: str = DEFAULT_METHOD,
) -> bool:
    """Return whether MinerU cache already exists for a PDF."""
    pdf = Path(pdf_path)
    cache_dir = _mineru_doc_dir(pdf, Path(output_dir), backend, method)
    return (
        (cache_dir / f"{pdf.stem}_content_list_v2.json").exists()
        or (cache_dir / f"{pdf.stem}.md").exists()
    )


def build_pending_mineru_commands(
    pdf_files: Sequence[Path],
    output_dir: str | Path,
    backend: str = DEFAULT_BACKEND,
    method: str = DEFAULT_METHOD,
    lang: str = DEFAULT_LANG,
    formula: bool = True,
    table: bool = True,
    image_analysis: bool = True,
    python_executable: str | None = None,
    extra_args: Sequence[str] | None = None,
) -> tuple[list[Path], list[Path], list[list[str]]]:
    """Build one MinerU command per PDF that is missing local cache."""
    pending: list[Path] = []
    skipped: list[Path] = []
    commands: list[list[str]] = []
    for pdf_file in pdf_files:
        if has_mineru_cache(pdf_file, output_dir, backend, method):
            skipped.append(pdf_file)
            continue
        pending.append(pdf_file)
        commands.append(
            build_mineru_command(
                input_path=pdf_file,
                output_dir=output_dir,
                backend=backend,
                method=method,
                lang=lang,
                formula=formula,
                table=table,
                image_analysis=image_analysis,
                python_executable=python_executable,
                extra_args=extra_args,
            )
        )
    return pending, skipped, commands


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", required=True, help="PDF file or directory to preparse.")
    parser.add_argument(
        "--collection",
        help="Collection name used to derive output dir when --output-dir is omitted.",
    )
    parser.add_argument("--output-dir", help="MinerU cache output directory.")
    parser.add_argument("--backend", default=DEFAULT_BACKEND)
    parser.add_argument("--method", default=DEFAULT_METHOD)
    parser.add_argument("--lang", default=DEFAULT_LANG)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument(
        "--cuda-visible-devices",
        default=None,
        help=(
            "CUDA devices visible to MinerU. Defaults to "
            f"{DEFAULT_CUDA_VISIBLE_DEVICES}; set to override."
        ),
    )
    parser.add_argument("--data-parallel-size", type=int, default=DEFAULT_DATA_PARALLEL_SIZE)
    parser.add_argument("--tensor-parallel-size", type=int, default=DEFAULT_TENSOR_PARALLEL_SIZE)
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=DEFAULT_GPU_MEMORY_UTILIZATION,
    )
    parser.add_argument("--formula", type=_parse_bool, default=True)
    parser.add_argument("--table", type=_parse_bool, default=True)
    parser.add_argument("--image-analysis", type=_parse_bool, default=True)
    parser.add_argument("--dry-run", action="store_true", help="Print command without running MinerU.")
    args, unknown_args = parser.parse_known_args(argv)
    args.extra_mineru_args = unknown_args
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    input_path = Path(args.path)
    output_dir = Path(args.output_dir) if args.output_dir else _default_output_dir(args.collection)
    pdf_files = discover_pdf_files(input_path)
    extra_args = _default_vllm_args(args)
    pending_files, skipped_files, commands = build_pending_mineru_commands(
        pdf_files=pdf_files,
        output_dir=output_dir,
        backend=args.backend,
        method=args.method,
        lang=args.lang,
        formula=args.formula,
        table=args.table,
        image_analysis=args.image_analysis,
        extra_args=extra_args,
    )
    env = build_mineru_env(
        args.concurrency,
        cuda_visible_devices=args.cuda_visible_devices,
    )

    print(f"Found PDFs: {len(pdf_files)}")
    print(f"Cached PDFs skipped: {len(skipped_files)}")
    print(f"PDFs to preparse: {len(pending_files)}")
    print(f"Output dir: {output_dir}")
    print(f"MINERU_API_MAX_CONCURRENT_REQUESTS={env['MINERU_API_MAX_CONCURRENT_REQUESTS']}")
    print(f"CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES', '')}")
    print("Commands:")
    for command in commands:
        print(" ".join(command))

    if args.dry_run:
        return 0
    if not commands:
        print("All PDFs already have MinerU cache; nothing to preparse.")
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    for index, command in enumerate(commands, start=1):
        input_path_for_log = command[command.index("--path") + 1]
        print(f"Running MinerU for missing PDF {index}/{len(commands)}: {input_path_for_log}")
        result = subprocess.run(command, env=env, check=False)
        if result.returncode != 0:
            return result.returncode
    return 0


def _default_output_dir(collection: str | None) -> Path:
    if not collection:
        raise ValueError("Either --output-dir or --collection is required.")
    return Path("data") / "mineru" / collection


def _mineru_doc_dir(
    pdf_path: Path,
    output_dir: Path,
    backend: str,
    method: str,
) -> Path:
    normalized_backend = backend.replace("-", "_")
    method_dir = f"hybrid_{method}" if normalized_backend.startswith("hybrid") else method
    return output_dir / pdf_path.stem / method_dir


def _bool_cli_value(value: bool) -> str:
    return "true" if value else "false"


def _default_vllm_args(args: argparse.Namespace) -> list[str]:
    extra_args = list(getattr(args, "extra_mineru_args", []))
    _append_flag_if_missing(extra_args, "--data-parallel-size", args.data_parallel_size)
    _append_flag_if_missing(extra_args, "--tensor-parallel-size", args.tensor_parallel_size)
    _append_flag_if_missing(extra_args, "--gpu-memory-utilization", args.gpu_memory_utilization)
    return extra_args


def _append_flag_if_missing(args: list[str], flag: str, value: int | float | str) -> None:
    if flag not in args:
        args.extend([flag, str(value)])


def _parse_bool(value: str) -> bool:
    normalized = value.lower()
    if normalized in {"1", "true", "yes", "y"}:
        return True
    if normalized in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value, got: {value}")


if __name__ == "__main__":
    raise SystemExit(main())
