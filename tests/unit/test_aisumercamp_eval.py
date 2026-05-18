"""Unit tests for AISumerCamp qwen3-embedding evaluation helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.observability.evaluation.aisumercamp_eval import (
    EvalSample,
    RetrievedChunk,
    build_train_manifest,
    classify_badcase,
    compute_retrieval_metrics,
    load_env_file,
    load_train_samples,
    source_filename,
    validate_index_paths,
    validate_index_snapshot,
)


class FakeChromaCollection:
    def __init__(self) -> None:
        self.get_calls: list[dict] = []

    def count(self) -> int:
        return 2

    def get(self, **kwargs):
        self.get_calls.append(kwargs)
        ids = kwargs.get("ids")
        if ids:
            return {"ids": ids, "metadatas": [{"source_path": "/pdfs/report_a.pdf"}]}
        return {
            "ids": ["chunk-a", "chunk-b"],
            "metadatas": [
                {"source_path": "/pdfs/report_a.pdf"},
                {"source_path": "/pdfs/report_b.pdf"},
            ],
            "embeddings": [[0.0] * 1024],
        }


class BoolHostileEmbeddings(list):
    def __bool__(self) -> bool:
        raise ValueError("truth value is ambiguous")


class FakeChromaNumpyLikeCollection(FakeChromaCollection):
    def get(self, **kwargs):
        result = super().get(**kwargs)
        if "embeddings" in result:
            result["embeddings"] = BoolHostileEmbeddings(result["embeddings"])
        return result


def test_load_train_samples_accepts_aisumercamp_json_array(tmp_path: Path) -> None:
    train_path = tmp_path / "train.json"
    train_path.write_text(
        json.dumps(
            [
                {
                    "filename": "report_a.pdf",
                    "page": 3,
                    "question": "营收是多少？",
                    "answer": "100 万元",
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    samples = load_train_samples(train_path)

    assert samples == [
        EvalSample(
            sample_id="train-0001",
            filename="report_a.pdf",
            page="3",
            question="营收是多少？",
            answer="100 万元",
        )
    ]


def test_load_env_file_accepts_export_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text(
        "export DASHSCOPE_API_KEY=test-key\n"
        "export DASHSCOPE_BASE_URL=https://example.test/v1\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.delenv("DASHSCOPE_BASE_URL", raising=False)

    load_env_file(env_path)

    assert __import__("os").environ["DASHSCOPE_API_KEY"] == "test-key"
    assert __import__("os").environ["DASHSCOPE_BASE_URL"] == "https://example.test/v1"


def test_build_train_manifest_records_pdf_and_index_coverage(tmp_path: Path) -> None:
    pdf_root = tmp_path / "pdfs"
    pdf_root.mkdir()
    (pdf_root / "report_a.pdf").write_text("pdf", encoding="utf-8")
    samples = [
        EvalSample("train-0001", "report_a.pdf", "1", "Q1", "A1"),
        EvalSample("train-0002", "missing.pdf", "2", "Q2", "A2"),
    ]

    manifest = build_train_manifest(
        samples=samples,
        pdf_root=pdf_root,
        indexed_filenames={"report_a.pdf"},
    )

    assert manifest[0]["answer_length"] == 2
    assert manifest[0]["source_pdf_exists"] is True
    assert manifest[0]["source_pdf_indexed"] is True
    assert manifest[1]["source_pdf_exists"] is False
    assert manifest[1]["source_pdf_indexed"] is False


def test_build_train_manifest_normalizes_origin_pdf_filenames(tmp_path: Path) -> None:
    pdf_root = tmp_path / "pdfs"
    pdf_root.mkdir()
    (pdf_root / "report_a.pdf").write_text("pdf", encoding="utf-8")
    samples = [EvalSample("train-0001", "report_a.pdf", "1", "Q1", "A1")]

    manifest = build_train_manifest(
        samples=samples,
        pdf_root=pdf_root,
        indexed_filenames={"report_a_origin.pdf"},
    )

    assert manifest[0]["source_pdf_indexed"] is True


def test_source_filename_uses_file_name_and_normalizes_origin_suffix() -> None:
    assert source_filename({"file_name": "report_a_origin.pdf"}) == "report_a.pdf"


def test_compute_retrieval_metrics_uses_filename_hits_and_context_precision() -> None:
    samples = [
        EvalSample("train-0001", "gold.pdf", "1", "Q1", "A1"),
        EvalSample("train-0002", "other.pdf", "1", "Q2", "A2"),
    ]
    retrieved = {
        "train-0001": [
            RetrievedChunk("c1", 0.9, "wrong", {"source_path": "/x/noise.pdf"}),
            RetrievedChunk("c2", 0.8, "gold", {"source_path": "/x/gold.pdf"}),
            RetrievedChunk("c3", 0.7, "gold", {"source_path": "/x/gold.pdf"}),
        ],
        "train-0002": [
            RetrievedChunk("c4", 0.9, "wrong", {"source_path": "/x/noise.pdf"}),
        ],
    }

    metrics = compute_retrieval_metrics(samples, retrieved)

    assert metrics["filename_recall@1"] == pytest.approx(0.0)
    assert metrics["filename_recall@3"] == pytest.approx(0.5)
    assert metrics["mrr@10"] == pytest.approx(0.25)
    assert metrics["ndcg@10"] == pytest.approx(0.5 / 1.584962500721156)
    assert metrics["context_precision@10"] == pytest.approx(1 / 3)
    assert metrics["context_recall@10"] == pytest.approx(0.5)


def test_validate_index_snapshot_flags_missing_bm25_but_keeps_dense_available(
    tmp_path: Path,
) -> None:
    samples = [EvalSample("train-0001", "report_a.pdf", "1", "Q", "A")]

    result = validate_index_snapshot(
        chroma_collection=FakeChromaCollection(),
        bm25_path=tmp_path / "missing_bm25.json",
        samples=samples,
        expected_dimension=1024,
    )

    assert result["status"] == "invalid_sparse_index"
    assert result["dense_available"] is True
    assert result["hybrid_available"] is False
    assert result["chroma_count"] == 2
    assert result["indexed_pdf_count"] == 2


def test_validate_index_snapshot_flags_dimension_mismatch(tmp_path: Path) -> None:
    bm25_path = tmp_path / "bm25.json"
    bm25_path.write_text(
        json.dumps(
            {
                "metadata": {"num_docs": 1},
                "index": {
                    "营收": {
                        "postings": [{"chunk_id": "chunk-a", "tf": 1, "doc_length": 5}]
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    result = validate_index_snapshot(
        chroma_collection=FakeChromaCollection(),
        bm25_path=bm25_path,
        samples=[EvalSample("train-0001", "report_a.pdf", "1", "Q", "A")],
        expected_dimension=768,
    )

    assert result["status"] == "invalid_dimension"
    assert result["embedding_dimension"] == 1024


def test_validate_index_snapshot_handles_numpy_like_embeddings(tmp_path: Path) -> None:
    bm25_path = tmp_path / "bm25.json"
    bm25_path.write_text(
        json.dumps(
            {
                "metadata": {"num_docs": 1},
                "index": {
                    "营收": {
                        "postings": [{"chunk_id": "chunk-a", "tf": 1, "doc_length": 5}]
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    result = validate_index_snapshot(
        chroma_collection=FakeChromaNumpyLikeCollection(),
        bm25_path=bm25_path,
        samples=[EvalSample("train-0001", "report_a.pdf", "1", "Q", "A")],
        expected_dimension=1024,
    )

    assert result["status"] == "valid"
    assert result["embedding_dimension"] == 1024


def test_validate_index_paths_opens_chroma_with_project_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class FakeSettings:
        def __init__(self, anonymized_telemetry: bool, allow_reset: bool) -> None:
            self.anonymized_telemetry = anonymized_telemetry
            self.allow_reset = allow_reset

    class FakeClient:
        def __init__(self, path: str, settings: object | None = None) -> None:
            captured["path"] = path
            captured["settings"] = settings

        def get_collection(self, collection_name: str):
            raise RuntimeError(f"missing collection: {collection_name}")

    fake_chromadb = SimpleNamespace(PersistentClient=FakeClient)
    fake_config = SimpleNamespace(Settings=FakeSettings)
    monkeypatch.setitem(sys.modules, "chromadb", fake_chromadb)
    monkeypatch.setitem(sys.modules, "chromadb.config", fake_config)

    result = validate_index_paths(
        persist_directory=tmp_path,
        collection_name="missing",
        bm25_path=tmp_path / "bm25.json",
        samples=[],
    )

    settings = captured["settings"]
    assert result["status"] == "invalid_index"
    assert getattr(settings, "anonymized_telemetry") is False
    assert getattr(settings, "allow_reset") is True


def test_classify_badcase_distinguishes_index_and_retrieval_failures() -> None:
    indexed_missing = EvalSample("train-0001", "gold.pdf", "1", "Q", "A")
    indexed_missing.source_pdf_indexed = False
    assert classify_badcase(indexed_missing, []) == "index_missing"

    indexed = EvalSample("train-0002", "gold.pdf", "1", "Q", "A")
    indexed.source_pdf_indexed = True
    miss = [RetrievedChunk("c1", 0.9, "text", {"source_path": "/x/noise.pdf"})]
    assert classify_badcase(indexed, miss) == "retrieval_miss"

    late_hit = [
        *[RetrievedChunk(f"c{i}", 1.0, "text", {"source_path": "/x/noise.pdf"}) for i in range(10)],
        RetrievedChunk("c11", 0.1, "text", {"source_path": "/x/gold.pdf"}),
    ]
    assert classify_badcase(indexed, late_hit) == "ranking_error"
