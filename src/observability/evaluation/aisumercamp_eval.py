"""AISumerCamp qwen3-embedding evaluation workflow.

This module implements the read-only evaluation described in
``docs/aisumercamp-qwen3e06b-evaluation-plan.md``.  It validates an existing
Chroma/BM25 index, runs dense and hybrid retrieval, optionally runs Qwen answer
generation plus LLM-as-judge, and writes reproducible result artifacts.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import shutil
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from src.core.settings import Settings, load_settings, resolve_path
from src.core.types import RetrievalResult

COLLECTION_NAME = "aisumercamp_qwen3e06b"
DEFAULT_TRAIN_PATH = Path("AISumerCamp_multiModal_RAG/datas/train.json")
DEFAULT_PDF_ROOT = Path("AISumerCamp_multiModal_RAG/datas/财报数据库")
DEFAULT_CONFIG_PATH = Path("config/experiments/aisumercamp_qwen3e06b.yaml")
DEFAULT_LLM_CONFIG_PATH = Path("config/settings.yaml")
DEFAULT_OUTPUT_DIR = Path("results/aisumercamp_qwen3e06b_eval")
DEFAULT_BM25_PATH = (
    Path("data/db/bm25")
    / COLLECTION_NAME
    / f"{COLLECTION_NAME}_bm25.json"
)
GENERATION_PROMPT_TEMPLATE = """你是一名严谨的金融研报问答助手。请只根据给定检索上下文回答问题。
如果上下文不足以回答，请回答“根据已检索到的材料无法确定”。

输出必须是 JSON：
{{
  "answer": "简洁但完整的中文答案",
  "supporting_filename": "最主要依据的文件名",
  "supporting_page": "如上下文包含页码则填写页码，否则为空字符串",
  "confidence": "high|medium|low"
}}

问题：
{question}

检索上下文：
{context}
"""
JUDGE_PROMPT_TEMPLATE = """你是评测员。请根据问题、参考答案、模型答案、检索上下文进行评分。

评分维度：
1. correctness: 模型答案与参考答案语义一致程度，0-5。
2. faithfulness: 模型答案是否被检索上下文支持，0-5。
3. relevancy: 模型答案是否直接回答问题，0-5。

只输出 JSON：
{{
  "correctness": 0,
  "faithfulness": 0,
  "relevancy": 0,
  "reason": "一句话说明主要问题"
}}

问题：
{question}

参考答案：
{gold_answer}

模型答案：
{pred_answer}

检索上下文：
{context}
"""


@dataclass
class EvalSample:
    """One AISumerCamp train sample."""

    sample_id: str
    filename: str
    page: str
    question: str
    answer: str
    source_pdf_exists: bool = False
    source_pdf_indexed: bool = False


@dataclass(frozen=True)
class RetrievedChunk:
    """Serializable retrieval hit used by metrics and output artifacts."""

    chunk_id: str
    score: float
    text: str
    metadata: Mapping[str, Any]

    @property
    def source_filename(self) -> str:
        return source_filename(self.metadata)

    @classmethod
    def from_result(cls, result: RetrievalResult) -> RetrievedChunk:
        return cls(
            chunk_id=result.chunk_id,
            score=float(result.score),
            text=result.text or "",
            metadata=result.metadata or {},
        )


def load_env_file(path: str | Path) -> None:
    """Load simple KEY=VALUE pairs from a dotenv file without printing secrets."""

    env_path = resolve_path(path)
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key.removeprefix("export ").strip()
        value = value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


def load_train_samples(path: str | Path) -> list[EvalSample]:
    """Load AISumerCamp train.json as EvalSample objects."""

    train_path = resolve_path(path)
    data = json.loads(train_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("AISumerCamp train.json must be a JSON array")

    samples: list[EvalSample] = []
    for index, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"train item #{index} must be an object")
        for field in ("filename", "page", "question", "answer"):
            if field not in item:
                raise ValueError(f"train item #{index} missing field: {field}")
        samples.append(
            EvalSample(
                sample_id=f"train-{index:04d}",
                filename=str(item["filename"]),
                page=str(item["page"]),
                question=str(item["question"]),
                answer=str(item["answer"]),
            )
        )
    return samples


def build_train_manifest(
    samples: Sequence[EvalSample],
    pdf_root: str | Path,
    indexed_filenames: Iterable[str],
) -> list[dict[str, Any]]:
    """Build the required train manifest with source existence and coverage."""

    root = resolve_path(pdf_root)
    indexed = {
        source_filename({"source_path": name})
        for name in indexed_filenames
    }
    manifest: list[dict[str, Any]] = []
    for sample in samples:
        sample.source_pdf_exists = (root / sample.filename).exists()
        sample.source_pdf_indexed = sample.filename in indexed
        manifest.append(
            {
                "sample_id": sample.sample_id,
                "filename": sample.filename,
                "page": sample.page,
                "question": sample.question,
                "answer": sample.answer,
                "answer_length": len(sample.answer),
                "source_pdf_exists": sample.source_pdf_exists,
                "source_pdf_indexed": sample.source_pdf_indexed,
            }
        )
    return manifest


def source_filename(metadata: Mapping[str, Any] | None) -> str:
    """Extract basename(source_path) from chunk metadata."""

    if not metadata:
        return ""
    source = (
        metadata.get("source_path")
        or metadata.get("source")
        or metadata.get("filename")
        or metadata.get("file_name")
        or ""
    )
    name = Path(str(source)).name
    if name.endswith("_origin.pdf"):
        return name.removesuffix("_origin.pdf") + ".pdf"
    if name.endswith("_origin.PDF"):
        return name.removesuffix("_origin.PDF") + ".PDF"
    return name


def compute_retrieval_metrics(
    samples: Sequence[EvalSample],
    retrieved_by_sample: Mapping[str, Sequence[RetrievedChunk]],
) -> dict[str, float]:
    """Compute filename-level retrieval metrics from the evaluation plan."""

    if not samples:
        return {}

    recall_sums = {1: 0.0, 3: 0.0, 5: 0.0, 10: 0.0}
    mrr_sum = 0.0
    ndcg_sum = 0.0
    precision_sum = 0.0
    context_recall_sum = 0.0

    for sample in samples:
        hits = list(retrieved_by_sample.get(sample.sample_id, []))
        hit_positions = [
            index
            for index, chunk in enumerate(hits[:10], start=1)
            if chunk.source_filename == sample.filename
        ]
        for k in recall_sums:
            recall_sums[k] += 1.0 if any(position <= k for position in hit_positions) else 0.0
        if hit_positions:
            first = hit_positions[0]
            mrr_sum += 1.0 / first
            ndcg_sum += 1.0 / math.log2(first + 1)
            context_recall_sum += 1.0
        top_10 = hits[:10]
        if top_10:
            precision_sum += sum(
                1 for chunk in top_10 if chunk.source_filename == sample.filename
            ) / len(top_10)

    count = float(len(samples))
    metrics = {f"filename_recall@{k}": value / count for k, value in recall_sums.items()}
    metrics["mrr@10"] = mrr_sum / count
    metrics["ndcg@10"] = ndcg_sum / count
    metrics["context_precision@10"] = precision_sum / count
    metrics["context_recall@10"] = context_recall_sum / count
    return metrics


def validate_index_snapshot(
    chroma_collection: Any,
    bm25_path: str | Path,
    samples: Sequence[EvalSample],
    expected_dimension: int = 1024,
) -> dict[str, Any]:
    """Validate an already opened Chroma collection plus BM25 JSON file."""

    result: dict[str, Any] = {
        "status": "valid",
        "dense_available": False,
        "hybrid_available": False,
        "checks": [],
        "chroma_count": 0,
        "embedding_dimension": None,
        "indexed_pdf_count": 0,
        "bm25_num_docs": 0,
        "missing_train_filenames": [],
    }

    try:
        chroma_count = int(chroma_collection.count())
    except Exception as exc:
        result["status"] = "invalid_index"
        result["checks"].append({"name": "chroma_count", "passed": False, "error": str(exc)})
        return result

    result["chroma_count"] = chroma_count
    if chroma_count <= 0:
        result["status"] = "invalid_index"
        result["checks"].append({"name": "chroma_count_gt_zero", "passed": False})
        return result
    result["dense_available"] = True
    result["checks"].append({"name": "chroma_count_gt_zero", "passed": True})

    snapshot = chroma_collection.get(
        limit=min(chroma_count, 100_000),
        include=["metadatas", "embeddings"],
    )
    embeddings = snapshot.get("embeddings")
    if embeddings is not None and len(embeddings) > 0:
        result["embedding_dimension"] = len(embeddings[0])
        if result["embedding_dimension"] != expected_dimension:
            result["status"] = "invalid_dimension"
            result["checks"].append(
                {
                    "name": "embedding_dimension",
                    "passed": False,
                    "expected": expected_dimension,
                    "actual": result["embedding_dimension"],
                }
            )
            return result
    result["checks"].append({"name": "embedding_dimension", "passed": True})

    metadatas = snapshot.get("metadatas") or []
    indexed_filenames = {
        source_filename(metadata)
        for metadata in metadatas
        if source_filename(metadata)
    }
    result["indexed_pdf_count"] = len(indexed_filenames)

    bm25_file = resolve_path(bm25_path)
    if not bm25_file.exists():
        result["status"] = "invalid_sparse_index"
        result["checks"].append({"name": "bm25_exists", "passed": False})
        return result

    bm25_data = json.loads(bm25_file.read_text(encoding="utf-8"))
    bm25_metadata = bm25_data.get("metadata", {})
    result["bm25_num_docs"] = int(bm25_metadata.get("num_docs") or 0)
    if result["bm25_num_docs"] <= 0:
        result["status"] = "invalid_sparse_index"
        result["checks"].append({"name": "bm25_num_docs_gt_zero", "passed": False})
        return result
    result["checks"].append({"name": "bm25_num_docs_gt_zero", "passed": True})

    missing = sorted(
        {sample.filename for sample in samples}
        - indexed_filenames
    )
    result["missing_train_filenames"] = missing
    if missing:
        result["status"] = "invalid_coverage"
        result["checks"].append({"name": "train_pdf_coverage", "passed": False})
        return result
    result["checks"].append({"name": "train_pdf_coverage", "passed": True})

    sample_chunk_id = _first_bm25_chunk_id(bm25_data)
    if sample_chunk_id:
        join = chroma_collection.get(ids=[sample_chunk_id], include=["metadatas"])
        if not join.get("ids"):
            result["status"] = "invalid_sparse_join"
            result["checks"].append({"name": "bm25_chroma_join", "passed": False})
            return result
    result["checks"].append({"name": "bm25_chroma_join", "passed": True})
    result["hybrid_available"] = True
    return result


def validate_index_paths(
    persist_directory: str | Path,
    collection_name: str,
    bm25_path: str | Path,
    samples: Sequence[EvalSample],
    expected_dimension: int = 1024,
) -> dict[str, Any]:
    """Open Chroma read-only in spirit and validate paths without repairing them."""

    persist_dir = resolve_path(persist_directory)
    if not persist_dir.exists():
        return {
            "status": "invalid_index",
            "dense_available": False,
            "hybrid_available": False,
            "checks": [{"name": "chroma_persist_directory_exists", "passed": False}],
            "chroma_count": 0,
            "embedding_dimension": None,
            "indexed_pdf_count": 0,
            "bm25_num_docs": 0,
            "missing_train_filenames": [],
        }

    try:
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        client = chromadb.PersistentClient(
            path=str(persist_dir),
            settings=ChromaSettings(
                anonymized_telemetry=False,
                allow_reset=True,
            ),
        )
        collection = client.get_collection(collection_name)
    except Exception as exc:
        return {
            "status": "invalid_index",
            "dense_available": False,
            "hybrid_available": False,
            "checks": [{"name": "chroma_collection_exists", "passed": False, "error": str(exc)}],
            "chroma_count": 0,
            "embedding_dimension": None,
            "indexed_pdf_count": 0,
            "bm25_num_docs": 0,
            "missing_train_filenames": [],
        }

    return validate_index_snapshot(collection, bm25_path, samples, expected_dimension)


def classify_badcase(
    sample: EvalSample,
    retrieved: Sequence[RetrievedChunk],
    generated_answer: Mapping[str, Any] | None = None,
    judge_scores: Mapping[str, Any] | None = None,
    answer_format_error: bool = False,
) -> str:
    """Assign a primary bad-case label from the plan."""

    if not sample.source_pdf_indexed:
        return "index_missing"
    if answer_format_error:
        return "answer_format_error"

    all_hit_positions = [
        index
        for index, chunk in enumerate(retrieved, start=1)
        if chunk.source_filename == sample.filename
    ]
    top_10_hit_positions = [position for position in all_hit_positions if position <= 10]
    if not all_hit_positions:
        return "retrieval_miss"
    if not top_10_hit_positions:
        return "ranking_error"

    if _page_mismatch(sample, retrieved[:10]):
        return "page_mismatch"

    precision = len(top_10_hit_positions) / max(1, min(10, len(retrieved)))
    if precision < 0.3:
        return "context_noise"

    if judge_scores and float(judge_scores.get("faithfulness", 5)) < 3:
        return "generation_hallucination"

    answer = ""
    if generated_answer:
        answer = str(generated_answer.get("answer", ""))
    if _looks_like_visual_question(sample.question, sample.answer, answer):
        return "image_or_chart_parse_error"
    if _looks_like_table_question(sample.question, sample.answer, answer):
        return "table_parse_error"
    return "context_noise"


class AISumerCampEvaluator:
    """End-to-end AISumerCamp evaluator for retrieval and optional generation."""

    def __init__(
        self,
        config_path: str | Path = DEFAULT_CONFIG_PATH,
        llm_config_path: str | Path = DEFAULT_LLM_CONFIG_PATH,
        train_path: str | Path = DEFAULT_TRAIN_PATH,
        pdf_root: str | Path = DEFAULT_PDF_ROOT,
        output_dir: str | Path = DEFAULT_OUTPUT_DIR,
        bm25_path: str | Path = DEFAULT_BM25_PATH,
        collection_name: str = COLLECTION_NAME,
    ) -> None:
        self.config_path = resolve_path(config_path)
        self.llm_config_path = resolve_path(llm_config_path)
        self.train_path = resolve_path(train_path)
        self.pdf_root = resolve_path(pdf_root)
        self.output_dir = resolve_path(output_dir)
        self.bm25_path = resolve_path(bm25_path)
        self.collection_name = collection_name
        self.settings = load_settings(self.config_path)
        self.llm_settings = load_settings(self.llm_config_path)

    def run(
        self,
        retrieval_only: bool = True,
        generate: bool = False,
        judge: bool = False,
        overwrite_outputs: bool = True,
    ) -> dict[str, Any]:
        """Run validation, retrieval metrics, and optional generation artifacts."""

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._snapshot_configs()

        samples = load_train_samples(self.train_path)
        validation = validate_index_paths(
            persist_directory=self.settings.vector_store.persist_directory,
            collection_name=self.collection_name,
            bm25_path=self.bm25_path,
            samples=samples,
            expected_dimension=self.settings.embedding.dimensions,
        )
        _write_json(self.output_dir / "index_validation.json", validation)

        indexed = _indexed_filenames_from_validation(validation, self.settings)
        manifest = build_train_manifest(samples, self.pdf_root, indexed)
        _write_json(self.output_dir / "train_manifest.json", manifest)

        if validation["status"] in {"invalid_index", "invalid_dimension", "invalid_coverage"}:
            self._write_invalid_report(validation)
            return {"status": validation["status"], "output_dir": str(self.output_dir)}

        retrieval_rows, predictions, badcases, latency_rows = self._run_retrieval(samples, validation)
        _write_csv(self.output_dir / "retrieval_metrics.csv", retrieval_rows)
        _write_csv(self.output_dir / "latency_metrics.csv", latency_rows)

        generation_rows: list[dict[str, Any]] = []
        if generate and not retrieval_only:
            generation_rows = self._run_generation(samples, predictions, badcases, judge=judge)
        else:
            generation_rows.append({"experiment": "A06B-G1", "status": "generation_skipped"})

        _write_csv(self.output_dir / "generation_metrics.csv", generation_rows)
        _write_jsonl(self.output_dir / "predictions.jsonl", predictions, overwrite=overwrite_outputs)
        _write_jsonl(self.output_dir / "badcases.jsonl", badcases, overwrite=overwrite_outputs)
        self._write_report(validation, retrieval_rows, generation_rows, badcases)
        return {"status": "completed", "output_dir": str(self.output_dir)}

    def _run_retrieval(
        self,
        samples: Sequence[EvalSample],
        validation: Mapping[str, Any],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        dense_retriever, hybrid_search = self._create_retrievers(validation)
        retrieval_rows: list[dict[str, Any]] = []
        predictions: list[dict[str, Any]] = []
        badcases: list[dict[str, Any]] = []
        latency_rows: list[dict[str, Any]] = []

        experiment_specs: list[tuple[str, str]] = [("A06B-Q0", "dense")]
        if validation.get("hybrid_available"):
            experiment_specs.append(("A06B-Q1", "hybrid"))

        for experiment, mode in experiment_specs:
            retrieved_by_sample: dict[str, list[RetrievedChunk]] = {}
            for sample in samples:
                started = time.perf_counter()
                dense_ms = sparse_ms = fusion_ms = 0.0
                if mode == "dense":
                    raw = dense_retriever.retrieve(sample.question, top_k=50)
                    chunks = [RetrievedChunk.from_result(item) for item in raw]
                    dense_ms = (time.perf_counter() - started) * 1000.0
                else:
                    detail = hybrid_search.search(
                        sample.question,
                        top_k=30,
                        return_details=True,
                    )
                    chunks = [RetrievedChunk.from_result(item) for item in detail.results]
                    dense_ms = 0.0
                    sparse_ms = 0.0
                    fusion_ms = (time.perf_counter() - started) * 1000.0

                elapsed_ms = (time.perf_counter() - started) * 1000.0
                retrieved_by_sample[sample.sample_id] = chunks
                prediction = _prediction_record(experiment, mode, sample, chunks)
                predictions.append(prediction)
                latency_rows.append(
                    {
                        "experiment": experiment,
                        "sample_id": sample.sample_id,
                        "query_latency_ms": round(elapsed_ms, 3),
                        "dense_latency_ms": round(dense_ms, 3),
                        "sparse_latency_ms": round(sparse_ms, 3),
                        "fusion_latency_ms": round(fusion_ms, 3),
                    }
                )
                if not _filename_hit(sample, chunks[:10]):
                    badcases.append(_badcase_record(sample, mode, chunks))

            metrics = compute_retrieval_metrics(samples, retrieved_by_sample)
            retrieval_rows.append(
                {
                    "experiment": experiment,
                    "retrieval_mode": mode,
                    "status": "completed",
                    "vector_count": validation.get("chroma_count", 0),
                    "bm25_num_docs": validation.get("bm25_num_docs", 0),
                    "indexed_pdf_count": validation.get("indexed_pdf_count", 0),
                    **{key: round(value, 6) for key, value in metrics.items()},
                }
            )
        return retrieval_rows, predictions, badcases, latency_rows

    def _run_generation(
        self,
        samples: Sequence[EvalSample],
        predictions: list[dict[str, Any]],
        badcases: list[dict[str, Any]],
        judge: bool,
    ) -> list[dict[str, Any]]:
        import src.libs.llm  # noqa: F401  # Ensure provider registration side effects.
        from src.libs.llm.base_llm import Message
        from src.libs.llm.llm_factory import LLMFactory

        llm = LLMFactory.create(self._dashscope_llm_settings())
        hybrid_predictions = {
            item["sample_id"]: item
            for item in predictions
            if item["experiment"] == "A06B-Q1"
        }
        em_sum = f1_sum = rouge_sum = correctness_sum = faithfulness_sum = relevancy_sum = 0.0
        citation_sum = 0.0
        completed = 0

        for sample in samples:
            prediction = hybrid_predictions.get(sample.sample_id)
            if not prediction:
                continue
            context = _format_context(prediction["top_chunks"])
            generated_raw = ""
            generated: dict[str, Any] = {}
            judge_scores: dict[str, Any] = {}
            answer_format_error = False
            generation_started = time.perf_counter()
            try:
                response = llm.chat(
                    [
                        Message(
                            role="user",
                            content=GENERATION_PROMPT_TEMPLATE.format(
                                question=sample.question,
                                context=context,
                            ),
                        )
                    ],
                    temperature=0.0,
                    max_tokens=1024,
                )
                generated_raw = response.content
                generated = _parse_json_object(generated_raw)
                if not generated.get("answer") or not generated.get("supporting_filename"):
                    answer_format_error = True
            except Exception as exc:
                generated = {"answer": "", "error": str(exc)}
                answer_format_error = True

            generation_ms = (time.perf_counter() - generation_started) * 1000.0
            pred_answer = str(generated.get("answer", ""))
            if judge and pred_answer:
                judge_scores = self._judge_answer(llm, Message, sample, pred_answer, context)

            exact = 1.0 if pred_answer == sample.answer else 0.0
            f1 = token_f1(pred_answer, sample.answer)
            rouge_l = rouge_l_f1(pred_answer, sample.answer)
            citation = 1.0 if generated.get("supporting_filename") == sample.filename else 0.0
            prediction.update(
                {
                    "generated_raw": generated_raw,
                    "generated_answer": generated,
                    "judge_scores": judge_scores,
                    "generation_latency_ms": round(generation_ms, 3),
                }
            )

            if answer_format_error or not _answer_good_enough(judge_scores, citation):
                chunks = [
                    RetrievedChunk(
                        chunk_id=item["chunk_id"],
                        score=float(item["score"]),
                        text=item.get("text", ""),
                        metadata=item.get("metadata", {}),
                    )
                    for item in prediction["top_chunks"]
                ]
                badcases.append(
                    _badcase_record(
                        sample,
                        "hybrid",
                        chunks,
                        generated,
                        judge_scores,
                        answer_format_error,
                    )
                )

            completed += 1
            em_sum += exact
            f1_sum += f1
            rouge_sum += rouge_l
            correctness_sum += float(judge_scores.get("correctness", 0.0))
            faithfulness_sum += float(judge_scores.get("faithfulness", 0.0))
            relevancy_sum += float(judge_scores.get("relevancy", 0.0))
            citation_sum += citation

        if completed == 0:
            return [{"experiment": "A06B-G1", "status": "generation_failed"}]

        row = {
            "experiment": "A06B-G1",
            "status": "completed",
            "sample_count": completed,
            "answer_exact_match": round(em_sum / completed, 6),
            "token_f1": round(f1_sum / completed, 6),
            "rouge_l": round(rouge_sum / completed, 6),
            "citation_correctness": round(citation_sum / completed, 6),
        }
        if judge:
            row.update(
                {
                    "answer_correctness": round(correctness_sum / completed, 6),
                    "faithfulness": round(faithfulness_sum / completed, 6),
                    "answer_relevancy": round(relevancy_sum / completed, 6),
                }
            )
        return [row]

    def _judge_answer(
        self,
        llm: Any,
        message_class: Any,
        sample: EvalSample,
        pred_answer: str,
        context: str,
    ) -> dict[str, Any]:
        try:
            response = llm.chat(
                [
                    message_class(
                        role="user",
                        content=JUDGE_PROMPT_TEMPLATE.format(
                            question=sample.question,
                            gold_answer=sample.answer,
                            pred_answer=pred_answer,
                            context=context,
                        ),
                    )
                ],
                temperature=0.0,
                max_tokens=512,
            )
            return _parse_json_object(response.content)
        except Exception as exc:
            return {
                "correctness": 0,
                "faithfulness": 0,
                "relevancy": 0,
                "reason": f"judge_failed: {exc}",
            }

    def _create_retrievers(self, validation: Mapping[str, Any]) -> tuple[Any, Any]:
        from src.core.query_engine.dense_retriever import create_dense_retriever
        from src.core.query_engine.fusion import RRFFusion
        from src.core.query_engine.hybrid_search import HybridSearch, HybridSearchConfig
        from src.core.query_engine.query_processor import QueryProcessor
        from src.core.query_engine.sparse_retriever import create_sparse_retriever
        from src.ingestion.storage.bm25_indexer import BM25Indexer
        from src.libs.embedding.embedding_factory import EmbeddingFactory
        from src.libs.vector_store.vector_store_factory import VectorStoreFactory

        vector_store = VectorStoreFactory.create(
            self.settings,
            collection_name=self.collection_name,
            persist_directory=str(resolve_path(self.settings.vector_store.persist_directory)),
        )
        embedding_client = EmbeddingFactory.create(self.settings)
        dense_retriever = create_dense_retriever(
            settings=self.settings,
            embedding_client=embedding_client,
            vector_store=vector_store,
        )
        hybrid_search = None
        if validation.get("hybrid_available"):
            bm25_indexer = BM25Indexer(index_dir=str(self.bm25_path.parent))
            sparse_retriever = create_sparse_retriever(
                settings=self.settings,
                bm25_indexer=bm25_indexer,
                vector_store=vector_store,
            )
            sparse_retriever.default_collection = self.collection_name
            config = HybridSearchConfig(
                dense_top_k=50,
                sparse_top_k=50,
                fusion_top_k=30,
                enable_dense=True,
                enable_sparse=True,
                parallel_retrieval=True,
            )
            hybrid_search = HybridSearch(
                settings=self.settings,
                query_processor=QueryProcessor(),
                dense_retriever=dense_retriever,
                sparse_retriever=sparse_retriever,
                fusion=RRFFusion(k=60),
                config=config,
            )
        return dense_retriever, hybrid_search

    def _dashscope_llm_settings(self) -> Settings:
        base_url = os.getenv("DASHSCOPE_BASE_URL") or self.llm_settings.llm.base_url
        api_key = os.getenv("DASHSCOPE_API_KEY") or self.llm_settings.llm.api_key
        llm = replace(
            self.llm_settings.llm,
            provider="openai",
            base_url=base_url,
            api_key=api_key,
            temperature=0.0,
            max_tokens=1024,
        )
        return replace(self.llm_settings, llm=llm)

    def _snapshot_configs(self) -> None:
        config_dir = self.output_dir / "configs"
        config_dir.mkdir(parents=True, exist_ok=True)
        for path in (self.config_path, self.llm_config_path):
            if path.exists():
                shutil.copy2(path, config_dir / path.name)

    def _write_invalid_report(self, validation: Mapping[str, Any]) -> None:
        report = [
            "# AISumerCamp Qwen3-Embedding-0.6B Evaluation Report",
            "",
            f"Index validation status: `{validation['status']}`.",
            "",
            "Formal metrics were not run because the plan requires stopping on this status.",
            "",
        ]
        (self.output_dir / "report.md").write_text("\n".join(report), encoding="utf-8")

    def _write_report(
        self,
        validation: Mapping[str, Any],
        retrieval_rows: Sequence[Mapping[str, Any]],
        generation_rows: Sequence[Mapping[str, Any]],
        badcases: Sequence[Mapping[str, Any]],
    ) -> None:
        lines = [
            "# AISumerCamp Qwen3-Embedding-0.6B Evaluation Report",
            "",
            f"- Index status: `{validation['status']}`",
            f"- Chroma vector count: `{validation.get('chroma_count', 0)}`",
            f"- BM25 num_docs: `{validation.get('bm25_num_docs', 0)}`",
            f"- Indexed PDF count: `{validation.get('indexed_pdf_count', 0)}`",
            "",
            "## Retrieval Metrics",
            "",
        ]
        for row in retrieval_rows:
            lines.append(
                "- {experiment} ({retrieval_mode}): R@10={r10}, MRR@10={mrr}".format(
                    experiment=row["experiment"],
                    retrieval_mode=row["retrieval_mode"],
                    r10=row.get("filename_recall@10", ""),
                    mrr=row.get("mrr@10", ""),
                )
            )
        lines.extend(["", "## Generation Metrics", ""])
        for row in generation_rows:
            lines.append(f"- {row.get('experiment')}: `{row.get('status')}`")
        lines.extend(["", "## Bad Cases", ""])
        counts: dict[str, int] = {}
        for item in badcases:
            counts[str(item.get("error_type", "unknown"))] = (
                counts.get(str(item.get("error_type", "unknown")), 0) + 1
            )
        if counts:
            for label, count in sorted(counts.items()):
                lines.append(f"- {label}: {count}")
        else:
            lines.append("- No bad cases recorded.")
        lines.extend(
            [
                "",
                "## Recommendation",
                "",
                _recommendation(retrieval_rows, counts),
                "",
            ]
        )
        (self.output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def token_f1(prediction: str, reference: str) -> float:
    pred_tokens = _char_tokens(prediction)
    ref_tokens = _char_tokens(reference)
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    ref_counts: dict[str, int] = {}
    for token in ref_tokens:
        ref_counts[token] = ref_counts.get(token, 0) + 1
    overlap = 0
    for token in pred_tokens:
        if ref_counts.get(token, 0) > 0:
            overlap += 1
            ref_counts[token] -= 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def rouge_l_f1(prediction: str, reference: str) -> float:
    pred_tokens = _char_tokens(prediction)
    ref_tokens = _char_tokens(reference)
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    lcs = _lcs_length(pred_tokens, ref_tokens)
    precision = lcs / len(pred_tokens)
    recall = lcs / len(ref_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _first_bm25_chunk_id(bm25_data: Mapping[str, Any]) -> str:
    for term_data in (bm25_data.get("index") or {}).values():
        postings = term_data.get("postings") or []
        if postings:
            return str(postings[0].get("chunk_id", ""))
    return ""


def _indexed_filenames_from_validation(
    validation: Mapping[str, Any],
    settings: Settings,
) -> set[str]:
    if validation.get("status") == "invalid_index":
        return set()
    try:
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        client = chromadb.PersistentClient(
            path=str(resolve_path(settings.vector_store.persist_directory)),
            settings=ChromaSettings(
                anonymized_telemetry=False,
                allow_reset=True,
            ),
        )
        collection = client.get_collection(settings.vector_store.collection_name)
        snapshot = collection.get(
            limit=int(validation.get("chroma_count", 0)),
            include=["metadatas"],
        )
        metadatas = snapshot.get("metadatas") or []
        return {
            source_filename(metadata)
            for metadata in metadatas
            if source_filename(metadata)
        }
    except Exception:
        return set()


def _prediction_record(
    experiment: str,
    mode: str,
    sample: EvalSample,
    chunks: Sequence[RetrievedChunk],
) -> dict[str, Any]:
    top_chunks = [
        {
            "chunk_id": chunk.chunk_id,
            "score": chunk.score,
            "text": chunk.text,
            "metadata": dict(chunk.metadata),
            "source_filename": chunk.source_filename,
        }
        for chunk in chunks[:10]
    ]
    return {
        "experiment": experiment,
        "retrieval_mode": mode,
        "sample_id": sample.sample_id,
        "filename": sample.filename,
        "page": sample.page,
        "question": sample.question,
        "gold_answer": sample.answer,
        "top_sources": [item["source_filename"] for item in top_chunks],
        "top_chunk_ids": [item["chunk_id"] for item in top_chunks],
        "top_scores": [item["score"] for item in top_chunks],
        "top_chunks": top_chunks,
    }


def _badcase_record(
    sample: EvalSample,
    mode: str,
    chunks: Sequence[RetrievedChunk],
    generated_answer: Mapping[str, Any] | None = None,
    judge_scores: Mapping[str, Any] | None = None,
    answer_format_error: bool = False,
) -> dict[str, Any]:
    error_type = classify_badcase(
        sample,
        chunks,
        generated_answer=generated_answer,
        judge_scores=judge_scores,
        answer_format_error=answer_format_error,
    )
    return {
        "sample_id": sample.sample_id,
        "filename": sample.filename,
        "page": sample.page,
        "question": sample.question,
        "gold_answer": sample.answer,
        "retrieval_mode": mode,
        "top_sources": [chunk.source_filename for chunk in chunks[:10]],
        "top_chunk_ids": [chunk.chunk_id for chunk in chunks[:10]],
        "top_scores": [chunk.score for chunk in chunks[:10]],
        "generated_answer": dict(generated_answer or {}),
        "judge_scores": dict(judge_scores or {}),
        "error_type": error_type,
        "diagnosis": _diagnosis(error_type),
    }


def _filename_hit(sample: EvalSample, chunks: Sequence[RetrievedChunk]) -> bool:
    return any(chunk.source_filename == sample.filename for chunk in chunks)


def _page_mismatch(sample: EvalSample, chunks: Sequence[RetrievedChunk]) -> bool:
    if not sample.page:
        return False
    relevant = [chunk for chunk in chunks if chunk.source_filename == sample.filename]
    if not relevant:
        return False
    observed_pages: set[str] = set()
    for chunk in relevant:
        for key in ("page", "page_number", "page_index"):
            if key in chunk.metadata:
                observed_pages.add(str(chunk.metadata[key]))
        metadata_text = " ".join(str(value) for value in chunk.metadata.values())
        observed_pages.update(re.findall(r"(?:page|第)\s*[:：]?\s*(\d+)", metadata_text))
        observed_pages.update(re.findall(r"(?:page|第)\s*[:：]?\s*(\d+)", chunk.text))
    return bool(observed_pages) and sample.page not in observed_pages


def _looks_like_table_question(question: str, answer: str, generated_answer: str) -> bool:
    text = f"{question} {answer} {generated_answer}"
    return any(keyword in text for keyword in ("表", "同比", "占比", "金额", "营收", "利润", "万元"))


def _looks_like_visual_question(question: str, answer: str, generated_answer: str) -> bool:
    text = f"{question} {answer} {generated_answer}"
    return any(keyword in text for keyword in ("图", "图片", "曲线", "柱状", "折线", "图表"))


def _answer_good_enough(judge_scores: Mapping[str, Any], citation: float) -> bool:
    if not judge_scores:
        return citation >= 1.0
    return (
        float(judge_scores.get("correctness", 0.0)) >= 4
        and float(judge_scores.get("faithfulness", 0.0)) >= 4
        and float(judge_scores.get("relevancy", 0.0)) >= 4
        and citation >= 1.0
    )


def _format_context(top_chunks: Sequence[Mapping[str, Any]]) -> str:
    parts = []
    for index, chunk in enumerate(top_chunks, start=1):
        metadata = chunk.get("metadata", {})
        filename = chunk.get("source_filename") or source_filename(metadata)
        page = metadata.get("page") or metadata.get("page_number") or ""
        parts.append(
            f"[{index}] filename={filename} page={page} "
            f"chunk_id={chunk.get('chunk_id')}\n{chunk.get('text', '')}"
        )
    return "\n\n".join(parts)


def _parse_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        data = json.loads(stripped)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", stripped, flags=re.S)
        if not match:
            raise
        data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("LLM output JSON must be an object")
    return data


def _char_tokens(text: str) -> list[str]:
    return [char for char in text.strip() if not char.isspace()]


def _lcs_length(left: Sequence[str], right: Sequence[str]) -> int:
    previous = [0] * (len(right) + 1)
    for left_item in left:
        current = [0]
        for index, right_item in enumerate(right, start=1):
            if left_item == right_item:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]], overwrite: bool = True) -> None:
    mode = "w" if overwrite else "a"
    with path.open(mode, encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _diagnosis(error_type: str) -> str:
    messages = {
        "index_missing": "标准 filename 未进入索引，需检查 ingestion 覆盖范围。",
        "retrieval_miss": "索引存在但 top-10 未召回标准 PDF，优先检查 chunking 或 embedding。",
        "ranking_error": "标准 PDF 被召回但排名靠后，优先检查融合排序和 query 处理。",
        "context_noise": "top-10 有命中但噪声较多，需检查 chunk 粒度或重排。",
        "page_mismatch": "文件命中但页码诊断不一致。",
        "table_parse_error": "问题可能依赖表格结构，当前 PdfLoader 文本化可能损失信息。",
        "image_or_chart_parse_error": "问题可能依赖图表或图片，需要 vision caption 或 Visual RAG。",
        "generation_hallucination": "生成答案与上下文支持不足，需收紧拒答策略。",
        "answer_format_error": "模型输出不是合法 JSON 或缺少必要字段。",
    }
    return messages.get(error_type, "未归类失败。")


def _recommendation(
    retrieval_rows: Sequence[Mapping[str, Any]],
    badcase_counts: Mapping[str, int],
) -> str:
    hybrid = next((row for row in retrieval_rows if row.get("experiment") == "A06B-Q1"), None)
    dense = next((row for row in retrieval_rows if row.get("experiment") == "A06B-Q0"), None)
    if hybrid and float(hybrid.get("filename_recall@10", 0)) < 0.75:
        return "Filename Recall@10 低于 0.75，建议先优化检索或 PDF 解析。"
    if dense and hybrid:
        dense_r10 = float(dense.get("filename_recall@10", 0))
        hybrid_r10 = float(hybrid.get("filename_recall@10", 0))
        if hybrid_r10 - dense_r10 > 0.03:
            return "Hybrid RRF 相比 Dense 提升超过 3%，建议下一轮默认使用 Hybrid。"
        if hybrid_r10 < dense_r10:
            return "Hybrid 低于 Dense，建议检查 BM25 分词、中文停用词和 chunk 噪声。"
    if badcase_counts.get("table_parse_error", 0) > badcase_counts.get("retrieval_miss", 0):
        return "表格解析失败占比较高，下一轮建议引入 MinerU 表格解析。"
    return "当前结果可作为 PdfLoader baseline，下一轮根据 badcase 主因决定是否引入 MinerU 或视觉 caption。"
