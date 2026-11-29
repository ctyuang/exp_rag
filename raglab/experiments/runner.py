from __future__ import annotations

import importlib.metadata
import json
import platform
import random
import statistics
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .. import __version__
from ..data import eligible, load_dataset
from ..chunking import build_chunks
from ..encoders import make_encoder
from ..encoders.query_windows import encode_query
from ..generation import ChatGenerator, pack_context
from ..metrics import answer_metrics, evidence_metrics
from ..retrieval import BM25, ExactStore, MilvusStore, reciprocal_rank_fusion
from ..stores.numpy_exact import NumpyExactStore
from ..progress import Progress
from ..artifacts import Artifacts, pinned_encoder
from ..evaluation.performance import performance_report
from ..evaluation.pages import page_metrics
from ..config import read_config, dumps_toml
from ..io import digest, fingerprint, write_json
from ..retrievers.rerank import Reranker


def aggregate(rows: list[dict]) -> dict:
    groups: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        group = f"{row['method']}|{row['language']}"
        groups[group]["query_ids"].append(row["query_id"])
        for key, value in row["metrics"].items():
            if value is not None:
                groups[group][key].append(value)
        for key, value in row["timing_seconds"].items():
            groups[group][f"seconds/{key}"].append(value)
    result = {}
    for group, values in groups.items():
        result[group] = {
            "queries": len(values.pop("query_ids")),
            "metrics": {key: {"mean": statistics.mean(items), "n": len(items)}
                        for key, items in sorted(values.items())},
        }
    return result


def run(config_path: Path, output: Path, *, debug: bool = False, prepare_only: bool = False) -> dict:
    progress = Progress(enabled=debug)
    config_path = config_path.resolve()
    with progress.stage("Read and validate experiment configuration"):
        config = read_config(config_path)
        config["encoder"] = pinned_encoder(config["encoder"])
        if "tokenizer" in config["chunking"]:
            config["chunking"]["tokenizer"] = pinned_encoder(config["chunking"]["tokenizer"])
        artifacts = Artifacts(config, progress)
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}; choose a new output path")
    preparation_start = time.perf_counter()
    # Token-aware chunking may download a tokenizer. Check credentials before any downloads.
    with progress.stage("Configure API generation and check required credentials"):
        generator = ChatGenerator(config["generation"]) if config["generation"].get("enabled", False) and not prepare_only else None
    # Dataset paths are relative to the config file, never to the caller's cwd.
    corpus_path = (config_path.parent / config["dataset"]["corpus"]).resolve()
    queries_path = (config_path.parent / config["dataset"]["queries"]).resolve()
    with progress.stage("Load and validate corpus, questions and evidence"):
        docs, queries = load_dataset(corpus_path, queries_path)
    total_queries = len(queries)
    limit = config["dataset"].get("query_limit")
    query_ids_file = config["dataset"].get("query_ids_file")
    if query_ids_file:
        ids = json.loads(Path(query_ids_file).read_text(encoding="utf-8"))
        lookup = {q.id: q for q in queries}
        if not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids) or len(set(ids)) != len(ids) or any(i not in lookup for i in ids):
            raise ValueError("query_ids_file must contain unique known query IDs")
        queries = [lookup[i] for i in ids]
        if limit is not None and limit != len(ids):
            raise ValueError("query_limit must match the frozen query ID count")
    if limit is not None and not query_ids_file:
        if type(limit) is not int or limit <= 0:
            raise ValueError("dataset.query_limit must be a positive integer")
        if limit < len(queries):
            queries = random.Random(config["dataset"].get("seed", 42)).sample(queries, limit)
    with progress.stage("Split documents into chunks"):
        chunks, chunk_key = artifacts.chunks(docs, corpus_path, config,
            lambda: build_chunks(docs, config["chunking"], config["encoder"], progress))
    progress.log(f"Dataset ready: {len(docs)} documents, {len(chunks)} chunks, {len(queries)}/{total_queries} questions selected")
    output.mkdir(parents=True, exist_ok=False)
    progress.attach(output / "progress.log")
    (output / "resolved-config.toml").write_text(dumps_toml(config), encoding="utf-8")
    packages = {}
    for package in ("sentence-transformers", "transformers", "torch", "pymilvus"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    manifest = {
        "status": "running", "started_at": datetime.now(timezone.utc).isoformat(),
        "raglab_version": __version__, "python": platform.python_version(), "packages": packages,
        "config": config, "corpus_sha256": digest(corpus_path), "queries_sha256": digest(queries_path),
        "documents": len(docs), "chunks": len(chunks), "queries": len(queries),
        "source_queries": total_queries, "selected_query_ids": [q.id for q in queries],
        "config_sha256": digest(config_path),
        "selected_query_ids_sha256": fingerprint([q.id for q in queries]),
        "implementation_sha256": {str(p.relative_to(Path(__file__).resolve().parents[1])): digest(p)
                                  for p in sorted(Path(__file__).resolve().parents[1].rglob("*.py"))},
        "debug": debug, "active_stage": None, "kind": "preparation" if prepare_only else "evaluation",
        "notes": ["Character budgets are not equal token budgets across languages.",
                  "Answer EM/F1 are lexical diagnostics, not faithfulness or citation verification."],
    }
    write_json(output / "manifest.json", manifest)
    methods = config["retrieval"]["methods"]
    uses_dense = any(m != "bm25" for m in methods)
    store = None

    @contextmanager
    def step(name: str):
        manifest["active_stage"] = name
        if debug:
            write_json(output / "manifest.json", manifest)
        with progress.stage(name):
            yield

    try:
        progress.log("Answer generation enabled" if generator else "Answer generation disabled; retrieval-only evaluation")
        if uses_dense:
            with step("Load frozen embedding encoder"):
                encoder = make_encoder(config["encoder"], progress=progress)
                manifest["encoder"] = encoder.describe()
            with step(f"Encode {len(chunks)} document chunks"):
                vectors = artifacts.embeddings(chunks, chunk_key, config["encoder"], encoder)
            if config["encoder"]["provider"] == "hash":
                manifest["notes"].append("HASH FIXTURE: scores are plumbing checks, not semantic retrieval results.")
            if config["retrieval"].get("backend", "exact") == "milvus":
                with step("Build Milvus vector index and insert document vectors"):
                    store = MilvusStore(config.get("milvus", {}), chunks, vectors)
                    manifest["milvus_collection"] = store.collection
            else:
                with step("Build exact in-memory vector index"):
                    store_class = NumpyExactStore if config["retrieval"].get("exact_implementation") == "numpy" else ExactStore
                    store = store_class(chunks, vectors)
                    artifacts.exact_index(chunks, chunk_key)
            del vectors  # NumPy/Milvus own their index; release the temporary Python-float copy.
        lexical = None
        if any(m != "dense" for m in methods):
            with step("Build BM25 lexical index"):
                lexical = BM25(chunks)
        reranker = None
        if "hybrid_rerank" in methods:
            with step("Load frozen cross-encoder reranker"):
                reranker = Reranker(config["reranker"])
        manifest["setup_seconds"] = time.perf_counter()-preparation_start
        manifest["artifacts"] = artifacts.records
        manifest["lexical_tokenizer"] = "Unicode words + individual CJK characters (local BM25)"
        write_json(output / "manifest.json", manifest)
        rows = []
        with (output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
            for index, query in enumerate([] if prepare_only else queries):
                progress.log(f"Question {index+1}/{len(queries)}")
                for method in methods:
                    label = f"Question {index+1}/{len(queries)}, method={method}"
                    query_start = time.perf_counter()
                    allowed = {d.id for d in docs if eligible(d, query)}
                    query_encoding_seconds = 0.0
                    query_vector = None
                    if method != "bm25":
                        with step(f"{label}: encode question"):
                            encode_start = time.perf_counter()
                            query_vector = encode_query(encoder, query.text, config["encoder"])
                            query_encoding_seconds = time.perf_counter() - encode_start
                    start = time.perf_counter()
                    depth = config["retrieval"]["candidate_k"]
                    dense_hits, bm25_hits = [], []
                    if method != "bm25":
                        with step(f"{label}: dense candidate search"):
                            dense_hits = store.search(query_vector, allowed, depth)
                    if method != "dense":
                        with step(f"{label}: BM25 candidate search"):
                            bm25_hits = lexical.search(query.text, allowed, depth)
                    if method == "dense":
                        hits = dense_hits
                    elif method == "bm25":
                        hits = bm25_hits
                    else:
                        with step(f"{label}: fuse candidate rankings"):
                            hits = reciprocal_rank_fusion([dense_hits, bm25_hits], config["retrieval"].get("rrf_constant", 60))[:depth]
                        if method == "hybrid_rerank":
                            with step(f"{label}: rerank candidates"):
                                hits = reranker.rerank(query.text, hits)
                    retrieval_seconds = time.perf_counter()-start
                    packing_start = time.perf_counter()
                    with step(f"{label}: pack context"):
                        context, packed = pack_context(hits[:config["retrieval"]["context_top_k"]], config["generation"]["context_max_chars"])
                    packing_seconds = time.perf_counter() - packing_start
                    progress.log(f"{label}: {len(hits)} candidates, {len(packed)} context chunks, {len(context)} context characters")
                    response = None
                    generation_seconds = 0.0
                    if generator:
                        start = time.perf_counter()
                        with step(f"{label}: request API answer"):
                            response = generator.generate(query.text, context)
                        generation_seconds = time.perf_counter()-start
                    end_to_end_seconds = time.perf_counter() - query_start
                    metrics = {}
                    with step(f"{label}: score retrieval and context"):
                        for k in config["retrieval"]["ks"]:
                            metrics.update({f"{name}@{k}": value for name, value in (evidence_metrics(query, [h.chunk for h in hits[:k]]) | page_metrics(query, [h.chunk for h in hits[:k]])).items()})
                        metrics.update({f"context/{name}": value for name, value in (evidence_metrics(query, packed) | page_metrics(query, packed)).items()})
                        if response:
                            if query.metadata.get("official_evaluator") == "TAT-QA" or query.metadata.get("answer_kind") == "summary":
                                metrics.update(answer_exact_match=None, answer_token_f1=None)
                            else:
                                metrics.update(answer_metrics(response["answer"], query.answers))
                    row = {
                        "query_id": query.id, "question": query.text, "language": query.language,
                        "answerable": query.answerable, "method": method, "metrics": metrics,
                        "evaluation_metadata": query.metadata,
                        "retrieved": [{**asdict(h.chunk), "score": h.score} for h in hits],
                        "context_chunks": [asdict(c) for c in packed], "context": context,
                        "response": response,
                        "timing_seconds": {"query_encoding": query_encoding_seconds, "retrieval_and_rerank": retrieval_seconds,
                                           "context_packing": packing_seconds, "generation": generation_seconds, "end_to_end": end_to_end_seconds},
                    }
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    stream.flush()
                    rows.append(row)
                    progress.log(f"{label}: result saved ({len(rows)}/{len(queries)*len(methods)} records)")
        summary = {"groups": aggregate(rows), "records": len(rows)}
        with step("Write aggregate evaluation summary"):
            write_json(output / "summary.json", summary)
            write_json(output / "quality.json", {"groups": {g: {"queries": v["queries"], "metrics": {k: x for k, x in v["metrics"].items() if not k.startswith("seconds/")}} for g, v in summary["groups"].items()}, "records": len(rows)})
            write_json(output / "performance.json", performance_report(rows, config, manifest["setup_seconds"], artifacts.records))
        manifest["status"] = "complete"
        manifest["active_stage"] = None
        progress.log(f"Experiment complete: {len(rows)} records")
        return summary
    except KeyboardInterrupt:
        manifest["status"] = "interrupted"
        manifest["failure_type"] = "KeyboardInterrupt"
        progress.log("Experiment interrupted; last active stage retained in manifest.json")
        raise
    except Exception as error:
        manifest["status"] = "failed"
        manifest["failure_type"] = type(error).__name__
        progress.log(f"Experiment failed ({type(error).__name__}); last active stage retained in manifest.json")
        raise
    finally:
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "manifest.json", manifest)
        if store is not None:
            store.close()
