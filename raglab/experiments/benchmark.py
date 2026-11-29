"""Bounded encoding throughput benchmark; never calls generation or reports recall."""
from __future__ import annotations

import random
import time
from datetime import datetime, timezone
from pathlib import Path

from ..chunking import build_chunks
from ..data import load_dataset
from ..encoders import make_encoder
from ..progress import Progress
from ..config import read_config
from ..io import digest, write_json


def benchmark_encoder(config_path: Path, output: Path, sample_size: int = 256,
                      *, debug: bool = False) -> dict:
    if type(sample_size) is not int or sample_size <= 0:
        raise ValueError("sample_size must be a positive integer")
    config_path = config_path.resolve()
    config = read_config(config_path)
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    output.mkdir(parents=True)
    progress = Progress(enabled=debug)
    progress.attach(output/"progress.log")
    report = {"status": "running", "kind": "encoder_throughput_only", "config": config,
              "started_at": datetime.now(timezone.utc).isoformat(), "active_stage": "load_dataset"}
    write_json(output/"benchmark.json", report)
    try:
        corpus_path = config_path.parent/config["dataset"]["corpus"]
        queries_path = config_path.parent/config["dataset"]["queries"]
        with progress.stage("Load corpus for encoder benchmark"):
            docs, _ = load_dataset(corpus_path, queries_path)
        report["active_stage"] = "chunk_documents"
        write_json(output/"benchmark.json", report)
        with progress.stage("Prepare full-corpus chunks for representative sampling"):
            chunks = build_chunks(docs, config["chunking"], config["encoder"], progress)
        seed = config["dataset"].get("seed", 42)
        sample = random.Random(seed).sample(chunks, min(sample_size, len(chunks)))
        report.update(corpus_sha256=digest(corpus_path), corpus_chunks=len(chunks),
                      sample_chunks=len(sample), sampled_chunk_ids=[c.id for c in sample], seed=seed)
        report["active_stage"] = "load_encoder"
        write_json(output/"benchmark.json", report)
        with progress.stage("Load frozen encoder for throughput benchmark"):
            encoder = make_encoder(config["encoder"], progress=progress)
            report["encoder"] = encoder.describe()
        report["active_stage"] = "warmup"
        write_json(output/"benchmark.json", report)
        with progress.stage("Warm up one embedding batch (excluded from throughput timing)"):
            encoder.encode_documents([c.text for c in sample[:config["encoder"].get("batch_size", 16)]])
        report["active_stage"] = "encode_sample"
        write_json(output/"benchmark.json", report)
        with progress.stage(f"Time encoding of {len(sample)} randomly sampled chunks"):
            started = time.perf_counter()
            encoder.encode_documents([c.text for c in sample])
            seconds = time.perf_counter()-started
        rate = len(sample)/seconds
        report.update(status="complete", active_stage=None, encoding_seconds=seconds,
                      chunks_per_second=rate, estimated_full_corpus_seconds=len(chunks)/rate,
                      notes=["Estimate covers document encoding only; excludes model loading, chunking, retrieval and generation.",
                             "Random sample after one warmup batch; laptop load and thermal throttling can change sustained throughput.",
                             "No recall scores, API generation calls, or reduced-corpus retrieval evaluation are performed."])
        return report
    except KeyboardInterrupt:
        report["status"] = "interrupted"
        raise
    except Exception as error:
        report.update(status="failed", failure_type=type(error).__name__)
        raise
    finally:
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_json(output/"benchmark.json", report)
