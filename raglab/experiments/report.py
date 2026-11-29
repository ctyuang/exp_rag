"""Compare immutable runs, including legacy results with unavailable telemetry."""
from __future__ import annotations
import csv
import json
from pathlib import Path
from ..io import write_json


def report(runs: list[Path], output: Path, *, overwrite=False) -> list[dict]:
    if output.exists() and not overwrite:
        raise FileExistsError(f"Report directory already exists: {output}")
    rows = []
    for run in runs:
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        if manifest["status"] != "complete":
            raise ValueError(f"Cannot compare incomplete run: {run}")
        summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        performance = json.loads((run / "performance.json").read_text(encoding="utf-8")) if (run / "performance.json").exists() else {}
        config = manifest["config"]
        for group, values in summary["groups"].items():
            method, language = group.split("|", 1)
            row = {"run": str(run.resolve()), **config.get("experiment", {}), "method": method, "language": language,
                   "encoder_model": config["encoder"].get("model", config["encoder"]["provider"]),
                   "corpus_sha256": manifest["corpus_sha256"], "queries": values["queries"],
                   "context_max_chars": config["generation"]["context_max_chars"],
                   "context_top_k": config["retrieval"]["context_top_k"], "status": manifest["status"],
                   "setup_seconds": manifest.get("setup_seconds"), "debug": manifest.get("debug", False)}
            for name, value in values["metrics"].items():
                row[name] = value["mean"]
            telemetry = performance.get("groups", {}).get(group, {})
            for phase, stats in telemetry.get("latency_seconds", {}).items():
                for statistic in ("p50", "p95"):
                    row[f"seconds/{phase}/{statistic}"] = stats[statistic]
            for name in ("generation_api_cost", "online_compute_cost_estimate", "prompt_tokens", "completion_tokens"):
                row[name] = telemetry.get(name)
            row["currency"] = performance.get("currency")
            embeddings = performance.get("artifacts", {}).get("embeddings", {})
            row["embedding_reused"] = embeddings.get("reused")
            row["embedding_original_build_seconds"] = embeddings.get("original_build_seconds")
            rows.append(row)
    output.mkdir(parents=True, exist_ok=overwrite)
    write_json(output / "comparison.json", rows)
    columns = sorted({column for row in rows for column in row})
    with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    (output / "README.md").write_text("# Experiment comparison\n\nOne row per run, method and language. Missing values mean unavailable, not zero.\n\n"
        "Compare quality alongside end-to-end p50/p95, setup work and supplied cost estimates. "
        "Check query IDs, corpus hashes, chunking, encoder revisions, context budgets, generation settings and hardware in each manifest before pooling results. "
        "Legacy runs may exclude query encoding from latency. Small pilot samples do not establish production p95 or answer faithfulness.\n", encoding="utf-8")
    return rows
