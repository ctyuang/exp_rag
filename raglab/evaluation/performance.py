"""Measured single-query latency and explicitly priced cost estimates."""
from __future__ import annotations
import math
import os
import platform
import resource
import statistics
import sys
from collections import defaultdict


def percentile(values, p):
    values = sorted(values)
    position = (len(values) - 1) * p
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def hardware():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {"platform": platform.platform(), "machine": platform.machine(),
            "logical_cpus": os.cpu_count(), "processor": platform.processor(),
            "process_peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024,
            "memory_scope": "process lifetime high-water mark; includes earlier suite runs",
            "query_concurrency": 1}
    torch = sys.modules.get("torch")
    if torch is not None and hasattr(torch, "get_num_threads"):
        result["torch_intraop_threads"] = torch.get_num_threads()
    return result


def performance_report(rows, config, setup_seconds, artifacts):
    groups = defaultdict(list)
    for row in rows:
        groups[f"{row['method']}|{row['language']}"].append(row)
    result = {}
    costs = config.get("cost", {})
    for name, items in groups.items():
        timings = {}
        for key in items[0]["timing_seconds"]:
            values = [r["timing_seconds"][key] for r in items]
            timings[key] = {"mean": statistics.mean(values), "p50": percentile(values, .5),
                            "p95": percentile(values, .95), "n": len(values)}
        generation = config["generation"].get("enabled", False)
        usages = [(r.get("response") or {}).get("usage") or {} for r in items]
        input_count = sum(u.get("prompt_tokens", 0) for u in usages)
        output_count = sum(u.get("completion_tokens", 0) for u in usages)
        valid_usage = all("prompt_tokens" in u and "completion_tokens" in u for u in usages)
        api_cost = 0.0 if not generation else None
        # Rates are supplied by the experiment owner, never guessed from a provider/model name.
        if generation and valid_usage and all(k in costs for k in ("input_per_million_tokens", "output_per_million_tokens")):
            api_cost = (input_count * costs["input_per_million_tokens"] + output_count * costs["output_per_million_tokens"]) / 1e6
        seconds = sum(r["timing_seconds"]["end_to_end"] for r in items)
        rate = costs.get("compute_per_hour")
        result[name] = {"queries": len(items), "latency_seconds": timings,
                        "generation_api_cost": api_cost, "prompt_tokens": input_count if valid_usage else None,
                        "completion_tokens": output_count if valid_usage else None,
                        "online_compute_cost_estimate": seconds / 3600 * rate if rate is not None else None}
    rate = costs.get("compute_per_hour")
    return {"groups": result, "setup_seconds": setup_seconds, "artifacts": artifacts,
            "setup_compute_cost_estimate": setup_seconds / 3600 * rate if rate is not None else None,
            "currency": costs.get("currency"), "hardware": hardware(),
            "notes": ["Unknown costs are null, not free. API estimates use supplied flat rates and exclude discounts, retries and tax.",
                      "Latency includes query encoding, retrieval/reranking, packing and generation; excludes gold scoring and result writing.",
                      "Sequential offline measurements are not a production concurrency benchmark; debug logging adds overhead.",
                      "Artifact original_build_seconds is historical build work; elapsed_seconds measures this run's reuse/build work."]}
