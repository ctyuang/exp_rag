"""Composable TOML configs; paths belong to the file that declares them."""
from __future__ import annotations
import copy
import json
import tomllib
from pathlib import Path
from urllib.parse import urlsplit


def merge(left: dict, right: dict) -> dict:
    result = copy.deepcopy(left)
    for key, value in right.items():
        result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else copy.deepcopy(value)
    return result


def load_config(path: Path, stack: tuple = ()) -> dict:
    path = path.resolve()
    if path in stack:
        raise ValueError(f"Configuration include cycle: {path}")
    with path.open("rb") as stream:
        own = tomllib.load(stream)
    includes = own.pop("include", [])
    if not isinstance(includes, list) or not all(isinstance(p, str) for p in includes):
        raise ValueError("include must be an array of config filenames")
    result = {}
    for entry in includes:
        result = merge(result, load_config(path.parent / entry, (*stack, path)))
    for table, keys in (("dataset", ("corpus", "queries", "query_ids_file")), ("artifacts", ("root",))):
        for key in keys:
            if key in own.get(table, {}):
                own[table][key] = str((path.parent / own[table][key]).resolve())
    return merge(result, own)


def read_config(path: Path) -> dict:
    return validate_config(load_config(path))


def validate_config(config: dict) -> dict:
    for table in ("dataset", "chunking", "encoder", "retrieval", "generation"):
        if not isinstance(config.get(table), dict):
            raise ValueError(f"Missing config table [{table}]")
    chunking = config["chunking"]
    mode = chunking.get("mode", "characters")
    if mode not in {"characters", "tokens"}:
        raise ValueError("chunking.mode must be characters or tokens")
    suffix = "tokens" if mode == "tokens" else "chars"
    size, overlap = chunking.get(f"size_{suffix}"), chunking.get(f"overlap_{suffix}")
    if type(size) is not int or type(overlap) is not int or not 0 <= overlap < size:
        raise ValueError(f"Require positive chunking.size_{suffix} and 0 <= overlap_{suffix} < size_{suffix}")
    if mode == "tokens" and config["encoder"].get("provider") != "sentence_transformers":
        raise ValueError("Token-aware chunking requires a sentence_transformers encoder")
    for option in ("max_seq_length", "batch_size", "cpu_threads"):
        if option in config["encoder"] and (type(config["encoder"][option]) is not int or config["encoder"][option] <= 0):
            raise ValueError(f"encoder.{option} must be a positive integer")
    query_chunking = config["encoder"].get("query_chunking")
    if query_chunking is not None:
        if not isinstance(query_chunking, dict):
            raise ValueError("encoder.query_chunking must be a table")
        size, overlap = query_chunking.get("size_tokens"), query_chunking.get("overlap_tokens")
        if type(size) is not int or type(overlap) is not int or not 0 <= overlap < size:
            raise ValueError("Require positive query window size and 0 <= overlap < size")
        if config["encoder"].get("provider") != "sentence_transformers" or size > config["encoder"].get("max_seq_length", 512):
            raise ValueError("Query windows require a supported Sentence Transformers input budget")
    r = config["retrieval"]
    methods = r.get("methods", [])
    if not methods or len(set(methods)) != len(methods) or not set(methods) <= {"dense", "bm25", "hybrid", "hybrid_rerank"}:
        raise ValueError("methods must be unique entries from dense, bm25, hybrid, hybrid_rerank")
    ks = r.get("ks", [])
    if not ks or any(type(k) is not int or k <= 0 for k in ks):
        raise ValueError("ks must contain positive integers")
    if type(r.get("context_top_k")) is not int or r["context_top_k"] <= 0:
        raise ValueError("context_top_k must be positive")
    if r.get("candidate_k", 0) < max(max(ks), r["context_top_k"]):
        raise ValueError("candidate_k must cover all ks and context_top_k")
    if r.get("rrf_constant", 60) <= 0:
        raise ValueError("rrf_constant must be positive")
    if r.get("backend", "exact") not in {"exact", "milvus"}:
        raise ValueError("backend must be exact or milvus")
    if r.get("exact_implementation", "python") not in {"python", "numpy"}:
        raise ValueError("retrieval.exact_implementation must be python or numpy")
    generation = config["generation"]
    if type(generation.get("enabled", False)) is not bool:
        raise ValueError("generation.enabled must be a boolean")
    for option in ("require_api_key", "thinking"):
        if option in generation and type(generation[option]) is not bool:
            raise ValueError(f"generation.{option} must be a boolean")
    if type(generation.get("context_max_chars")) is not int or generation["context_max_chars"] <= 0:
        raise ValueError("context_max_chars must be positive")
    for settings in (generation, config.get("milvus", {})):
        if any(k in settings for k in ("api_key", "token", "password")):
            raise ValueError("Use environment variable names for credentials, not literal secrets")
        endpoint = settings.get("base_url", settings.get("uri", ""))
        parsed = urlsplit(endpoint)
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Endpoints must not contain credentials, query strings, or fragments")
    if generation.get("enabled"):
        if not generation.get("model") or not generation.get("base_url", "").startswith(("http://", "https://")):
            raise ValueError("Generation requires model and HTTP(S) base_url")
        if generation["model"] == "REPLACE_WITH_SERVED_MODEL_ID":
            raise ValueError("Set generation.model to the API model ID")
    if "hybrid_rerank" in methods and not config.get("reranker", {}).get("model"):
        raise ValueError("hybrid_rerank requires [reranker].model")
    cost = config.get("cost", {})
    for key, value in cost.items():
        if key == "currency":
            if not isinstance(value, str) or not value:
                raise ValueError("cost.currency must be a nonempty currency label")
        elif key in {"input_per_million_tokens", "output_per_million_tokens", "compute_per_hour"}:
            import math
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"cost.{key} must be a finite nonnegative rate")
        else:
            raise ValueError(f"Unknown cost option: {key}")
    if cost and not cost.get("currency"):
        raise ValueError("Supply cost.currency with cost rates")
    return config



def dumps_toml(config: dict) -> str:
    """Serialize the scalar/array/table subset used by experiment configs."""
    lines = []
    def scalar(value):
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, (str, int, float)):
            return json.dumps(value, ensure_ascii=False, allow_nan=False)
        if isinstance(value, list):
            return "[" + ", ".join(scalar(v) for v in value) + "]"
        raise ValueError(f"Unsupported TOML value: {type(value).__name__}")
    def table(value, keys):
        if keys:
            lines.extend(["", "[" + ".".join(json.dumps(k) for k in keys) + "]"])
        for key, item in value.items():
            if not isinstance(item, dict):
                lines.append(f"{json.dumps(key)} = {scalar(item)}")
        for key, item in value.items():
            if isinstance(item, dict):
                table(item, [*keys, key])
    table(config, [])
    return "\n".join(lines).lstrip() + "\n"
