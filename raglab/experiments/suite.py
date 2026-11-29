"""Ordered method × corpus × encoder matrices with fixed query IDs per corpus."""
from __future__ import annotations
import itertools
import json
import random
import re
import tomllib
from datetime import datetime, timezone
from pathlib import Path

from ..config import dumps_toml, load_config, merge, read_config, validate_config
from ..data import load_dataset
from ..io import digest, fingerprint, write_json
from .runner import run
from .report import report


def plan_suite(path: Path) -> dict:
    path = path.resolve()
    with path.open("rb") as stream:
        settings = tomllib.load(stream)["suite"]
    identifier = settings.get("id", path.stem)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", identifier):
        raise ValueError("suite.id may contain letters, digits, underscores and hyphens")
    repetitions = settings.get("repetitions", 1)
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("suite.repetitions must be positive")
    profile_path = (path.parent / settings["profile"]).resolve()
    profile = load_config(profile_path)
    dimensions = []
    for dimension in ("methods", "corpora", "encoders"):
        filenames = settings.get(dimension)
        if not isinstance(filenames, list) or not filenames or not all(isinstance(f, str) for f in filenames) or len(set(filenames)) != len(filenames):
            raise ValueError(f"suite.{dimension} must contain unique config paths")
        paths = [(path.parent / filename).resolve() for filename in filenames]
        if len({p.stem for p in paths}) != len(paths):
            raise ValueError(f"suite.{dimension} config filenames must have distinct stems")
        dimensions.append(paths)
    entries = []
    for method, corpus, encoder in itertools.product(*dimensions):
        config = profile
        # Profile defines shared controls; corpus and encoder supply independent components.
        for component in (corpus, encoder, method):
            config = merge(config, load_config(component))
        validate_config(config)
        if len(config["retrieval"]["methods"]) != 1:
            raise ValueError("Each suite method component must select exactly one retrieval method")
        for repetition in range(1, repetitions + 1):
            name = f"{len(entries)+1:03d}-{method.stem}-{corpus.stem}-{encoder.stem}-r{repetition}"
            entries.append({"id": name, "method": config["retrieval"]["methods"][0],
                            "corpus": corpus.stem, "encoder": encoder.stem, "profile": profile_path.stem,
                            "repetition": repetition, "config": config,
                            "sources": {str(p): digest(p) for p in (path, profile_path, method, corpus, encoder)}})
    # Prevent components from silently changing the shared benchmark protocol.
    for corpus in dimensions[1]:
        selected = [e for e in entries if e["corpus"] == corpus.stem]
        controls = [{k: e["config"][k] for k in ("dataset", "chunking", "generation")} |
                    {"retrieval": {k: v for k, v in e["config"]["retrieval"].items() if k != "methods"}}
                    for e in selected]
        if any(control != controls[0] for control in controls):
            raise ValueError("Suite components changed shared dataset/chunking/retrieval/generation controls; use a separate profile/suite for those ablations")
    return {"id": identifier, "source": str(path), "entries": entries,
            "notes": ["Dry planning does not load models, query data, contact APIs or create outputs.",
                      "Execution freezes selected query IDs per corpus and runs methods sequentially."]}


def run_suite(path: Path, output: Path, *, debug=False) -> dict:
    plan = plan_suite(path)
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    # Validate every dataset and freeze every question subset before any model/API work.
    selections = {}
    for entry in plan["entries"]:
        dataset = entry["config"]["dataset"]
        key = entry["corpus"]
        if key in selections:
            continue
        _, queries = load_dataset(Path(dataset["corpus"]), Path(dataset["queries"]))
        ids_path = dataset.get("query_ids_file")
        if ids_path:
            ids = json.loads(Path(ids_path).read_text(encoding="utf-8"))
            known = {q.id for q in queries}
            if not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids) or len(set(ids)) != len(ids) or any(i not in known for i in ids):
                raise ValueError("Invalid frozen query IDs")
            if dataset.get("query_limit", len(ids)) != len(ids):
                raise ValueError("query_limit must match frozen query count")
        else:
            limit = dataset.get("query_limit", len(queries))
            if type(limit) is not int or limit <= 0:
                raise ValueError("query_limit must be positive")
            ids = [q.id for q in random.Random(dataset.get("seed", 42)).sample(queries, min(limit, len(queries)))] if limit < len(queries) else [q.id for q in queries]
        selections[key] = ids
    output.mkdir(parents=True)
    for folder in ("configs", "query_sets", "runs"):
        (output / folder).mkdir()
    for corpus, ids in selections.items():
        write_json(output / "query_sets" / f"{corpus}.json", ids)
    plan.update(status="running", started_at=datetime.now(timezone.utc).isoformat())
    write_json(output / "suite-manifest.json", plan)
    completed = []
    try:
        for entry in plan["entries"]:
            config = entry["config"]
            config["dataset"]["query_ids_file"] = str((output / "query_sets" / f"{entry['corpus']}.json").resolve())
            config["dataset"]["query_limit"] = len(selections[entry["corpus"]])
            config["experiment"] = {k: entry[k] for k in ("method", "corpus", "encoder", "profile", "repetition")} | {"suite": plan["id"]}
            filename = output / "configs" / f"{entry['id']}.toml"
            filename.write_text(dumps_toml(config), encoding="utf-8")
            entry["status"] = "running"
            write_json(output / "suite-manifest.json", plan)
            run(filename, output / "runs" / entry["id"], debug=debug)
            entry["status"] = "complete"
            completed.append(output / "runs" / entry["id"])
            report(completed, output / "comparison", overwrite=True)
            write_json(output / "suite-manifest.json", plan)
        plan["status"] = "complete"
        return plan
    except BaseException as error:
        plan["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        plan["failure_type"] = type(error).__name__
        raise
    finally:
        plan["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "suite-manifest.json", plan)
