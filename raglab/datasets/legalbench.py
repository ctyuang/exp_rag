"""Explicit local imports: no automatic downloads or changes to source datasets."""
from __future__ import annotations

import json
import tempfile
import unicodedata
from pathlib import Path

from .schema import load_dataset
from ..io import digest, write_json


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def import_legalbench(root: Path, output: Path) -> dict:
    """root contains corpus/ and benchmarks/*.json from the official archive."""
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}; choose a new output path")
    corpus_root = root / "corpus"
    corpus, queries, hashes = [], [], {}
    path_aliases = {}
    for path in sorted(corpus_root.rglob("*")):
        if path.is_file():
            # No newline translation: preserve official Unicode character offsets.
            text = path.read_bytes().decode("utf-8")
            if text.strip():
                doc_id = path.relative_to(corpus_root).as_posix()
                corpus.append({"id": doc_id, "text": text})
                hashes[f"corpus/{doc_id}"] = digest(path)
    doc_ids = {document["id"] for document in corpus}
    normalized_ids: dict[str, list[str]] = {}
    for doc_id in sorted(doc_ids):
        normalized_ids.setdefault(unicodedata.normalize("NFC", doc_id), []).append(doc_id)

    def resolve_reference(reference: str) -> str:
        if reference in doc_ids:
            return reference
        matches = normalized_ids.get(unicodedata.normalize("NFC", reference), [])
        if len(matches) == 1:
            path_aliases[reference] = matches[0]
            return matches[0]
        if matches:
            raise ValueError(f"Ambiguous Unicode-equivalent corpus filenames for: {reference}")
        raise ValueError(f"Unknown evidence document: {reference}")

    for path in sorted((root / "benchmarks").glob("*.json")):
        benchmark = json.loads(path.read_text(encoding="utf-8"))
        hashes[f"benchmarks/{path.name}"] = digest(path)
        for index, test in enumerate(benchmark["tests"]):
            evidence = [{"doc_id": resolve_reference(s["file_path"]), "start": s["span"][0], "end": s["span"][1]}
                        for s in test["snippets"]]
            queries.append({"id": f"{path.stem}:{index}", "text": test["query"], "language": "en", "evidence": evidence})
    if not corpus or not queries:
        raise ValueError("Expected nonempty corpus/ and benchmarks/*.json in LegalBench-RAG data root")
    manifest = {
        "source": "LegalBench-RAG", "documents": len(corpus), "queries": len(queries),
        "source_sha256": hashes, "answer_references": False,
        "reference_path_aliases": path_aliases,
        "notes": ["Full supplied corpus retained; no gold-based corpus filtering.",
                  "Unicode-equivalent filename references resolved to actual corpus IDs; text and offsets unchanged.",
                  "Metrics are raglab diagnostics, not an implementation of the official benchmark scoring.",
                  "No reference prose answers are synthesized from gold evidence."],
    }
    # Publish only a fully validated dataset. Failed imports leave no partial output.
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".legalbench-import-", dir=output.parent) as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        write_jsonl(stage / "corpus.jsonl", corpus)
        write_jsonl(stage / "queries.jsonl", queries)
        load_dataset(stage / "corpus.jsonl", stage / "queries.jsonl")
        write_json(stage / "import_manifest.json", manifest)
        if output.exists():
            raise FileExistsError(f"Output directory already exists: {output}")
        stage.rename(output)
    return manifest
