from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Document:
    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    allowed_groups: tuple[str, ...] = ()  # Empty means public in this experiment schema.


@dataclass(frozen=True)
class Evidence:
    doc_id: str
    start: int
    end: int  # Python Unicode character offsets, exclusive end.


@dataclass(frozen=True)
class Query:
    id: str
    text: str
    language: str = "en"
    answers: tuple[str, ...] = ()
    evidence: tuple[Evidence, ...] = ()
    relevant_doc_ids: tuple[str, ...] = ()
    answerable: bool = True
    groups: tuple[str, ...] = ()
    filters: dict[str, Any] = field(default_factory=dict)
    evidence_sets: tuple[tuple[Evidence, ...], ...] = ()  # Alternative sufficient sets; each set is jointly required.
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    text: str
    start: int
    end: int


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {error.msg}") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            rows.append(row)
    return rows


def _strings(row: dict, key: str) -> tuple[str, ...]:
    value = row.get(key, [])
    if not isinstance(value, list) or any(not isinstance(x, str) for x in value):
        raise ValueError(f"{key} must be a list of strings")
    return tuple(value)


def _identity(row: dict) -> None:
    if not isinstance(row.get("id"), str) or not row["id"]:
        raise ValueError("Every record needs a nonempty string id")
    if not isinstance(row.get("text"), str) or not row["text"].strip():
        raise ValueError(f"Record {row['id']} needs nonempty text")


def eligible(document: Document, query: Query) -> bool:
    permitted = not document.allowed_groups or bool(set(document.allowed_groups) & set(query.groups))
    return permitted and all(document.metadata.get(k) == v for k, v in query.filters.items())


def load_dataset(corpus_path: Path, queries_path: Path) -> tuple[list[Document], list[Query]]:
    documents = []
    for row in read_jsonl(corpus_path):
        _identity(row)
        metadata = row.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError("metadata must be an object")
        documents.append(Document(row["id"], row["text"], metadata, _strings(row, "allowed_groups")))
    if not documents or len({d.id for d in documents}) != len(documents):
        raise ValueError("Corpus must be nonempty and document IDs must be unique")
    by_id = {d.id: d for d in documents}
    queries = []
    for row in read_jsonl(queries_path):
        _identity(row)
        if not isinstance(row.get("answerable", True), bool):
            raise ValueError("answerable must be a boolean")
        def parse_evidence(items):
            if not isinstance(items, list):
                raise ValueError("evidence must be an array")
            parsed = []
            for item in items:
                if not isinstance(item, dict):
                    raise ValueError("evidence entries must be objects")
                doc_id, start, end = item.get("doc_id"), item.get("start"), item.get("end")
                if doc_id not in by_id:
                    raise ValueError(f"Unknown evidence document: {doc_id}")
                if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(by_id[doc_id].text):
                    raise ValueError(f"Invalid evidence offsets for {doc_id}: {start}:{end}")
                parsed.append(Evidence(doc_id, start, end))
            if len(parsed) != len(set(parsed)):
                raise ValueError(f"Duplicate evidence spans for {row['id']}")
            return tuple(parsed)
        evidence = parse_evidence(row.get("evidence", []))
        alternatives = row.get("evidence_sets", [])
        if not isinstance(alternatives, list):
            raise ValueError("evidence_sets must be an array")
        evidence_sets = tuple(parse_evidence(items) for items in alternatives)
        if any(not items for items in evidence_sets) or (evidence and evidence_sets):
            raise ValueError("Use nonempty alternative evidence_sets or jointly required evidence, not both")
        metadata = row.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError("query metadata must be an object")
        filters = row.get("filters", {})
        if not isinstance(filters, dict):
            raise ValueError("filters must be an object")
        query = Query(
            id=row["id"], text=row["text"], language=row.get("language", "en"),
            answers=_strings(row, "answers"), evidence=tuple(evidence),
            relevant_doc_ids=_strings(row, "relevant_doc_ids"), answerable=row.get("answerable", True),
            groups=_strings(row, "groups"), filters=filters, evidence_sets=evidence_sets, metadata=metadata,
        )
        gold_ids = set(query.relevant_doc_ids) | {e.doc_id for e in evidence} | {e.doc_id for items in evidence_sets for e in items}
        if not query.answerable and gold_ids:
            raise ValueError(f"Unanswerable query {query.id} must not declare positive evidence")
        for doc_id in gold_ids:
            if doc_id not in by_id:
                raise ValueError(f"Unknown relevant document: {doc_id}")
            if not eligible(by_id[doc_id], query):
                raise ValueError(f"Gold document {doc_id} is outside query {query.id}'s scope")
        queries.append(query)
    if not queries or len({q.id for q in queries}) != len(queries):
        raise ValueError("Queries must be nonempty and query IDs must be unique")
    return documents, queries


def chunk_documents(documents: list[Document], size: int, overlap: int) -> list[Chunk]:
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Require chunk_size > 0 and 0 <= chunk_overlap < chunk_size")
    chunks = []
    for doc in documents:
        start = 0
        while start < len(doc.text):
            end = min(start + size, len(doc.text))
            chunks.append(Chunk(f"{doc.id}:{start}:{end}", doc.id, doc.text[start:end], start, end))
            if end == len(doc.text):
                break
            start = end - overlap
    return chunks
