from __future__ import annotations


from ..datasets.schema import Chunk, Query
from dataclasses import replace


def evidence_metrics(query: Query, chunks: list[Chunk]) -> dict[str, float | None]:
    if query.evidence_sets:
        results = [evidence_metrics(replace(query, evidence=items, evidence_sets=()), chunks) for items in query.evidence_sets]
        return {key: max(values) if (values := [r[key] for r in results if r[key] is not None]) else None for key in results[0]}
    gold_docs = set(query.relevant_doc_ids) | {e.doc_id for e in query.evidence}
    retrieved_docs = {c.doc_id for c in chunks}
    first = next((i for i, c in enumerate(chunks, 1) if c.doc_id in gold_docs), None)
    result = {
        "document_recall": len(gold_docs & retrieved_docs)/len(gold_docs) if gold_docs else None,
        "document_hit": float(bool(gold_docs & retrieved_docs)) if gold_docs else None,
        "all_documents": float(gold_docs <= retrieved_docs) if gold_docs else None,
        "document_reciprocal_rank": (1/first if first else 0.0) if gold_docs else None,
        "evidence_recall": None, "all_evidence": None, "evidence_character_coverage": None,
    }
    if query.evidence:
        fractions = []
        for evidence in query.evidence:
            intervals = sorted((max(c.start, evidence.start), min(c.end, evidence.end))
                               for c in chunks if c.doc_id == evidence.doc_id
                               and c.start < evidence.end and c.end > evidence.start)
            covered, last = 0, evidence.start
            for start, end in intervals:
                covered += max(0, end - max(last, start))
                last = max(last, end)
            fractions.append(covered / (evidence.end-evidence.start))
        result.update(
            evidence_recall=sum(f == 1.0 for f in fractions)/len(fractions),
            all_evidence=float(all(f == 1.0 for f in fractions)),
            evidence_character_coverage=sum(fractions)/len(fractions),
        )
    return result


