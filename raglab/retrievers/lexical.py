from __future__ import annotations
import math
import sys
from collections import Counter
from ..datasets.schema import Chunk, Hit
from ..encoders import tokenize

class BM25:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.counts = [Counter(sys.intern(token) for token in tokenize(c.text)) for c in chunks]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.avg_length = sum(self.lengths) / max(1, len(chunks)) or 1.0
        df = Counter(term for counts in self.counts for term in counts)
        self.idf = {t: math.log(1 + (len(chunks)-n+0.5)/(n+0.5)) for t, n in df.items()}

    def search(self, text: str, allowed: set[str], limit: int) -> list[Hit]:
        terms = set(tokenize(text))
        hits = []
        for chunk, counts, length in zip(self.chunks, self.counts, self.lengths):
            if chunk.doc_id not in allowed:
                continue
            score = sum(self.idf.get(t, 0) * counts[t] * (self.k1+1) /
                        (counts[t] + self.k1*(1-self.b+self.b*length/self.avg_length))
                        for t in terms if counts[t])
            if score > 0:
                hits.append(Hit(chunk, score))
        return sorted(hits, key=lambda h: (-h.score, h.chunk.id))[:limit]


def reciprocal_rank_fusion(rankings: list[list[Hit]], constant: int = 60) -> list[Hit]:
    scores: dict[str, float] = {}
    chunks = {}
    for ranking in rankings:
        seen = set()
        for rank, hit in enumerate(ranking, 1):
            if hit.chunk.id in seen:
                continue
            seen.add(hit.chunk.id)
            chunks[hit.chunk.id] = hit.chunk
            scores[hit.chunk.id] = scores.get(hit.chunk.id, 0) + 1/(constant+rank)
    return [Hit(chunks[key], scores[key]) for key in sorted(scores, key=lambda k: (-scores[k], k))]
