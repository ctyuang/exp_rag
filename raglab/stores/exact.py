from __future__ import annotations
import math
from ..datasets.schema import Chunk, Hit

def cosine(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Vector dimensions do not match")
    denom = math.sqrt(sum(v*v for v in left) * sum(v*v for v in right))
    return sum(a*b for a, b in zip(left, right)) / denom if denom else 0.0


def validate_vectors(chunks: list[Chunk], vectors: list[list[float]]) -> None:
    if not chunks or len(chunks) != len(vectors):
        raise ValueError("Expected one vector per chunk in a nonempty corpus")
    dimension = len(vectors[0])
    if not dimension or any(len(v) != dimension or any(not math.isfinite(x) for x in v) for v in vectors):
        raise ValueError("Vectors must have consistent nonzero dimensions and finite values")


class ExactStore:
    def __init__(self, chunks: list[Chunk], vectors: list[list[float]]):
        validate_vectors(chunks, vectors)
        self.chunks, self.vectors = chunks, vectors

    def search(self, vector: list[float], allowed: set[str], limit: int) -> list[Hit]:
        hits = [Hit(c, cosine(vector, v)) for c, v in zip(self.chunks, self.vectors) if c.doc_id in allowed]
        return sorted(hits, key=lambda h: (-h.score, h.chunk.id))[:limit]

    def close(self) -> None:
        pass


