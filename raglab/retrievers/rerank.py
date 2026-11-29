from __future__ import annotations
from ..datasets.schema import Hit

class Reranker:
    def __init__(self, config: dict):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as error:
            raise RuntimeError('Install embeddings support: pip install -e ".[embeddings]"') from error
        self.model = CrossEncoder(config["model"], revision=config.get("revision"), device=config.get("device"))
        self.model.model.eval()
        for parameter in self.model.model.parameters():
            parameter.requires_grad_(False)

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        if not hits:
            return []
        scores = self.model.predict([(query, hit.chunk.text) for hit in hits], show_progress_bar=False)
        ranked = [Hit(hit.chunk, float(score)) for hit, score in zip(hits, scores)]
        return sorted(ranked, key=lambda h: (-h.score, h.chunk.id))

