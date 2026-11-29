"""Vectorized exact cosine search; same ranking definition as the reference store."""
from __future__ import annotations
import math
from ..datasets.schema import Hit
from .exact import validate_vectors


class NumpyExactStore:
    def __init__(self, chunks, vectors):
        import numpy as np
        validate_vectors(chunks, vectors)
        self.np=np;self.chunks=chunks
        self.matrix=np.asarray(vectors,dtype=np.float64)
        self.norms=np.linalg.norm(self.matrix,axis=1)
        self.by_document={}
        for index,chunk in enumerate(chunks):
            self.by_document.setdefault(chunk.doc_id,[]).append(index)

    def search(self, vector, allowed, limit):
        np=self.np;query=np.asarray(vector,dtype=np.float64)
        if query.ndim!=1 or len(query)!=self.matrix.shape[1]:
            raise ValueError('Vector dimensions do not match')
        indexes=sorted(i for doc_id in allowed for i in self.by_document.get(doc_id,()))
        if not indexes:return []
        indexes=np.asarray(indexes,dtype=np.int64)
        denominator=self.norms[indexes]*np.linalg.norm(query)
        scores=np.divide(self.matrix[indexes]@query,denominator,out=np.zeros(len(indexes)),where=denominator!=0)
        # Sort all exact scores, including ties, by the same stable chunk ID rule.
        ranked=sorted(zip(indexes,scores),key=lambda x:(-float(x[1]),self.chunks[x[0]].id))[:limit]
        return [Hit(self.chunks[index],float(score)) for index,score in ranked]

    def close(self):
        pass
