from __future__ import annotations
import json
import uuid
from ..datasets.schema import Chunk, Hit
from ..credentials import get_secret
from .exact import validate_vectors

class MilvusStore:
    """Run-isolated collection; never drops or overwrites an existing collection."""

    def __init__(self, config: dict, chunks: list[Chunk], vectors: list[list[float]]):
        validate_vectors(chunks, vectors)
        try:
            from pymilvus import DataType, MilvusClient
        except ImportError as error:
            raise RuntimeError('Install Milvus support: pip install -e ".[milvus]"') from error
        kwargs = {"uri": config.get("uri", "http://localhost:19530")}
        if config.get("token_env"):
            token = get_secret(config["token_env"])
            if not token:
                raise ValueError(f"Missing Milvus credential environment variable {config['token_env']}")
            kwargs["token"] = token
        self.client = MilvusClient(**kwargs)
        self.collection = f"raglab_{uuid.uuid4().hex}"
        self.chunks = {c.id: c for c in chunks}
        schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=4096)
        schema.add_field("doc_id", DataType.VARCHAR, max_length=4096)
        schema.add_field("vector", DataType.FLOAT_VECTOR, dim=len(vectors[0]))
        index = MilvusClient.prepare_index_params()
        # FLAT deliberately removes approximate-index recall as a confound in preliminary runs.
        index.add_index(field_name="vector", index_type="FLAT", metric_type="COSINE")
        self.client.create_collection(collection_name=self.collection, schema=schema, index_params=index)
        for start in range(0, len(chunks), 256):
            rows = [{"id": c.id, "doc_id": c.doc_id, "vector": v}
                    for c, v in zip(chunks[start:start+256], vectors[start:start+256])]
            self.client.insert(collection_name=self.collection, data=rows)
        self.client.flush(collection_name=self.collection)
        self.client.load_collection(collection_name=self.collection)

    def search(self, vector: list[float], allowed: set[str], limit: int) -> list[Hit]:
        if not allowed:
            return []
        results = self.client.search(
            collection_name=self.collection, data=[vector], anns_field="vector", limit=limit,
            filter="doc_id in " + json.dumps(sorted(allowed), ensure_ascii=True),
            search_params={"metric_type": "COSINE", "params": {}},
            consistency_level="Strong",
        )[0]
        return [Hit(self.chunks[str(row["id"])], float(row["distance"])) for row in results]

    def close(self) -> None:
        self.client.close()  # Retain collection for inspection; explicit cleanup is left to the owner.


