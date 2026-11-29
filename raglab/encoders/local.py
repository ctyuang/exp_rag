from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

from ..progress import Progress


def tokenize(text: str) -> list[str]:
    """Deterministic EN words + individual CJK characters; diagnostic baseline only."""
    return re.findall(r"[\u3400-\u9fff]|[^\W_]+", _space_cjk(text).casefold(), re.UNICODE)


def _space_cjk(text: str) -> str:
    return re.sub(r"([\u3400-\u9fff])", r" \1 ", text)


class Encoder(Protocol):
    def encode_documents(self, texts: list[str]) -> list[list[float]]: ...
    def encode_queries(self, texts: list[str]) -> list[list[float]]: ...
    def describe(self) -> dict: ...


class HashEncoder:
    """Offline plumbing fixture. Not a semantic encoder or a scientific baseline."""

    def __init__(self, dimension: int = 256):
        if dimension <= 0:
            raise ValueError("Hash dimension must be positive")
        self.dimension = dimension

    def _encode(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = [0.0] * self.dimension
            for token in tokenize(text):
                digest = hashlib.sha256(token.encode()).digest()
                index = int.from_bytes(digest[:8], "big") % self.dimension
                vector[index] += 1.0 if digest[8] % 2 else -1.0
            norm = math.sqrt(sum(x * x for x in vector)) or 1.0
            vectors.append([x / norm for x in vector])
        return vectors

    encode_documents = _encode
    encode_queries = _encode

    def describe(self) -> dict:
        return {"provider": "hash", "dimension": self.dimension, "scientific_use": False}


class SentenceTransformerEncoder:
    def __init__(self, config: dict, progress: Progress | None = None):
        self.progress = progress or Progress()
        self.progress.log("Importing Sentence Transformers and its dependencies")
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError('Install embeddings support: pip install -e ".[embeddings]"') from error
        self.config = config
        if "cpu_threads" in config:
            import torch
            torch.set_num_threads(config["cpu_threads"])
        self.progress.log("Loading encoder weights, tokenizer and device placement")
        self.model = SentenceTransformer(
            config["model"], revision=config.get("revision"), device=config.get("device"),
            trust_remote_code=False,
            **({"cache_folder": config["cache_folder"]} if config.get("cache_folder") else {}),
            **({"local_files_only": True} if config.get("local_files_only") else {}),
        )
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        if "max_seq_length" in config:
            if config["max_seq_length"] > self.model.max_seq_length:
                raise ValueError("encoder.max_seq_length cannot exceed the loaded model's supported input length")
            self.model.max_seq_length = config["max_seq_length"]
        self.progress.log(
            f"Encoder ready: device={self.model.device}, "
            f"dimension={self.model.get_sentence_embedding_dimension()}, "
            f"max_seq_length={self.model.max_seq_length}, "
            f"batch_size={config.get('batch_size', 16)}; weights frozen"
        )

    def _encode(self, texts: list[str], kind: str) -> list[list[float]]:
        prompt = self.config.get(f"{kind}_prompt", "")
        # Fail before inference rather than silently discarding evidence or query text.
        for start in range(0, len(texts), 256):
            encoded = self.model.tokenizer(
                [prompt + text for text in texts[start:start+256]],
                add_special_tokens=True, truncation=False, padding=False,
                return_attention_mask=False, verbose=False,
            )
            for offset, ids in enumerate(encoded["input_ids"]):
                if len(ids) > self.model.max_seq_length:
                    raise ValueError(
                        f"{kind} input {start+offset} has {len(ids)} tokens including its prompt; "
                        f"encoder limit is {self.model.max_seq_length}. Use token-aware chunking "
                        "for documents or shorten the question/prompt. No text was silently truncated."
                    )
        # Explicit prompts avoid accidentally applying a model's default query prompt to documents.
        values = self.model.encode(
            texts, prompt=prompt,
            batch_size=self.config.get("batch_size", 16), normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=self.progress.enabled,
        )
        return values.tolist()

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts, "document")

    def encode_queries(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts, "query")

    def describe(self) -> dict:
        first = self.model[0]
        auto_model = getattr(first, "auto_model", None)
        resolved = getattr(getattr(auto_model, "config", None), "_commit_hash", None)
        return {
            "provider": "sentence_transformers", "model": self.config["model"],
            "requested_revision": self.config.get("revision"), "resolved_revision": resolved or self.config.get("revision"),
            "device": str(self.model.device),
            "dimension": self.model.get_sentence_embedding_dimension(),
            "max_seq_length": self.model.max_seq_length, "frozen": True,
            "query_prompt": self.config.get("query_prompt", ""),
            "document_prompt": self.config.get("document_prompt", ""), "normalized": True,
        }


def make_encoder(config: dict, progress: Progress | None = None) -> Encoder:
    if config["provider"] == "hash":
        return HashEncoder(config.get("dimension", 256))
    if config["provider"] == "sentence_transformers":
        return SentenceTransformerEncoder(config, progress=progress)
    raise ValueError(f"Unknown encoder provider: {config['provider']}")
