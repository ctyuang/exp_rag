"""Content-addressed chunks and resumable document embeddings (one writer per cache)."""
from __future__ import annotations

import array
import importlib.metadata
import json
import math
import re
import sqlite3
import sys
import time
from dataclasses import asdict
from pathlib import Path

from .data import Chunk
from .io import digest, fingerprint, write_json


def pinned_encoder(config: dict) -> dict:
    """Pin an already cached Hugging Face snapshot without requesting network access."""
    result = dict(config)
    if result.get("provider") == "sentence_transformers" and not re.fullmatch(r"[a-f0-9]{40}", result.get("revision", "")):
        try:
            from huggingface_hub import try_to_load_from_cache
            cached = try_to_load_from_cache(result["model"], "config.json", revision=result.get("revision"), cache_dir=result.get("cache_folder"))
            if isinstance(cached, str):
                parts = Path(cached).parts
                revision = parts[parts.index("snapshots") + 1]
                if re.fullmatch(r"[a-f0-9]{40}", revision):
                    result["revision"] = revision
        except (ImportError, ValueError, OSError):
            pass
    return result


def stable_encoder(config: dict) -> bool:
    return config.get("provider") == "hash" or bool(re.fullmatch(r"[a-f0-9]{40}", config.get("revision", "")))


def implementation_identity() -> dict:
    # Include implementation and inference dependency versions, not just model names.
    files = ("chunking.py", "encoders/local.py", "datasets/schema.py", "artifacts.py")
    result = {name: digest(Path(__file__).parent / name) for name in files}
    for package in ("sentence-transformers", "transformers", "torch", "tokenizers"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return result


class Artifacts:
    def __init__(self, config: dict, progress):
        settings = config.get("artifacts", {})
        self.enabled = settings.get("enabled", False)
        self.root = Path(settings.get("root", "artifacts"))
        self.block_size = settings.get("checkpoint_chunks", 256)
        if type(self.enabled) is not bool or type(self.block_size) is not int or self.block_size <= 0:
            raise ValueError("artifacts.enabled must be boolean; checkpoint_chunks must be positive")
        self.progress = progress
        self.identity = implementation_identity()
        self.records = {}

    def chunks(self, docs, corpus_path, config, builder):
        recipe = dict(config["chunking"])
        if recipe.get("mode", "characters") == "tokens":
            recipe["tokenizer"] = recipe.get("tokenizer", config["encoder"])
        start = time.perf_counter()
        prebuilt = None
        if self.enabled and recipe.get("mode", "characters") == "tokens" and not stable_encoder(recipe["tokenizer"]):
            # A first tokenizer download can resolve a floating model name to a snapshot.
            # Build once, then key the resulting chunks by the resolved snapshot.
            prebuilt = builder()
            resolved = pinned_encoder(recipe["tokenizer"])
            recipe["tokenizer"] = resolved
            if "tokenizer" in config["chunking"]:
                config["chunking"]["tokenizer"] = resolved
            config["encoder"] = pinned_encoder(config["encoder"])
        key = fingerprint({"corpus": digest(corpus_path), "recipe": recipe, "implementation": self.identity})
        usable = self.enabled and (recipe.get("mode", "characters") != "tokens" or stable_encoder(recipe["tokenizer"]))
        directory = self.root / "chunks" / key
        hit = usable and (directory / "manifest.json").exists()
        if hit:
            metadata = json.loads((directory / "manifest.json").read_text())
            if digest(directory / "chunks.jsonl") != metadata["sha256"]:
                raise ValueError(f"Corrupt chunk artifact: {directory}")
            with (directory / "chunks.jsonl").open(encoding="utf-8") as stream:
                chunks = [Chunk(**json.loads(line)) for line in stream]
        else:
            chunks = prebuilt if prebuilt is not None else builder()
            metadata = {"build_seconds": time.perf_counter() - start}
            if usable:
                directory.mkdir(parents=True, exist_ok=True)
                temporary = directory / "chunks.jsonl.partial"
                with temporary.open("w", encoding="utf-8") as stream:
                    for chunk in chunks:
                        stream.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
                temporary.replace(directory / "chunks.jsonl")
                metadata.update(sha256=digest(directory / "chunks.jsonl"), count=len(chunks), key=key)
                write_json(directory / "manifest.json", metadata)
        self.records["chunks"] = {"key": key, "reused": hit, "persisted": usable,
                                   "elapsed_seconds": time.perf_counter() - start,
                                   "original_build_seconds": metadata["build_seconds"]}
        self.progress.log(f"Chunk artifact: {'reuse' if hit else 'build'} {key[:12]}")
        return chunks, key

    def embeddings(self, chunks, chunk_key, config, encoder):
        # A floating model revision is never a valid persistent embedding cache identity.
        usable = self.enabled and stable_encoder(config)
        if self.enabled and not usable:
            self.progress.log("Embedding cache disabled: model revision is not pinned; rerun after weights are cached or set an immutable revision")
        key = fingerprint({"chunks": chunk_key, "encoder": config, "implementation": self.identity, "byteorder": sys.byteorder})
        start = time.perf_counter()
        if not usable:
            vectors = encoder.encode_documents([c.text for c in chunks])
            elapsed = time.perf_counter() - start
            self.records["embeddings"] = {"key": key, "persisted": False, "reused": False,
                                           "elapsed_seconds": elapsed, "original_build_seconds": elapsed}
            return vectors
        directory = self.root / "embeddings" / key
        directory.mkdir(parents=True, exist_ok=True)
        import fcntl
        lock = (directory / ".writer.lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            raise RuntimeError(f"Embedding artifact is in use by another process: {directory}") from None
        db = sqlite3.connect(directory / "vectors.sqlite3", timeout=1)
        try:
            db.execute("CREATE TABLE IF NOT EXISTS vectors (position INTEGER PRIMARY KEY, chunk_id TEXT NOT NULL, vector BLOB NOT NULL, checksum TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            metadata = dict(db.execute("SELECT key, value FROM metadata"))
            if metadata and metadata.get("identity") != key:
                raise ValueError("Embedding artifact identity mismatch")
            db.execute("INSERT OR IGNORE INTO metadata VALUES ('identity', ?)", (key,))
            db.commit()
            rows = db.execute("SELECT position, chunk_id, vector, checksum FROM vectors ORDER BY position")
            vectors = []
            dimension = None
            import hashlib
            for position, chunk_id, payload, checksum in rows:
                if position != len(vectors) or position >= len(chunks) or chunk_id != chunks[position].id or hashlib.sha256(payload).hexdigest() != checksum:
                    raise ValueError("Corrupt or mismatched embedding checkpoint")
                vector = array.array("d")
                vector.frombytes(payload)
                if not vector or any(not math.isfinite(v) for v in vector) or (dimension is not None and len(vector) != dimension):
                    raise ValueError("Invalid embedding checkpoint vector")
                dimension = len(vector)
                vectors.append(vector.tolist())
            resumed = len(vectors)
            build_seconds = float(metadata.get("build_seconds", "0"))
            self.progress.log(f"Embedding checkpoint: {resumed}/{len(chunks)} chunks available")
            for offset in range(resumed, len(chunks), self.block_size):
                block_start = time.perf_counter()
                selected = chunks[offset:offset+self.block_size]
                values = encoder.encode_documents([c.text for c in selected])
                if len(values) != len(selected):
                    raise ValueError("Encoder returned an incorrect number of vectors")
                with db:
                    for index, (chunk, vector) in enumerate(zip(selected, values), offset):
                        if not vector or any(not math.isfinite(v) for v in vector) or (dimension is not None and len(vector) != dimension):
                            raise ValueError("Encoder returned invalid or inconsistent vectors")
                        dimension = len(vector)
                        payload = array.array("d", vector).tobytes()
                        db.execute("INSERT INTO vectors VALUES (?, ?, ?, ?)", (index, chunk.id, payload, hashlib.sha256(payload).hexdigest()))
                    build_seconds += time.perf_counter() - block_start
                    db.execute("INSERT OR REPLACE INTO metadata VALUES ('build_seconds', ?)", (str(build_seconds),))
                vectors.extend(values)
                self.progress.log(f"Embedding checkpoint saved: {len(vectors)}/{len(chunks)} chunks")
            self.records["embeddings"] = {"key": key, "path": str(directory.resolve()), "persisted": True,
                                           "reused": resumed == len(chunks), "resumed_chunks": resumed,
                                           "elapsed_seconds": time.perf_counter() - start,
                                           "original_build_seconds": build_seconds}
            write_json(directory / "manifest.json", self.records["embeddings"])
            return vectors
        finally:
            db.close()
            lock.close()

    def exact_index(self, chunks, chunk_key):
        # Exact search has no trained index: vectors + ordered chunk mapping are its persistent representation.
        key = fingerprint({"type": "exact_cosine_v1", "chunks": chunk_key, "embeddings": self.records["embeddings"]["key"]})
        directory = self.root / "indexes" / key
        record = {"key": key, "type": "exact_cosine", "rebuild_in_memory": True,
                  "chunks": chunk_key, "embeddings": self.records["embeddings"]["key"], "count": len(chunks)}
        if self.records["embeddings"]["persisted"]:
            directory.mkdir(parents=True, exist_ok=True)
            write_json(directory / "manifest.json", record)
        self.records["index"] = record
