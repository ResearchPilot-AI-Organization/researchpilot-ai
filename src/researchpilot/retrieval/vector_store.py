"""Persistent ChromaDB vector store for ResearchPilot chunks.

Embeddings are computed by our own embedder (never Chroma's default), stored
with cosine distance, and every chunk keeps its paper_id / title / pages /
domain metadata. An ``index_manifest.json`` written next to the database
records which model and dataset produced the index, so a query-time model that
doesn't match the indexed vectors fails loudly instead of returning garbage.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .schema import Chunk

log = logging.getLogger(__name__)

MANIFEST_NAME = "index_manifest.json"


class IndexMismatchError(RuntimeError):
    pass


class ChromaVectorStore:
    def __init__(self, persist_dir: str | Path, collection_name: str):
        import chromadb
        from chromadb.config import Settings

        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(
            path=str(self.persist_dir), settings=Settings(anonymized_telemetry=False)
        )
        self._collection = None

    # ------------------------------------------------------------------ collection
    @property
    def collection(self):
        if self._collection is None:
            self._collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
                embedding_function=None,  # we always pass our own embeddings
            )
        return self._collection

    def exists(self) -> bool:
        return self.collection_name in [
            getattr(c, "name", c) for c in self.client.list_collections()
        ]

    def count(self) -> int:
        return self.collection.count() if self.exists() else 0

    def reset(self) -> None:
        if self.exists():
            self.client.delete_collection(self.collection_name)
        self._collection = None
        self.manifest_path.unlink(missing_ok=True)

    # ------------------------------------------------------------------ manifest
    @property
    def manifest_path(self) -> Path:
        return self.persist_dir / f"{self.collection_name}.{MANIFEST_NAME}"

    def read_manifest(self) -> dict[str, Any] | None:
        if not self.manifest_path.exists():
            return None
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def write_manifest(self, **info: Any) -> dict[str, Any]:
        manifest = {
            "collection": self.collection_name,
            "count": self.count(),
            "distance": "cosine",
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **info,
        }
        self.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    def check_compatible(self, embedding_model: str, dimension: int | None = None) -> None:
        manifest = self.read_manifest()
        if not manifest:
            return
        if manifest.get("embedding_model") != embedding_model:
            raise IndexMismatchError(
                f"Index '{self.collection_name}' was built with '{manifest.get('embedding_model')}' "
                f"but the current model is '{embedding_model}'. Rebuild with --rebuild or use "
                "a different --collection."
            )
        if dimension and manifest.get("embedding_dim") and manifest["embedding_dim"] != dimension:
            raise IndexMismatchError(
                f"Embedding dimension mismatch: index={manifest['embedding_dim']} model={dimension}"
            )

    # ------------------------------------------------------------------ writes
    def existing_ids(self, page_size: int = 5_000) -> set[str]:
        if not self.exists():
            return set()
        ids: set[str] = set()
        offset = 0
        while True:
            batch = self.collection.get(include=[], limit=page_size, offset=offset)["ids"]
            ids.update(batch)
            if len(batch) < page_size:
                return ids
            offset += page_size

    def add(self, chunks: Sequence[Chunk], embeddings: np.ndarray) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length differ")
        self.collection.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=np.asarray(embeddings, dtype=np.float32).tolist(),
            documents=[c.text for c in chunks],
            metadatas=[c.to_metadata() for c in chunks],
        )

    def index_chunks(
        self,
        chunks: Sequence[Chunk],
        embedder,
        *,
        batch_size: int = 1_000,
        embed_with_title: bool = True,
        rebuild: bool = False,
        dataset_fingerprint: str | None = None,
        progress: bool = True,
    ) -> dict[str, Any]:
        """Embed and upsert chunks. Resumable: ids already in the index are skipped."""
        if rebuild:
            log.info("Rebuild requested: dropping collection %s", self.collection_name)
            self.reset()
        self.check_compatible(embedder.model_name)

        done = self.existing_ids()
        todo = [c for c in chunks if c.chunk_id not in done]
        log.info("%d chunks total, %d already indexed, %d to embed", len(chunks), len(done), len(todo))

        max_batch = min(batch_size, getattr(self.client, "get_max_batch_size", lambda: batch_size)())
        t0 = time.perf_counter()
        dim = None
        for start in range(0, len(todo), max_batch):
            batch = todo[start:start + max_batch]
            texts = [f"{c.title}\n\n{c.text}" if embed_with_title and c.title else c.text for c in batch]
            vecs = embedder.embed_documents(texts)
            dim = int(vecs.shape[1])
            self.add(batch, vecs)
            if start == 0:  # record the model immediately so a crashed build can't be resumed with another one
                self.write_manifest(embedding_model=embedder.model_name, embedding_dim=dim, status="in_progress")
            if progress:
                n = start + len(batch)
                rate = n / max(time.perf_counter() - t0, 1e-9)
                log.info("  indexed %d/%d (%.0f chunks/s)", n, len(todo), rate)

        if dim is None:
            dim = (self.read_manifest() or {}).get("embedding_dim")
        return self.write_manifest(
            embedding_model=embedder.model_name,
            embedding_dim=dim,
            embed_with_title=embed_with_title,
            dataset_fingerprint=dataset_fingerprint,
            n_papers=len({c.paper_id for c in chunks}),
            seconds=round(time.perf_counter() - t0, 1),
            newly_indexed=len(todo),
            status="complete",
        )

    # ------------------------------------------------------------------ reads
    def query(
        self, embeddings: np.ndarray, top_k: int, where: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return self.collection.query(
            query_embeddings=np.atleast_2d(np.asarray(embeddings, dtype=np.float32)).tolist(),
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
