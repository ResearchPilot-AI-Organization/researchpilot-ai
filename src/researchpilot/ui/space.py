"""A 3D map of the paper collection, computed from the project's own embeddings.

Each paper is the average of its indexed passage vectors. The map shows the first three principal
components of those averages, so papers on similar topics tend to sit close together. It is a
projection: most of the detail of the 384 dimensions is lost, which is why "related papers" are
ranked with the full vectors instead. A question is embedded by the same model and placed on the
same axes.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)
PAGE = 4_000
RELATED = 6


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


class PaperSpace:
    def __init__(self, papers: list[str], vectors: np.ndarray, counts: np.ndarray):
        self.papers, self.vectors, self.counts = papers, _unit(vectors), counts
        self.mean = self.vectors.mean(axis=0)
        _, sizes, axes = np.linalg.svd(self.vectors - self.mean, full_matrices=False)
        self.axes = axes[:3]
        self.explained = float((sizes[:3] ** 2).sum() / max((sizes ** 2).sum(), 1e-12))
        points = (self.vectors - self.mean) @ self.axes.T
        self.scale = float(np.abs(points).max()) or 1.0
        self.points = points / self.scale

    # ----------------------------------------------------------------- building
    @classmethod
    def build(cls, retriever: Any, cache_dir: Path | None = None) -> "PaperSpace | None":
        """None when the retriever has no vector store (tests) or the map cannot be built."""
        store = getattr(retriever, "store", None)
        if store is None:
            return None
        try:
            key = f"{store.collection_name}:{store.count()}"
            cache = cache_dir / "ui_paper_space.npz" if cache_dir else None
            if cache and cache.is_file():
                with np.load(cache, allow_pickle=False) as saved:
                    if str(saved["key"]) == key:
                        return cls([str(p) for p in saved["papers"]], saved["vectors"], saved["counts"])
            space = cls(*cls._average(store))
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.savez(cache, key=key, papers=np.array(space.papers), vectors=space.vectors, counts=space.counts)
            return space
        except Exception as exc:  # noqa: BLE001 - the map is optional, the assistant is not
            log.warning("paper map unavailable: %s", exc)
            return None

    @classmethod
    def from_cache(cls, cache_dir: Path) -> "PaperSpace | None":
        """The map saved by the last start of the app, for the website export."""
        cache = cache_dir / "ui_paper_space.npz"
        if not cache.is_file():
            return None
        with np.load(cache, allow_pickle=False) as saved:
            return cls([str(p) for p in saved["papers"]], saved["vectors"], saved["counts"])

    @staticmethod
    def _average(store: Any) -> tuple[list[str], np.ndarray, np.ndarray]:
        sums: dict[str, np.ndarray] = {}
        counts: dict[str, int] = {}
        offset = 0
        while True:
            page = store.collection.get(include=["embeddings", "metadatas"], limit=PAGE, offset=offset)
            for meta, vector in zip(page["metadatas"], page["embeddings"]):
                paper = str(meta["paper_id"])
                vector = np.asarray(vector, dtype=np.float64)
                sums[paper] = sums[paper] + vector if paper in sums else vector.copy()
                counts[paper] = counts.get(paper, 0) + 1
            offset += len(page["ids"])
            if len(page["ids"]) < PAGE:
                break
        papers = sorted(sums)
        return (papers, np.stack([sums[p] / counts[p] for p in papers]).astype(np.float32),
                np.array([counts[p] for p in papers]))

    # ----------------------------------------------------------------- reading
    def locate(self, retriever: Any, text: str) -> list[float] | None:
        """Where a question falls on the map."""
        try:
            vector = _unit(np.asarray(retriever.embedder.embed_query(text), dtype=np.float32))
            point = (vector - self.mean) @ self.axes.T / self.scale
            return [round(float(x), 4) for x in np.clip(point, -1.4, 1.4)]
        except Exception as exc:  # noqa: BLE001
            log.warning("could not place the question on the map: %s", exc)
            return None

    def related(self, paper: str) -> list[dict[str, Any]]:
        if paper not in self.papers:
            return []
        i = self.papers.index(paper)
        scores = self.vectors @ self.vectors[i]
        order = [j for j in np.argsort(-scores) if j != i][:RELATED]
        return [{"paper_id": self.papers[j], "score": round(float(scores[j]), 3)} for j in order]

    def to_dict(self) -> dict[str, Any]:
        return {"explained": round(self.explained, 3),
                "points": [{"id": p, "at": [round(float(x), 4) for x in self.points[i]], "passages": int(self.counts[i])}
                           for i, p in enumerate(self.papers)]}
