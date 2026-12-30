"""Embeddings and the local vector database.

Choice of vector store: FAISS (``faiss-cpu``) with a JSON sidecar.

* It runs fully offline, needs no server, no Docker and no API key.
* It is a single file on disk plus a small JSON file, so the index can be
  rebuilt or deleted in one step and can be committed or ignored like any
  other build artefact.
* The corpus is a few dozen chunks, so an exact flat index is both the simplest
  and the fastest option - there is nothing to approximate.

If the corpus grew to hundreds of thousands of chunks, swap this class for
Chroma or a hosted vector database; the rest of the pipeline only needs
``build``, ``save``, ``load`` and ``query``.

Embedding model: ``sentence-transformers/all-MiniLM-L6-v2`` - 384 dimensions,
~80 MB, runs on CPU in milliseconds, and is strong on short factual passages,
which is what a store guide is. Vectors are L2-normalised, so the inner product
that FAISS computes is exactly cosine similarity.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import config
from chunking import Chunk


class IndexNotFoundError(RuntimeError):
    """Raised when the vector index has not been built yet."""


class EmbeddingModelError(RuntimeError):
    """Raised when the embedding model cannot be loaded."""


@dataclass
class SearchHit:
    """One retrieval result: a chunk and how similar it was to the question."""

    chunk: Chunk
    score: float

    def to_dict(self) -> dict:
        return {
            "section": self.chunk.section,
            "page": self.chunk.page,
            "pages": self.chunk.pages,
            "score": round(self.score, 4),
            "chunk_id": self.chunk.chunk_id,
            "text": self.chunk.text,
        }


class VectorStore:
    """A small, persistent cosine-similarity index over text chunks."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or config.EMBEDDING_MODEL
        self._model = None
        self._index = None
        self._chunks: list[Chunk] = []

    # --- embeddings --------------------------------------------------------
    @property
    def model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:  # pragma: no cover - install problem
                raise EmbeddingModelError(
                    "sentence-transformers is not installed. Run: pip install -r requirements.txt"
                ) from exc
            try:
                self._model = SentenceTransformer(self.model_name)
            except Exception as exc:  # noqa: BLE001 - any load failure is fatal here
                raise EmbeddingModelError(
                    f"Could not load the embedding model '{self.model_name}'. The first run "
                    "downloads it from Hugging Face, so it needs an internet connection once "
                    f"(about 80 MB). Original error: {exc}"
                ) from exc
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype="float32")

    # --- build / persist ---------------------------------------------------
    def build(self, chunks: list[Chunk]) -> "VectorStore":
        if not chunks:
            raise ValueError("Cannot build an index with no chunks.")
        import faiss

        vectors = self.embed([chunk.text for chunk in chunks])
        index = faiss.IndexFlatIP(vectors.shape[1])  # inner product on unit vectors == cosine
        index.add(vectors)
        self._index = index
        self._chunks = list(chunks)
        return self

    def save(self, index_path: Path | None = None, chunks_path: Path | None = None) -> None:
        if self._index is None:
            raise ValueError("Nothing to save: build the index first.")
        import faiss

        index_path = Path(index_path or config.INDEX_PATH)
        chunks_path = Path(chunks_path or config.CHUNKS_PATH)
        index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(index_path))
        payload = {
            "embedding_model": self.model_name,
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "chunk_count": len(self._chunks),
            "chunks": [chunk.to_dict() for chunk in self._chunks],
        }
        chunks_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, index_path: Path | None = None, chunks_path: Path | None = None) -> "VectorStore":
        import faiss

        index_path = Path(index_path or config.INDEX_PATH)
        chunks_path = Path(chunks_path or config.CHUNKS_PATH)
        if not index_path.exists() or not chunks_path.exists():
            raise IndexNotFoundError(
                "The vector index has not been built yet. Run:  python build_index.py"
            )
        payload = json.loads(chunks_path.read_text(encoding="utf-8"))
        store = cls(model_name=payload.get("embedding_model", config.EMBEDDING_MODEL))
        store._index = faiss.read_index(str(index_path))
        store._chunks = [Chunk.from_dict(item) for item in payload["chunks"]]
        if store._index.ntotal != len(store._chunks):
            raise IndexNotFoundError(
                "The index and its metadata disagree. Rebuild it with: python build_index.py"
            )
        return store

    # --- query -------------------------------------------------------------
    def query(self, question: str, top_k: int | None = None) -> list[SearchHit]:
        if self._index is None or not self._chunks:
            raise IndexNotFoundError("The vector store is empty. Run: python build_index.py")
        top_k = max(1, min(top_k or config.TOP_K, len(self._chunks)))
        vector = self.embed([question])
        scores, positions = self._index.search(vector, top_k)
        hits: list[SearchHit] = []
        for score, position in zip(scores[0], positions[0]):
            if position < 0:
                continue
            hits.append(SearchHit(chunk=self._chunks[int(position)], score=float(score)))
        return hits

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)
