from typing import Any

import numpy as np

from app.rag_pipieline.models import Embeddings, TextChunk


DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class Embedder:
    """Turns text into embedding vectors for retrieval."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        normalize_embeddings: bool = True,
    ) -> None:
        self.model_name = model_name
        self.normalize_embeddings = normalize_embeddings
        self._model: Any | None = None

    def embed_text(
        self,
        text: str,
        source_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Embeddings:
        return self.embed_texts(
            [text],
            source_ids=[source_id],
            metadata_items=[metadata or {}],
        )[0]

    def embed_texts(
        self,
        texts: list[str],
        source_ids: list[str | None] | None = None,
        metadata_items: list[dict[str, Any]] | None = None,
    ) -> list[Embeddings]:
        clean_texts = [text.strip() for text in texts]
        if not clean_texts:
            return []

        if any(not text for text in clean_texts):
            raise ValueError("Cannot embed empty text.")

        source_ids = source_ids or [None] * len(clean_texts)
        metadata_items = metadata_items or [{} for _ in clean_texts]

        if len(source_ids) != len(clean_texts):
            raise ValueError("source_ids must match the number of texts.")

        if len(metadata_items) != len(clean_texts):
            raise ValueError("metadata_items must match the number of texts.")

        vectors = self._encode(clean_texts)
        return [
            Embeddings(
                values=vector,
                model_name=self.model_name,
                dimensions=int(vector.shape[0]),
                source_id=source_id,
                metadata=metadata,
            )
            for vector, source_id, metadata in zip(vectors, source_ids, metadata_items)
        ]

    def embed_chunks(self, chunks: list[TextChunk]) -> list[Embeddings]:
        return self.embed_texts(
            [chunk.text for chunk in chunks],
            source_ids=[chunk.id for chunk in chunks],
            metadata_items=[
                {
                    **chunk.metadata,
                    "chunk_id": chunk.id,
                    "document_id": chunk.document_id,
                    "page_numbers": chunk.page_numbers,
                }
                for chunk in chunks
            ],
        )

    def embed_text_vector(self, text: str) -> list[float]:
        return self.embed_text(text).values

    def embed_chunk_vectors(self, chunks: list[TextChunk]) -> list[list[float]]:
        return [embedding.values for embedding in self.embed_chunks(chunks)]

    def _encode(self, texts: list[str]) -> np.ndarray:
        vectors = self._get_model().encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False,
        )
        vectors = np.asarray(vectors, dtype=np.float32)

        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)

        if vectors.ndim != 2:
            raise ValueError("SentenceTransformer returned an invalid embedding shape.")

        return vectors

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ModuleNotFoundError as exc:
                raise RuntimeError(
                    "sentence-transformers is required to generate embeddings. "
                    "Install backend requirements first."
                ) from exc

            self._model = SentenceTransformer(self.model_name)

        return self._model
