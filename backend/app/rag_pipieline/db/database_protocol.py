from typing import Any, Protocol

from app.rag_pipieline.models import Embeddings


class DatabaseProtocol(Protocol):
    """Common adapter interface for vector database providers."""

    def add(self, embedding: Embeddings) -> Any:
        ...

    def get(self, embedding: Embeddings) -> Any:
        ...

    def upsert(self, embedding: Embeddings) -> Any:
        ...

    def delete(self, embedding: Embeddings) -> Any:
        ...

    # TODO: Define the query contract after answer.py settles how retrieval
    # requests and ranked context results should move through the RAG pipeline.
    def query(self, *args: Any, **kwargs: Any) -> Any:
        ...
