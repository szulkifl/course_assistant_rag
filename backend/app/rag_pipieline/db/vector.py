from typing import Any

from app.rag_pipieline.db.database_protocol import DatabaseProtocol
from app.rag_pipieline.models import Embeddings, VectorSearchResult


class VectorStore:
    """Service-facing vector database gateway.

    This class is intentionally provider-agnostic. Application services talk to
    this object, and this object delegates actual persistence/search operations
    to whichever adapter implements DatabaseProtocol.
    """

    def __init__(self, database: DatabaseProtocol | None = None) -> None:
        self.database = database

    def add(self, embedding: Embeddings) -> Any:
        return self._database().add(embedding)

    def get(self, embedding: Embeddings) -> Any:
        return self._database().get(embedding)

    def upsert(self, embedding: Embeddings) -> Any:
        return self._database().upsert(embedding)

    def delete(self, embedding: Embeddings) -> Any:
        return self._database().delete(embedding)

    # TODO: Define the query contract after answer.py settles how retrieval
    # requests and ranked context results should move through the RAG pipeline.
    def query(self, *args: Any, **kwargs: Any) -> Any:
        return self._database().query(*args, **kwargs)

    def search(
        self,
        query: str,
        course_id: str | None = None,
        limit: int = 5,
    ) -> list[VectorSearchResult]:
        return []

    def _database(self) -> DatabaseProtocol:
        if self.database is None:
            raise RuntimeError("No vector database adapter has been configured.")
        return self.database
