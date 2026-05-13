from dataclasses import dataclass

from app.rag_pipieline.chunker import TextChunk


@dataclass(frozen=True)
class VectorSearchResult:
    chunk: TextChunk
    score: float


class VectorStore:
    """Stores and searches embedded course chunks."""

    def upsert(self, chunks: list[TextChunk], embeddings: list[list[float]]) -> None:
        raise NotImplementedError("Vector upsert is not implemented yet.")

    def search(
        self,
        query: str,
        course_id: str | None = None,
        limit: int = 5,
    ) -> list[VectorSearchResult]:
        return []
