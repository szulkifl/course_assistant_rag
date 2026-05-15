from app.models import AnswerResponse, SourceReference
from app.rag_pipieline.models import VectorSearchResult


class AnswerGenerator:
    """Generates a final answer from a user question and retrieved context."""

    def generate(
        self,
        question: str,
        context_chunks: list[VectorSearchResult],
    ) -> AnswerResponse:
        if not context_chunks:
            return AnswerResponse(
                answer=(
                    "I do not have indexed course material to answer that yet. "
                    "Once documents are loaded and embedded, this endpoint will "
                    "return grounded answers with sources."
                ),
                sources=[],
            )

        sources = [
            SourceReference(
                title=result.chunk.metadata.get("title", result.chunk.document_id),
                location=result.chunk.metadata.get("location"),
                score=result.score,
            )
            for result in context_chunks
        ]
        return AnswerResponse(
            answer=f"Placeholder answer for: {question}",
            sources=sources,
        )
