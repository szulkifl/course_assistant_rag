from app.models import AnswerRequest, AnswerResponse
from app.rag_pipieline.answer import AnswerGenerator
from app.rag_pipieline.chunker import TextChunker
from app.rag_pipieline.embedder import Embedder
from app.rag_pipieline.loader import DocumentLoader
from app.rag_pipieline.vector import VectorStore


class RagService:
    """Coordinates the RAG pipeline for application use cases."""

    def __init__(
        self,
        loader: DocumentLoader,
        chunker: TextChunker,
        embedder: Embedder,
        vector_store: VectorStore,
        answer_generator: AnswerGenerator,
    ) -> None:
        self.loader = loader
        self.chunker = chunker
        self.embedder = embedder
        self.vector_store = vector_store
        self.answer_generator = answer_generator

    def answer_question(self, request: AnswerRequest) -> AnswerResponse:
        relevant_chunks = self.vector_store.search(
            query=request.question,
            course_id=request.course_id,
        )
        return self.answer_generator.generate(
            question=request.question,
            context_chunks=relevant_chunks,
        )


def get_rag_service() -> RagService:
    return RagService(
        loader=DocumentLoader(),
        chunker=TextChunker(),
        embedder=Embedder(),
        vector_store=VectorStore(),
        answer_generator=AnswerGenerator(),
    )
