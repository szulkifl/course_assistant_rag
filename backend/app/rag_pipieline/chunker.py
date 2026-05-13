from dataclasses import dataclass, field

from app.rag_pipieline.loader import CourseDocument


@dataclass(frozen=True)
class TextChunk:
    """A retrievable section of a source document."""

    id: str
    document_id: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)


class TextChunker:
    """Splits documents into retrieval-sized chunks."""

    def __init__(self, chunk_size: int = 800, overlap: int = 120) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, documents: list[CourseDocument]) -> list[TextChunk]:
        raise NotImplementedError("Text chunking is not implemented yet.")
