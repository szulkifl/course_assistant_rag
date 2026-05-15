from typing import Any

from app.rag_pipieline.models import CourseDocument, Page, TextChunk


class TextChunker:
    """Splits documents into retrieval-sized chunks."""

    def __init__(self, chunk_size: int = 800, overlap: int = 120) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero.")

        if overlap < 0:
            raise ValueError("overlap cannot be negative.")

        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size.")

        self.chunk_size = chunk_size
        self.overlap = overlap
        self._splitter: Any | None = None

    def chunk(self, documents: list[CourseDocument]) -> list[TextChunk]:
        chunks: list[TextChunk] = []
        for document in documents:
            chunks.extend(self.chunk_document(document))
        return chunks

    def chunk_document(self, document: CourseDocument) -> list[TextChunk]:
        chunks: list[TextChunk] = []
        for page in document.pages:
            chunks.extend(self._chunk_page(document, page))
        return chunks

    def _chunk_page(self, document: CourseDocument, page: Page) -> list[TextChunk]:
        page_chunks = self._get_splitter().split_text(page.text)
        chunks: list[TextChunk] = []

        for chunk_index, chunk_text in enumerate(page_chunks, start=1):
            text = chunk_text.strip()
            if not text:
                continue

            chunks.append(
                TextChunk(
                    id=f"{document.id}:p{page.page_number}:c{chunk_index}",
                    document_id=document.id,
                    text=text,
                    page_numbers=[page.page_number],
                    metadata={
                        **document.metadata,
                        **page.metadata,
                        "title": document.title,
                        "location": f"page {page.page_number}",
                        "page_number": page.page_number,
                        "chunk_index": chunk_index,
                    },
                )
            )

        return chunks

    def _get_splitter(self) -> Any:
        if self._splitter is None:
            try:
                from langchain_text_splitters import RecursiveCharacterTextSplitter
            except ModuleNotFoundError as exc:
                raise RuntimeError(
                    "langchain-text-splitters is required to chunk documents. "
                    "Install backend requirements first."
                ) from exc

            self._splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.overlap,
            )

        return self._splitter
