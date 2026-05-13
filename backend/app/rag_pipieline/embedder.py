from app.rag_pipieline.chunker import TextChunk


class Embedder:
    """Turns text into embedding vectors for retrieval."""

    def embed_text(self, text: str) -> list[float]:
        raise NotImplementedError("Embedding generation is not implemented yet.")

    def embed_chunks(self, chunks: list[TextChunk]) -> list[list[float]]:
        return [self.embed_text(chunk.text) for chunk in chunks]
