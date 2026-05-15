from typing import Any

from app.rag_pipieline.models import Embeddings


def embedding_id(embedding: Embeddings) -> str:
    if not embedding.source_id:
        raise ValueError("Embedding source_id is required for vector database storage.")
    return embedding.source_id


def embedding_metadata(embedding: Embeddings) -> dict[str, Any]:
    return {
        **embedding.metadata,
        "source_id": embedding_id(embedding),
        "model_name": embedding.model_name,
        "dimensions": embedding.dimensions,
    }
