"""Pinecone adapter.

Pinecone's current Python SDK is the `pinecone` package. A client is created
with `Pinecone(api_key=...)`, then data operations happen through an index
handle. Pinecone can target an index either by name or by the unique host for a
serverless index. The hosted/free-tier path still requires an API key and an
existing index configured with the same dimension as our embedding model
(`all-MiniLM-L6-v2` produces 384-dimensional vectors).

This adapter stores one Embeddings object as one Pinecone vector. Pinecone ids
are strings, so the embedding `source_id` is used as the vector id. Metadata is
stored with the vector so retrieval can later reconstruct chunk/document context.
"""

from typing import Any

from app.rag_pipieline.db.base import embedding_id, embedding_metadata
from app.rag_pipieline.models import Embeddings


class PineconeDatabase:
    def __init__(
        self,
        api_key: str,
        index_name: str | None = None,
        index_host: str | None = None,
        namespace: str | None = None,
    ) -> None:
        if not index_name and not index_host:
            raise ValueError("Either index_name or index_host is required.")

        self.api_key = api_key
        self.index_name = index_name
        self.index_host = index_host
        self.namespace = namespace
        self._client: Any | None = None
        self._index: Any | None = None

    def add(self, embedding: Embeddings) -> Any:
        return self.upsert(embedding)

    def get(self, embedding: Embeddings) -> Any:
        return self._index_handle().fetch(
            ids=[embedding_id(embedding)],
            namespace=self.namespace,
        )

    def upsert(self, embedding: Embeddings) -> Any:
        return self._index_handle().upsert(
            vectors=[
                (
                    embedding_id(embedding),
                    embedding.values,
                    embedding_metadata(embedding),
                )
            ],
            namespace=self.namespace,
        )

    def delete(self, embedding: Embeddings) -> Any:
        return self._index_handle().delete(
            ids=[embedding_id(embedding)],
            namespace=self.namespace,
        )

    # TODO: Define the query contract after answer.py settles how retrieval
    # requests and ranked context results should move through the RAG pipeline.
    def query(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("Vector query contract is not finalized yet.")

    def _index_handle(self) -> Any:
        if self._index is None:
            client = self._client_handle()
            if self.index_host:
                self._index = client.Index(host=self.index_host)
            else:
                self._index = client.Index(name=self.index_name)

        return self._index

    def _client_handle(self) -> Any:
        if self._client is None:
            from pinecone import Pinecone

            self._client = Pinecone(api_key=self.api_key)

        return self._client


class PineconeFullyDatabase(PineconeDatabase):
    """Compatibility name for the requested Pinecone adapter."""
