"""Chroma Cloud adapter.

Chroma exposes the same collection API for local and managed Chroma Cloud
databases. For Cloud, the Python SDK creates a client with
`chromadb.CloudClient(...)`, using an API key plus tenant/database identifiers.
The dashboard can also provide environment variables for those values, and the
client can be constructed with no arguments when the environment is complete.

This adapter assumes embeddings are already computed by our embedder. It writes
those vectors directly into a Chroma collection with `.add`, `.upsert`, `.get`,
and `.delete`. Chroma accepts arbitrary string ids, so we use the embedding
`source_id` directly as the record id and store model/source metadata alongside
the vector.
"""

from typing import Any

from app.rag_pipieline.db.base import embedding_id, embedding_metadata
from app.rag_pipieline.models import Embeddings


class ChromaCloudDatabase:
    def __init__(
        self,
        collection_name: str,
        api_key: str | None = None,
        tenant: str | None = None,
        database: str | None = None,
        cloud_host: str | None = None,
        cloud_port: int = 443,
    ) -> None:
        self.collection_name = collection_name
        self.api_key = api_key
        self.tenant = tenant
        self.database = database
        self.cloud_host = cloud_host
        self.cloud_port = cloud_port
        self._client: Any | None = None
        self._collection: Any | None = None

    def add(self, embedding: Embeddings) -> Any:
        return self._collection_handle().add(
            ids=[embedding_id(embedding)],
            embeddings=[embedding.values],
            metadatas=[embedding_metadata(embedding)],
        )

    def get(self, embedding: Embeddings) -> Any:
        return self._collection_handle().get(
            ids=[embedding_id(embedding)],
            include=["embeddings", "metadatas"],
        )

    def upsert(self, embedding: Embeddings) -> Any:
        return self._collection_handle().upsert(
            ids=[embedding_id(embedding)],
            embeddings=[embedding.values],
            metadatas=[embedding_metadata(embedding)],
        )

    def delete(self, embedding: Embeddings) -> Any:
        return self._collection_handle().delete(ids=[embedding_id(embedding)])

    # TODO: Define the query contract after answer.py settles how retrieval
    # requests and ranked context results should move through the RAG pipeline.
    def query(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("Vector query contract is not finalized yet.")

    def _collection_handle(self) -> Any:
        if self._collection is None:
            self._collection = self._client_handle().get_or_create_collection(
                name=self.collection_name
            )
        return self._collection

    def _client_handle(self) -> Any:
        if self._client is None:
            import chromadb

            kwargs: dict[str, Any] = {}
            if self.api_key is not None:
                kwargs["api_key"] = self.api_key
            if self.tenant is not None:
                kwargs["tenant"] = self.tenant
            if self.database is not None:
                kwargs["database"] = self.database
            if self.cloud_host is not None:
                kwargs["cloud_host"] = self.cloud_host
                kwargs["cloud_port"] = self.cloud_port

            self._client = chromadb.CloudClient(**kwargs)

        return self._client
