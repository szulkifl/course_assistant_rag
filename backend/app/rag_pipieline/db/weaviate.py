"""Weaviate Cloud adapter.

Weaviate's v4 Python client connects to Weaviate Cloud through
`weaviate.connect_to_weaviate_cloud(...)`, using a cluster URL and an API key.
The managed cloud sandbox/free-tier style still requires you to create a
collection first. For locally generated embeddings, that collection should be
configured for self-provided vectors rather than a built-in vectorizer.

Weaviate object ids are UUIDs, while our chunk/source ids are human-readable
strings like `document:p1:c3`. This adapter derives a stable UUIDv5 from the
embedding `source_id` and also stores the original `source_id` in properties.
The actual vector is supplied explicitly on insert/update, so Weaviate does not
need to call an external embedding provider for these records.
"""

from typing import Any
from uuid import NAMESPACE_URL, uuid5

from app.rag_pipieline.db.base import embedding_id, embedding_metadata
from app.rag_pipieline.models import Embeddings


class WeaviateCloudDatabase:
    def __init__(
        self,
        cluster_url: str,
        api_key: str,
        collection_name: str,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.cluster_url = cluster_url
        self.api_key = api_key
        self.collection_name = collection_name
        self.headers = headers
        self._client: Any | None = None
        self._collection: Any | None = None

    def add(self, embedding: Embeddings) -> Any:
        return self._collection_handle().data.insert(
            properties=embedding_metadata(embedding),
            uuid=self._uuid_for(embedding),
            vector=embedding.values,
        )

    def get(self, embedding: Embeddings) -> Any:
        return self._collection_handle().query.fetch_object_by_id(
            self._uuid_for(embedding),
            include_vector=True,
        )

    def upsert(self, embedding: Embeddings) -> Any:
        existing = self.get(embedding)
        if existing is None:
            return self.add(embedding)

        return self._collection_handle().data.update(
            uuid=self._uuid_for(embedding),
            properties=embedding_metadata(embedding),
            vector=embedding.values,
        )

    def delete(self, embedding: Embeddings) -> Any:
        return self._collection_handle().data.delete_by_id(self._uuid_for(embedding))

    # TODO: Define the query contract after answer.py settles how retrieval
    # requests and ranked context results should move through the RAG pipeline.
    def query(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("Vector query contract is not finalized yet.")

    def close(self) -> None:
        if self._client is not None:
            self._client.close()

    def _collection_handle(self) -> Any:
        if self._collection is None:
            self._collection = self._client_handle().collections.use(
                self.collection_name
            )
        return self._collection

    def _client_handle(self) -> Any:
        if self._client is None:
            import weaviate
            from weaviate.classes.init import Auth

            self._client = weaviate.connect_to_weaviate_cloud(
                cluster_url=self.cluster_url,
                auth_credentials=Auth.api_key(self.api_key),
                headers=self.headers,
            )

        return self._client

    def _uuid_for(self, embedding: Embeddings) -> str:
        return str(uuid5(NAMESPACE_URL, embedding_id(embedding)))
