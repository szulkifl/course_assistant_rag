"""Qdrant Cloud adapter.

Qdrant Cloud exposes hosted clusters over HTTP/gRPC. The Python client connects
with `QdrantClient(url=..., api_key=...)`, and a collection must already exist
with vector parameters matching the embedding size. Qdrant's point model stores
an id, a vector, and an optional payload. Point updates are idempotent when
using upsert, which fits RAG ingestion workflows where the same chunk may be
reindexed.

Qdrant point ids are unsigned integers or UUIDs. Like the Weaviate adapter, this
class derives a stable UUIDv5 from our embedding `source_id` and stores the
original source id in payload metadata. The vector values are passed directly;
we are not using Qdrant Cloud Inference here because the embedding class already
uses sentence-transformers locally.
"""

from typing import Any
from uuid import NAMESPACE_URL, uuid5

from app.rag_pipieline.db.base import embedding_id, embedding_metadata
from app.rag_pipieline.models import Embeddings


class QdrantDatabase:
    def __init__(
        self,
        url: str,
        api_key: str,
        collection_name: str,
        wait: bool = True,
    ) -> None:
        self.url = url
        self.api_key = api_key
        self.collection_name = collection_name
        self.wait = wait
        self._client: Any | None = None

    def add(self, embedding: Embeddings) -> Any:
        return self.upsert(embedding)

    def get(self, embedding: Embeddings) -> Any:
        return self._client_handle().retrieve(
            collection_name=self.collection_name,
            ids=[self._point_id_for(embedding)],
            with_vectors=True,
            with_payload=True,
        )

    def upsert(self, embedding: Embeddings) -> Any:
        from qdrant_client import models

        return self._client_handle().upsert(
            collection_name=self.collection_name,
            points=[
                models.PointStruct(
                    id=self._point_id_for(embedding),
                    vector=embedding.values,
                    payload=embedding_metadata(embedding),
                )
            ],
            wait=self.wait,
        )

    def delete(self, embedding: Embeddings) -> Any:
        from qdrant_client import models

        return self._client_handle().delete(
            collection_name=self.collection_name,
            points_selector=models.PointIdsList(points=[self._point_id_for(embedding)]),
            wait=self.wait,
        )

    # TODO: Define the query contract after answer.py settles how retrieval
    # requests and ranked context results should move through the RAG pipeline.
    def query(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("Vector query contract is not finalized yet.")

    def _client_handle(self) -> Any:
        if self._client is None:
            from qdrant_client import QdrantClient

            self._client = QdrantClient(url=self.url, api_key=self.api_key)

        return self._client

    def _point_id_for(self, embedding: Embeddings) -> str:
        return str(uuid5(NAMESPACE_URL, embedding_id(embedding)))
