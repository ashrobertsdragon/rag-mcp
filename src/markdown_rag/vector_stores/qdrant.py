"""Qdrant vector store adapter."""

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

from markdown_rag.vector_stores.base import VectorStoreAdapter

if TYPE_CHECKING:
    from langchain_core.documents import Document
    from langchain_qdrant import Qdrant

logger = logging.getLogger(__name__)


class QdrantAdapter(VectorStoreAdapter):
    """Adapter for Qdrant."""

    def __init__(
        self,
        vector_store: "Qdrant",
        collection_name: str,
    ):
        """Initialize the adapter."""
        self.vector_store = vector_store
        self.collection_name = collection_name

    def add_texts(
        self, texts: Sequence[str], metadatas: list[dict] | None = None
    ) -> list[str]:
        """Add texts to the vector store."""
        return self.vector_store.add_texts(texts, metadatas=metadatas)

    def similarity_search(
        self, query: str, k: int = 4
    ) -> list["Document"]:
        """Search for similar documents."""
        return self.vector_store.similarity_search(query, k=k)

    def list_filenames(self) -> list[str]:
        """List all unique filenames in the vector store."""
        filenames = set()
        next_page_offset = None
        while True:
            results, next_page_offset = self.vector_store.client.scroll(
                collection_name=self.collection_name,
                with_payload=["metadata.filename"],
                limit=100,
                offset=next_page_offset,
            )
            for point in results:
                payload = point.payload or {}
                metadata = payload.get("metadata", {})
                if filename := metadata.get("filename"):
                    filenames.add(filename)
            if next_page_offset is None:
                break
        return sorted(list(filenames))

    def delete_filename(self, filename: str) -> bool:
        """Delete all documents associated with a filename."""
        from qdrant_client import models

        self.vector_store.client.delete(
            collection_name=self.collection_name,
            points_selector=models.Filter(
                must=[
                    models.FieldCondition(
                        key="metadata.filename",
                        match=models.MatchValue(value=filename),
                    )
                ]
            ),
        )
        return True

    def exists(self, metadata: dict[str, str]) -> bool:
        """Check if documents with given metadata exist."""
        from qdrant_client import models

        conditions = [
            models.FieldCondition(
                key=f"metadata.{key}",
                match=models.MatchValue(value=value),
            )
            for key, value in metadata.items()
        ]
        
        results, _ = self.vector_store.client.scroll(
            collection_name=self.collection_name,
            scroll_filter=models.Filter(must=conditions),
            limit=1,
        )
        return len(results) > 0
