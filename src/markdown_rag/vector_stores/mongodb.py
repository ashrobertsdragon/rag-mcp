"""MongoDB vector store adapter."""

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

from markdown_rag.vector_stores.base import VectorStoreAdapter

if TYPE_CHECKING:
    from langchain_core.documents import Document
    from langchain_mongodb import MongoDBAtlasVectorSearch

logger = logging.getLogger(__name__)


class MongoDBAdapter(VectorStoreAdapter):
    """Adapter for MongoDB."""

    def __init__(self, vector_store: "MongoDBAtlasVectorSearch"):
        """Initialize the adapter."""
        self.vector_store = vector_store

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
        # Use the raw collection client to get distinct filenames
        collection = self.vector_store.collection
        filenames = collection.distinct("metadata.filename")
        return sorted([f for f in filenames if f])

    def delete_filename(self, filename: str) -> bool:
        """Delete all documents associated with a filename."""
        collection = self.vector_store.collection
        collection.delete_many({"metadata.filename": filename})
        return True

    def exists(self, metadata: dict[str, str]) -> bool:
        """Check if documents with given metadata exist."""
        collection = self.vector_store.collection
        # MongoDB metadata is nested under 'metadata' key in LangChain implementation
        query = {f"metadata.{k}": v for k, v in metadata.items()}
        result = collection.find_one(query)
        return result is not None
