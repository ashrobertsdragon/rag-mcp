"""Milvus vector store adapter."""

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

from markdown_rag.vector_stores.base import VectorStoreAdapter

if TYPE_CHECKING:
    from langchain_core.documents import Document
    from langchain_milvus import Milvus

logger = logging.getLogger(__name__)


class MilvusAdapter(VectorStoreAdapter):
    """Adapter for Milvus."""

    def __init__(self, vector_store: "Milvus"):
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
        # Use Milvus client to query unique filenames
        res = self.vector_store.col.query(
            expr="filename != ''",
            output_fields=["filename"]
        )
        filenames = {row.get("filename") for row in res if row.get("filename")}
        return sorted(list(filenames))

    def delete_filename(self, filename: str) -> bool:
        """Delete all documents associated with a filename."""
        self.vector_store.col.delete(expr=f"filename == '{filename}'")
        return True

    def exists(self, metadata: dict[str, str]) -> bool:
        """Check if documents with given metadata exist."""
        expr = " and ".join([f"{k} == '{v}'" for k, v in metadata.items()])
        res = self.vector_store.col.query(
            expr=expr,
            limit=1,
            output_fields=["pk"]
        )
        return len(res) > 0
