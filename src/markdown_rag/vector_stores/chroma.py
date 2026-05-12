"""Chroma vector store adapter."""

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

from markdown_rag.vector_stores.base import VectorStoreAdapter

if TYPE_CHECKING:
    from langchain_chroma import Chroma
    from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class ChromaAdapter(VectorStoreAdapter):
    """Adapter for Chroma."""

    def __init__(self, vector_store: "Chroma"):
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
        results = self.vector_store.get(include=["metadatas"])
        metadatas = results.get("metadatas")
        if not metadatas:
            return []
        
        filenames = {m.get("filename") for m in metadatas if m.get("filename")}
        return sorted(list(filenames))

    def delete_filename(self, filename: str) -> bool:
        """Delete all documents associated with a filename."""
        # Find IDs for the filename
        results = self.vector_store.get(
            where={"filename": filename}, include=[]
        )
        ids = results.get("ids")
        if ids:
            self.vector_store.delete(ids=ids)
            return True
        return False

    def exists(self, metadata: dict[str, str]) -> bool:
        """Check if documents with given metadata exist."""
        results = self.vector_store.get(
            where=metadata, limit=1, include=[]
        )
        return len(results.get("ids", [])) > 0
