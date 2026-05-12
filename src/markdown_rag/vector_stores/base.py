"""Base vector store adapter interface."""

from collections.abc import Sequence
from typing import Protocol

from langchain_core.documents import Document


class VectorStoreAdapter(Protocol):
    """Interface for vector store operations."""

    def add_texts(
        self, texts: Sequence[str], metadatas: list[dict] | None = None
    ) -> list[str]:
        """Add texts to the vector store."""
        ...

    def similarity_search(
        self, query: str, k: int = 4
    ) -> list[Document]:
        """Search for similar documents."""
        ...

    def list_filenames(self) -> list[str]:
        """List all unique filenames in the vector store."""
        ...

    def delete_filename(self, filename: str) -> bool:
        """Delete all documents associated with a filename."""
        ...

    def exists(self, metadata: dict[str, str]) -> bool:
        """Check if documents with given metadata exist."""
        ...
