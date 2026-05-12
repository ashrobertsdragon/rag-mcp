"""Pinecone vector store adapter."""

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

from markdown_rag.vector_stores.base import VectorStoreAdapter

if TYPE_CHECKING:
    from langchain_core.documents import Document
    from langchain_pinecone import PineconeVectorStore

logger = logging.getLogger(__name__)


class PineconeAdapter(VectorStoreAdapter):
    """Adapter for Pinecone."""

    def __init__(self, vector_store: "PineconeVectorStore"):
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
        # Pinecone doesn't have a direct "list all metadata values"
        # We have to fetch all and distinct them locally or use a dedicated index.
        # For simplicity in this context, we'll use a similarity search with a broad filter if possible,
        # but standard Pinecone requires a query vector.
        # A common workaround is to use a zero vector for a broad search.
        # Note: This might be slow for very large datasets.
        
        # Access the raw index client
        index = self.vector_store.get_pinecone_index()
        
        # We can't easily list all without a query in standard Pinecone.
        # Using a workaround: list all by prefix if possible, or query with zero vector.
        # Here we'll just try to fetch a large sample.
        
        results = index.query(
            vector=[0] * 1536, # Dummy vector size
            top_k=10000,
            include_metadata=True
        )
        
        filenames = set()
        for match in results.get("matches", []):
            if metadata := match.get("metadata"):
                if filename := metadata.get("filename"):
                    filenames.add(filename)
        
        return sorted(list(filenames))

    def delete_filename(self, filename: str) -> bool:
        """Delete all documents associated with a filename."""
        self.vector_store.delete(filter={"filename": filename})
        return True

    def exists(self, metadata: dict[str, str]) -> bool:
        """Check if documents with given metadata exist."""
        # Use similarity search with filter to check existence
        docs = self.vector_store.similarity_search(
            "dummy", k=1, filter=metadata
        )
        return len(docs) > 0
