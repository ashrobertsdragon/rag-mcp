"""Postgres vector store adapter."""

import logging
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from markdown_rag.vector_stores.base import VectorStoreAdapter

if TYPE_CHECKING:
    from langchain_core.documents import Document
    from langchain_postgres import PGVector
    from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)


class PostgresAdapter(VectorStoreAdapter):
    """Adapter for PGVector (PostgreSQL)."""

    def __init__(
        self,
        vector_store: "PGVector",
        session_factory: Callable[[], "Session"],
    ):
        """Initialize the adapter."""
        self.vector_store = vector_store
        self._session_factory = session_factory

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
        from sqlalchemy import select

        with self._session_factory() as session:
            collection = self.vector_store.get_collection(session)
            stmt = (
                select(
                    self.vector_store.EmbeddingStore.cmetadata[
                        "filename"
                    ].astext
                )
                .filter(
                    self.vector_store.EmbeddingStore.collection_id
                    == collection.uuid
                )
                .distinct()
            )
            result = session.execute(stmt).all()
            return sorted([row[0] for row in result if row[0]])

    def delete_filename(self, filename: str) -> bool:
        """Delete all documents associated with a filename."""
        from sqlalchemy import delete

        with self._session_factory() as session:
            collection = self.vector_store.get_collection(session)
            stmt = (
                delete(self.vector_store.EmbeddingStore)
                .filter(
                    self.vector_store.EmbeddingStore.collection_id
                    == collection.uuid
                )
                .filter(
                    self.vector_store.EmbeddingStore.cmetadata[
                        "filename"
                    ].astext
                    == filename
                )
                .returning(self.vector_store.EmbeddingStore.id)
            )
            result = session.execute(stmt).scalars().all()
            session.commit()
            return len(result) > 0

    def exists(self, metadata: dict[str, str]) -> bool:
        """Check if documents with given metadata exist."""
        from sqlalchemy import select

        with self._session_factory() as session:
            collection = self.vector_store.get_collection(session)
            filter_by = [
                self.vector_store.EmbeddingStore.collection_id
                == collection.uuid
            ]

            stmt = (
                select(self.vector_store.EmbeddingStore.id)
                .where(
                    self.vector_store.EmbeddingStore.cmetadata.contains(
                        metadata
                    )
                )
                .filter(*filter_by)
                .limit(1)
            )

            result = session.execute(stmt).first()
            return result is not None
