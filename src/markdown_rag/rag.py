"""Core RAG system logic."""

import logging
from collections.abc import Callable, Generator
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from markdown_rag.models import RagResponse
from markdown_rag.vector_stores.base import VectorStoreAdapter

logger = logging.getLogger(__name__)


class MarkdownRAG:
    """A RAG (Retrieval Augmented Generation) system for markdown files."""

    def __init__(
        self,
        directory: Path,
        *,
        chunk_size: int = 2000,
        chunk_overlap: int = 50,
        vector_store: VectorStoreAdapter,
    ):
        """Initialize the RAG system with a directory of markdown files."""
        self.vector_store = vector_store
        self.directory = directory
        logger.debug("Initializing markdown splitter")
        self._md_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("##", "Header 2"),
                ("###", "Header 3"),
                ("####", "Header 4"),
                ("#####", "Header 5"),
            ],
            strip_headers=False,
        )
        logger.debug("Initializing recursive text splitter")
        self._recursive_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )

    def _iterate_paths(
        self, directory: Path
    ) -> Generator[tuple[str, Path], None, None]:
        for pth in directory.iterdir():
            if pth.is_dir():
                yield from self._iterate_paths(pth)
            elif pth.suffix == ".md":
                yield pth.read_text("utf-8"), pth

    def _split_text(self, file: str) -> list[Document]:
        md_docs = self._md_splitter.split_text(file)
        logger.debug(f"Split file into {len(md_docs)} segments")
        docs = self._recursive_splitter.split_documents(md_docs)
        logger.debug(f"Split file into {len(docs)} documents")
        return docs

    def _document_exists(self, metadata: dict[str, str]) -> bool:
        """Check if documents with given metadata exist in vector store."""
        return self.vector_store.exists(metadata)

    def _add_document(self, filepath: Path, text: str) -> None:
        """Add a single document to the vector store."""
        filename = str(filepath.relative_to(self.directory))

        if self._document_exists({"filename": filename}):
            logger.info(f"Skipping {filename} (already in vector store)")
            return

        logger.info(f"Ingesting {filename}")
        docs: list[Document] = self._split_text(text)
        texts: list[str] = []
        metadatas: list[dict[str, str]] = []
        for doc in docs:
            texts.append(doc.page_content)
            metadatas.append({**doc.metadata, "filename": filename})

        self.vector_store.add_texts(texts, metadatas=metadatas)

    def ingest(self) -> None:
        """Add documents to the vector store."""
        logger.info(f"Ingesting files from {self.directory}")
        for file, pth in self._iterate_paths(self.directory):
            self._add_document(pth, file)

    def query(self, query: str, num_results: int = 4) -> list[RagResponse]:
        """Retrieve information to help answer a query."""
        docs = self.vector_store.similarity_search(query, k=num_results)
        return [
            RagResponse(
                source=doc.metadata["filename"], content=doc.page_content
            )
            for doc in docs
        ]

    def list_documents(self) -> list[str]:
        """List all documents in the vector store."""
        return self.vector_store.list_filenames()

    def refresh_document(self, filename: str) -> None:
        """Refresh a document in the vector store."""
        file_path = self.directory / filename
        if not file_path.exists():
            raise FileNotFoundError(
                f"File {filename} not found in {self.directory}"
            )

        self.delete_document(filename)
        logger.info(f"Re-ingesting {filename}")
        text = file_path.read_text(encoding="utf-8")
        self._add_document(file_path, text)

    def delete_document(self, filename: str) -> bool:
        """Delete a document from the vector store."""
        return self.vector_store.delete_filename(filename)
