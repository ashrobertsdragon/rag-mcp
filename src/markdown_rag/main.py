"""A RAG (Retrieval Augmented Generation) system for markdown files."""

import logging
import sys
from pathlib import Path

from langchain_postgres import PGVector
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from markdown_rag.config import Env, get_cli_args, get_env
from markdown_rag.database import ensure_database_exists
from markdown_rag.initializers import initialize_embeddings
from markdown_rag.mcp import run_mcp
from markdown_rag.models import Command, EmbeddingEngine, VectorStoreType
from markdown_rag.rag import MarkdownRAG
from markdown_rag.vector_stores.base import VectorStoreAdapter
from markdown_rag.vector_stores.chroma import ChromaAdapter
from markdown_rag.vector_stores.milvus import MilvusAdapter
from markdown_rag.vector_stores.mongodb import MongoDBAdapter
from markdown_rag.vector_stores.pinecone import PineconeAdapter
from markdown_rag.vector_stores.postgres import PostgresAdapter
from markdown_rag.vector_stores.qdrant import QdrantAdapter

logger = logging.getLogger("MarkdownRAG")


def start_store(
    directory: Path, settings: Env, embedding_engine: EmbeddingEngine
) -> MarkdownRAG:
    """Initialize the RAG system with a directory of markdown files."""
    logger.debug("Initializing embeddings model connection")
    embeddings = initialize_embeddings(embedding_engine, settings)

    adapter: VectorStoreAdapter
    match settings.VECTOR_STORE:
        case VectorStoreType.PGVECTOR:
            try:
                from langchain_postgres import PGVector
            except ImportError:
                logger.error(
                    "Postgres support is not installed. "
                    "Please install with 'uv add markdown-rag --optional postgres'"
                )
                sys.exit(1)

            ensure_database_exists(settings)
            logger.debug("Initializing PGVector store")
            pg_store = PGVector(
                embeddings=embeddings,
                collection_name=directory.name,
                connection=settings.postgres_connection,
                logger=logger,
            )

            logger.debug("Creating database session factory")
            engine = create_engine(settings.postgres_connection)
            session_factory = sessionmaker(bind=engine)
            adapter = PostgresAdapter(pg_store, session_factory)

        case VectorStoreType.QDRANT:
            try:
                from langchain_qdrant import Qdrant
                from qdrant_client import QdrantClient
            except ImportError:
                logger.error(
                    "Qdrant support is not installed. "
                    "Please install with 'uv add markdown-rag --optional qdrant'"
                )
                sys.exit(1)

            logger.debug("Initializing Qdrant store")
            client = QdrantClient(
                url=settings.QDRANT_URL,
                api_key=(
                    settings.QDRANT_API_KEY.get_secret_value()
                    if settings.QDRANT_API_KEY
                    else None
                ),
                location=settings.QDRANT_LOCATION,
                path=settings.QDRANT_PATH,
            )
            qdrant_store = Qdrant(
                client=client,
                collection_name=directory.name,
                embeddings=embeddings,
            )
            adapter = QdrantAdapter(qdrant_store, directory.name)

        case VectorStoreType.CHROMA:
            try:
                from langchain_chroma import Chroma
            except ImportError:
                logger.error(
                    "Chroma support is not installed. "
                    "Please install with 'uv add markdown-rag --optional chroma'"
                )
                sys.exit(1)

            logger.debug("Initializing Chroma store")
            chroma_store = Chroma(
                collection_name=directory.name,
                embedding_function=embeddings,
                persist_directory=settings.CHROMA_PATH,
            )
            adapter = ChromaAdapter(chroma_store)

        case VectorStoreType.MILVUS:
            try:
                from langchain_milvus import Milvus
            except ImportError:
                logger.error(
                    "Milvus support is not installed. "
                    "Please install with 'uv add markdown-rag --optional milvus'"
                )
                sys.exit(1)

            logger.debug("Initializing Milvus store")
            milvus_store = Milvus(
                embedding_function=embeddings,
                collection_name=directory.name,
                connection_args={
                    "uri": settings.MILVUS_URI,
                    "user": settings.MILVUS_USER,
                    "password": (
                        settings.MILVUS_PASSWORD.get_secret_value()
                        if settings.MILVUS_PASSWORD
                        else None
                    ),
                    "token": (
                        settings.MILVUS_TOKEN.get_secret_value()
                        if settings.MILVUS_TOKEN
                        else None
                    ),
                    "db_name": settings.MILVUS_DB_NAME,
                },
                auto_id=True,
            )
            adapter = MilvusAdapter(milvus_store)

        case VectorStoreType.PINECONE:
            try:
                from langchain_pinecone import PineconeVectorStore
            except ImportError:
                logger.error(
                    "Pinecone support is not installed. "
                    "Please install with 'uv add markdown-rag --optional pinecone'"
                )
                sys.exit(1)

            if not settings.PINECONE_API_KEY:
                raise ValueError("PINECONE_API_KEY is required for Pinecone")

            logger.debug("Initializing Pinecone store")
            pinecone_store = PineconeVectorStore(
                index_name=settings.PINECONE_INDEX_NAME or directory.name,
                embedding=embeddings,
                pinecone_api_key=settings.PINECONE_API_KEY.get_secret_value(),
            )
            adapter = PineconeAdapter(pinecone_store)

        case VectorStoreType.MONGODB:
            try:
                from langchain_mongodb import MongoDBAtlasVectorSearch
                from pymongo import MongoClient
            except ImportError:
                logger.error(
                    "MongoDB support is not installed. "
                    "Please install with 'uv add markdown-rag --optional mongodb'"
                )
                sys.exit(1)

            if not settings.MONGODB_URI:
                raise ValueError("MONGODB_URI is required for MongoDB")

            logger.debug("Initializing MongoDB store")
            mongo_client: MongoClient = MongoClient(settings.MONGODB_URI)
            collection = mongo_client[settings.MONGODB_DB_NAME][
                settings.MONGODB_COLLECTION_NAME
            ]
            mongo_store = MongoDBAtlasVectorSearch(
                collection=collection,
                embedding=embeddings,
                index_name=directory.name,
            )
            adapter = MongoDBAdapter(mongo_store)

        case _:
            raise ValueError(f"Unsupported vector store: {settings.VECTOR_STORE}")

    logger.debug("Initializing RAG system")
    return MarkdownRAG(
        directory,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.CHUNK_OVERLAP,
        vector_store=adapter,
    )


def main() -> None:
    """Entry point for the RAG system."""
    args = get_cli_args()
    env_class = get_env(args.engine)
    settings = (
        env_class(_env_file=args.env_file) if args.env_file else env_class()  # type: ignore[call-arg]
    )

    logging.basicConfig(level=args.level.value)
    logger.debug(f"Log level set to {logger.getEffectiveLevel()}")
    logger.debug(f"Starting RAG system in {args.command} mode")

    try:
        rag = start_store(args.directory, settings, args.engine)
    except Exception as e:
        logger.exception(
            f"Failed to start store: ({e.__class__.__name__}) {e}"
        )
        sys.exit(1)

    try:
        match args.command:
            case Command.MCP:
                logger.debug("Starting MCP server")
                run_mcp(rag, settings.DISABLED_TOOLS)
            case Command.INGEST:
                logger.debug("Ingesting files")
                rag.ingest()
            case Command.LIST:
                logger.debug("Listing documents")
                documents = rag.list_documents()
                logger.debug("Documents:")
                print("Documents:")
                for doc in documents:
                    logger.debug(doc)
                    print(doc)
            case Command.DELETE:
                if not args.filename:
                    raise ValueError("Filename is required for delete command")
                logger.debug("Deleting document")
                rag.delete_document(args.filename)
            case Command.UPDATE:
                if not args.filename:
                    raise ValueError("Filename is required for update command")
                logger.debug("Updating document")
                rag.refresh_document(args.filename)
            case _:
                logger.error(f"Unknown command {args.command}")
                sys.exit(1)
    except Exception as e:
        logger.exception(f"Failed to run command: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
