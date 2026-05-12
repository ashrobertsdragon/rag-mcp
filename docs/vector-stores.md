# Vector Stores

Markdown RAG supports multiple vector store backends to provide flexibility across different deployment environments and scale requirements.

## Supported Backends

The following vector stores are supported:

| Store | Configuration Name | Installation Extra | Description |
|-------|-------------------|-------------------|-------------|
| **PostgreSQL** | `pgvector` | `postgres` | Scalable storage using the `pgvector` extension. |
| **Qdrant** | `qdrant` | `qdrant` | High-performance vector database (managed or local). |
| **Chroma** | `chroma` | `chroma` | Lightweight, embedded open-source vector database. |
| **Milvus** | `milvus` | `milvus` | Cloud-native, high-scalability vector database. |
| **Pinecone** | `pinecone` | `pinecone` | Managed cloud vector database. |
| **MongoDB** | `mongodb` | `mongodb` | Atlas Vector Search integration. |

## Installation

To keep the core package lightweight, vector store dependencies are optional. Install the one you intend to use:

```bash
# Postgres
uv add markdown-rag --optional postgres

# Qdrant
uv add markdown-rag --optional qdrant

# Chroma
uv add markdown-rag --optional chroma

# Milvus
uv add markdown-rag --optional milvus

# Pinecone
uv add markdown-rag --optional pinecone

# MongoDB
uv add markdown-rag --optional mongodb
```

## Configuration

Select the vector store using the `VECTOR_STORE` environment variable:

```env
VECTOR_STORE=pgvector  # Default
```

### PostgreSQL (`pgvector`)

**Requirements:** PostgreSQL with the `pgvector` extension installed.

| Variable | Default | Description |
|----------|---------|-------------|
| `POSTGRES_USER` | `postgres` | Username |
| `POSTGRES_PASSWORD` | - | **Required** password |
| `POSTGRES_HOST` | `localhost` | Host |
| `POSTGRES_PORT` | `5432` | Port |
| `POSTGRES_DB` | `[engine]_embeddings` | Database name |

### Qdrant

| Variable | Default | Description |
|----------|---------|-------------|
| `QDRANT_URL` | - | Remote Qdrant server URL |
| `QDRANT_API_KEY` | - | API Key for Qdrant Cloud |
| `QDRANT_LOCATION` | - | Local path or `:memory:` |
| `QDRANT_PATH` | - | Persistence path for local storage |

### Chroma

| Variable | Default | Description |
|----------|---------|-------------|
| `CHROMA_PATH` | - | Directory to persist Chroma data |

### Milvus

| Variable | Default | Description |
|----------|---------|-------------|
| `MILVUS_URI` | `http://localhost:19530` | Milvus server URI |
| `MILVUS_USER` | - | Username |
| `MILVUS_PASSWORD` | - | Password |
| `MILVUS_TOKEN` | - | API Token |
| `MILVUS_DB_NAME` | `default` | Database name |

### Pinecone

| Variable | Default | Description |
|----------|---------|-------------|
| `PINECONE_API_KEY` | - | **Required** Pinecone API Key |
| `PINECONE_INDEX_NAME` | directory name | Index name (defaults to input directory name) |

### MongoDB Atlas

| Variable | Default | Description |
|----------|---------|-------------|
| `MONGODB_URI` | - | **Required** connection string |
| `MONGODB_DB_NAME` | `rag_db` | Database name |
| `MONGODB_COLLECTION_NAME` | `embeddings` | Collection name |

## Implementation Details

All vector stores are implemented via a common `VectorStoreAdapter` protocol. This ensures that the RAG logic remains consistent regardless of the backend.

The system handles:
- **Deduplication**: Metadata-based checks to prevent duplicate ingestion.
- **Lazy Loading**: Database drivers are only loaded when that specific store is selected.
- **Type Safety**: Pydantic validation for all connection parameters.
