# Markdown RAG Architecture

## System Overview

The Markdown RAG system is a Retrieval Augmented Generation (RAG) solution that ingests markdown files, stores them as embeddings in a pluggable vector database, and provides semantic search capabilities through an MCP (Model Context Protocol) server.

## Architecture Diagram

```mermaid
graph TB
    subgraph "Client Layer"
        CLI[CLI Arguments]
        MCP_Client[MCP Client]
    end

    subgraph "Application Layer"
        Main[Main Entry Point]
        RAG[MarkdownRAG Core]
        MCP_Server[FastMCP Server]
    end

    subgraph "Vector Store Layer"
        Adapter[VectorStoreAdapter Interface]
        PGAdapter[Postgres Adapter]
        QdrantAdapter[Qdrant Adapter]
        ChromaAdapter[Chroma Adapter]
        OtherAdapters[...]
    end

    subgraph "Processing Layer"
        MDSplitter[Markdown Header Splitter]
        RecSplitter[Recursive Text Splitter]
        RateLimitedEmbed[Rate Limited Embeddings]
    end

    subgraph "Rate Limiting"
        RateLimiter[Rate Limiter]
        TokenCounter[Token Counter]
        UsageTracker[Usage Tracker]
    end

    subgraph "External Services"
        Gemini[Google Gemini API]
        Ollama[Ollama Local API]
        DB[(Vector Database)]
    end

    CLI --> Main
    Main --> RAG
    Main --> MCP_Server
    MCP_Client --> MCP_Server
    MCP_Server --> RAG

    RAG --> MDSplitter
    MDSplitter --> RecSplitter
    RecSplitter --> RateLimitedEmbed
    RAG --> Adapter
    Adapter --> PGAdapter
    Adapter --> QdrantAdapter
    Adapter --> ChromaAdapter
    Adapter --> OtherAdapters
    PGAdapter --> DB
    QdrantAdapter --> DB
    ChromaAdapter --> DB

    RateLimitedEmbed --> RateLimiter
    RateLimitedEmbed --> Gemini
    RateLimitedEmbed --> Ollama
    RateLimiter --> TokenCounter
    RateLimiter --> UsageTracker
```

## Component Architecture

```mermaid
graph LR
    subgraph "Core Components"
        A[MarkdownRAG]
        B[RateLimitedEmbeddings]
        V[VectorStoreAdapter]
    end

    subgraph "Adapters"
        P[PostgresAdapter]
        Q[QdrantAdapter]
        C[ChromaAdapter]
        M[MilvusAdapter]
        Pi[PineconeAdapter]
        Mo[MongoDBAdapter]
    end

    A --> B
    A --> V
    V --> P
    V --> Q
    V --> C
    V --> M
    V --> Pi
    V --> Mo
```

## Data Flow

### Ingestion Flow

```mermaid
sequenceDiagram
    participant User
    participant CLI
    participant MarkdownRAG
    participant Splitters
    participant Adapter
    participant Gemini
    participant VectorDB

    User->>CLI: uv run markdown-rag /docs --command ingest
    CLI->>MarkdownRAG: ingest()

    loop For each markdown file
        MarkdownRAG->>Adapter: Check if exists (metadata)
        Adapter->>VectorDB: Query existence
        alt Document already exists
            MarkdownRAG->>MarkdownRAG: Skip file
        else New document
            MarkdownRAG->>Splitters: Split text
            Splitters->>Gemini: Generate embeddings
            Gemini->>Adapter: Vector data
            Adapter->>VectorDB: Store vectors + metadata
        end
    end

    VectorDB->>User: Ingestion complete
```

### Query Flow

```mermaid
sequenceDiagram
    participant MCP_Client
    participant FastMCP
    participant MarkdownRAG
    participant Adapter
    participant VectorDB
    participant Gemini

    MCP_Client->>FastMCP: query("How to setup?")
    FastMCP->>MarkdownRAG: query(query_text)
    MarkdownRAG->>Gemini: Embed query
    Gemini->>MarkdownRAG: Query embedding
    MarkdownRAG->>Adapter: similarity_search()
    Adapter->>VectorDB: k-NN Search
    VectorDB->>Adapter: Results
    Adapter->>MarkdownRAG: Relevant documents
    MarkdownRAG->>FastMCP: List[RagResponse]
    FastMCP->>MCP_Client: JSON response
```

## Rate Limiting Architecture

```mermaid
graph TB
    subgraph "Request Processing"
        A[Incoming Request]
        B[Token Counter]
        C[Usage Tracker]
    end

    subgraph "Sliding Windows"
        D[Minute Window<br/>60 seconds]
        E[Day Window<br/>86400 seconds]
    end

    subgraph "Limits"
        F[Requests/Minute<br/>Default: 100]
        G[Requests/Day<br/>Default: 1000]
        H[Tokens/Minute<br/>Default: 30000]
    end

    subgraph "Actions"
        I{Within Limits?}
        J[Process Request]
        K[Calculate Wait Time]
        L[Sleep & Retry]
    end

    A --> B
    B --> C
    C --> D
    C --> E
    D --> F
    D --> H
    E --> G
    F --> I
    G --> I
    H --> I
    I -->|Yes| J
    I -->|No| K
    K --> L
    L --> C
```

## Technology Stack

| Layer               | Technology                           | Purpose                                |
| ------------------- | ------------------------------------ | -------------------------------------- |
| **Embeddings**      | Google Gemini, Ollama                | Generate semantic embeddings from text |
| **Vector Store**    | Postgres, Qdrant, Chroma, Milvus, Pinecone, MongoDB | Store and search vector embeddings     |
| **Framework**       | LangChain                            | Document processing and RAG pipeline   |
| **Server Protocol** | FastMCP                              | Model Context Protocol server          |
| **Configuration**   | Pydantic Settings                    | Type-safe environment config           |
| **Text Processing** | LangChain Text Splitters             | Markdown-aware chunking                |

## Key Design Patterns

### 1. Adapter Pattern for Vector Stores

The system decouples the core RAG logic from specific database implementations using a `VectorStoreAdapter` protocol. This allows:
- **Plug-and-play backends**: Switch databases via configuration without changing core code.
- **Lazy loading**: Driver libraries are only loaded for the active backend.
- **Uniform interface**: Consistent metadata filtering and document management across providers.

### 2. Rate Limiting with Sliding Window
...
### 4. Hierarchical Text Splitting
...
## Configuration

### Environment Variables

| Variable                         | Default      | Required | Description                              |
| -------------------------------- | ------------ | -------- | ---------------------------------------- |
| `VECTOR_STORE`                  | `pgvector`   | No       | Backend: `pgvector`, `qdrant`, `chroma`, `milvus`, `pinecone`, `mongodb` |
| `POSTGRES_USER`                  | `postgres`   | No       | PostgreSQL username                      |
| `POSTGRES_PASSWORD`              | -            | **Yes*** | PostgreSQL password (*if using pgvector) |
| `POSTGRES_HOST`                  | `localhost`  | No       | PostgreSQL host                          |
| `POSTGRES_PORT`                  | `5432`       | No       | PostgreSQL port                          |
| `POSTGRES_DB`                    | `[engine]_embeddings` | No       | Database name                            |
| `GOOGLE_API_KEY`                 | -            | **Yes*** | Google Gemini API key                    |
| `RATE_LIMIT_REQUESTS_PER_MINUTE` | `100`        | No       | Max API requests per minute              |
| `RATE_LIMIT_REQUESTS_PER_DAY`    | `1000`       | No       | Max API requests per day                 |

### Command Line Options

```bash
uv run --directory path/to/markdown-rag markdown-rag <directory> [OPTIONS]
```

Options:

- `-c, --command {ingest|mcp}`: Operation mode (default: mcp)
- `-l, --level {debug|info|warning|error}`: Log level (default: warning)

## Performance Characteristics

### Ingestion Performance

- **Throughput**: Limited by API rate limits (100 req/min, 30K tokens/min)
- **Batching**: Automatically batches requests to maximize throughput
- **Caching**: LRU cache for token counts (size: 20)
- **Deduplication**: O(1) lookup via PostgreSQL metadata queries

### Query Performance

- **Latency**: ~100-500ms (depends on vector store size)
- **Similarity Search**: pgvector cosine similarity
- **No batching**: Queries are processed individually

### Memory Usage

- **Sliding windows**: O(R) where R = requests in 24 hours
- **Token counting cache**: O(1) - bounded at 20 entries
- **Document processing**: Streams files, minimal memory footprint

## Security Considerations

### Secrets Management

- All secrets stored in environment variables
- `SecretStr` type prevents accidental logging
- PostgreSQL DSN properly encoded

### Input Validation

- Pydantic models validate all inputs
- Type checking enforced (mypy)
- CLI arguments validated before execution

### API Key Protection

- Never logged or exposed
- Passed directly to Google client
- Field serialization controlled

## Error Handling

### Ingestion Errors

- Individual file failures logged but don't stop processing
- Duplicate detection prevents reprocessing
- Rate limit violations trigger automatic retry with backoff

### Query Errors

- Wrapped in `ErrorResponse` model
- Exceptions logged with full stack trace
- MCP client receives structured error response

### Database Errors

- Connection failures propagate to caller
- SQLAlchemy handles connection pooling
- Transactions ensure consistency
