# pgvector Local Setup Guide

pgvector is a PostgreSQL extension for vector similarity search. Here
`PgVectorDb` (feature `vector-pgvector`) **writes the SQL and does not connect**: you
run it with your own PostgreSQL client. Asking it to insert or search is an error that
says so, so it cannot be the backend of the RAG pipeline by itself.

## Installation

### Option 1: Docker (Recommended)

```bash
# Start pgvector container
docker run -d --name ai-pgvector \
  -e POSTGRES_USER=ai_assistant \
  -e POSTGRES_PASSWORD=ai_assistant_dev \
  -e POSTGRES_DB=ai_vectors \
  -p 5432:5432 \
  pgvector/pgvector:pg16

# Or use docker-compose (from project root)
docker compose --profile pgvector up -d
```

### Option 2: Native Linux (Debian/Ubuntu)

```bash
# Install PostgreSQL 16 + pgvector
sudo apt install postgresql-16 postgresql-16-pgvector

# Start PostgreSQL
sudo systemctl start postgresql
```

### Option 3: macOS (Homebrew)

```bash
brew install postgresql@16
brew install pgvector

brew services start postgresql@16
```

### Option 4: Windows

1. Install PostgreSQL 16 from https://www.postgresql.org/download/windows/
2. Download pgvector from https://github.com/pgvector/pgvector/releases
3. Copy `vector.dll` to PostgreSQL's `lib` directory
4. Copy `vector.control` and SQL files to `share/extension`

## Database Setup

```sql
-- Connect to PostgreSQL
psql -U ai_assistant -d ai_vectors

-- Enable the extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Create the vectors table
CREATE TABLE IF NOT EXISTS embeddings (
    id BIGSERIAL PRIMARY KEY,
    collection VARCHAR(255) NOT NULL,
    content TEXT NOT NULL,
    metadata JSONB DEFAULT '{}',
    embedding vector(1536),  -- OpenAI ada-002 dimension
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Create indexes
CREATE INDEX IF NOT EXISTS idx_embeddings_collection ON embeddings(collection);

-- IVFFlat index for approximate nearest neighbor search
-- Adjust lists based on data size: sqrt(num_rows) is a good starting point
CREATE INDEX IF NOT EXISTS idx_embeddings_vector
    ON embeddings USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);

-- For exact search on smaller datasets, use HNSW instead:
-- CREATE INDEX IF NOT EXISTS idx_embeddings_hnsw
--     ON embeddings USING hnsw (embedding vector_cosine_ops)
--     WITH (m = 16, ef_construction = 64);
```

## The SQL from Rust

```rust
use ai_assistant::vector_db_pgvector::{PgVectorConfig, PgVectorDb};

let db = PgVectorDb::new(
    PgVectorConfig::default()
        .with_table_name("embeddings".to_string())
        .with_dimensions(1536),
);

// With the client that you use (`postgres`, `sqlx`...):
let first = [db.create_extension_sql(), db.create_table_sql(), db.create_index_sql()];
let add = db.upsert_sql(); // $1 id, $2 vector, $3 metadata, $4 when
let find = db.search_sql(); // $1 vector, $2 how many
let vector = PgVectorDb::format_vector(&[0.1, 0.2]); // What goes in `$1` or `$2`
```

Its table is not the one above: its `id` is the text that you give, and the content
goes inside `metadata`. Use one of the two.

## Verify Installation

```sql
-- Check pgvector is installed
SELECT * FROM pg_extension WHERE extname = 'vector';

-- Check version
SELECT extversion FROM pg_extension WHERE extname = 'vector';

-- Test vector operations
SELECT '[1,2,3]'::vector <=> '[4,5,6]'::vector AS cosine_distance;
```

## Troubleshooting

**"could not open extension control file"**
- pgvector extension files not installed. Re-install pgvector for your PostgreSQL version.

**"type vector does not exist"**
- Run `CREATE EXTENSION vector;` in the target database.

**Connection refused**
- Ensure PostgreSQL is running: `pg_isready -h localhost -p 5432`
- Check `pg_hba.conf` allows local connections.

**Slow queries**
- Ensure IVFFlat or HNSW index exists on the vector column.
- For IVFFlat, increase `probes` for better recall: `SET ivfflat.probes = 10;`
- For HNSW, increase `ef_search`: `SET hnsw.ef_search = 100;`
