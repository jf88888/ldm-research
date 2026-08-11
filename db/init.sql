CREATE EXTENSION IF NOT EXISTS vector;

-- Clean source table — no AI columns
CREATE TABLE IF NOT EXISTS transactions (
    id              SERIAL PRIMARY KEY,
    category        TEXT NOT NULL,
    gender          TEXT NOT NULL,
    state           TEXT NOT NULL,
    job             TEXT NOT NULL,
    day_of_week     TEXT NOT NULL,
    amt             NUMERIC(10,2) NOT NULL,
    age             INT NOT NULL,
    hour_of_day     INT NOT NULL,
    is_fraud        BOOLEAN NOT NULL DEFAULT FALSE,
    merchant        TEXT,
    city            TEXT
);

-- Embeddings stored separately, versioned, keyed by FK
CREATE TABLE IF NOT EXISTS embeddings (
    id              SERIAL PRIMARY KEY,
    source_table    TEXT NOT NULL,            -- 'transactions'
    source_id       INTEGER NOT NULL,         -- FK to transactions.id
    embedding       vector(64),
    model_version   TEXT DEFAULT 'v1',
    created_at      TIMESTAMP DEFAULT NOW(),
    UNIQUE(source_table, source_id, model_version)
);

CREATE INDEX IF NOT EXISTS idx_embeddings_src
    ON embeddings(source_table, source_id);

CREATE INDEX IF NOT EXISTS idx_embeddings_hnsw
    ON embeddings USING hnsw (embedding vector_cosine_ops);
