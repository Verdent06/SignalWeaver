-- SignalWeaver schema (Phase 1)
-- Embedding dim = 768 for sentence-transformers/all-mpnet-base-v2
-- (verified against models/trained_financial_clf.pkl n_features_in_=768)

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS tickers (
    ticker TEXT PRIMARY KEY,
    name TEXT,
    sector TEXT
);

CREATE TABLE IF NOT EXISTS scores (
    id SERIAL PRIMARY KEY,
    ticker TEXT REFERENCES tickers(ticker),
    computed_at TIMESTAMPTZ DEFAULT now(),
    fundamental_score FLOAT,
    sentiment_score FLOAT,
    mpnet_score FLOAT,
    llm_score FLOAT,
    macro_score FLOAT,
    composite_score FLOAT,
    rationale TEXT
);

CREATE INDEX IF NOT EXISTS idx_scores_ticker ON scores(ticker);
CREATE INDEX IF NOT EXISTS idx_scores_computed_at ON scores(computed_at DESC);

CREATE TABLE IF NOT EXISTS news_embeddings (
    id SERIAL PRIMARY KEY,
    ticker TEXT REFERENCES tickers(ticker),
    source_text TEXT NOT NULL,
    embedding VECTOR(768) NOT NULL,
    created_at TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_news_embeddings_ticker ON news_embeddings(ticker);

-- HNSW works on empty tables; IVFFlat does not (needs rows before CREATE INDEX).
-- Cosine distance ops for semantic search via embedding <=> query.
CREATE INDEX IF NOT EXISTS idx_news_embeddings_cosine
    ON news_embeddings USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS metric_events (
    id SERIAL PRIMARY KEY,
    event TEXT NOT NULL,
    payload TEXT NOT NULL,
    created_at TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_metric_events_event ON metric_events(event);
