# LDM POC — Design Spec

**Date:** 2026-08-11  
**Goal:** Demonstrate the core Large Database Model concept (IBM db2Vec / SQL Data Insights)  
in a local, runnable POC using PostgreSQL + pgvector.

---

## 1. Architecture

```
generate.py ──► PostgreSQL (Docker + pgvector) ◄── train.py
                        │
                    query.py (reads embeddings, runs semantic SQL)
```

Single table `customers` holds both raw data and 64-dimensional row embeddings.
All interaction via `psycopg2`; Docker Compose manages Postgres.

---

## 2. Data

**Schema:**

| Column        | Type         | Notes                          |
|---------------|-------------|--------------------------------|
| `id`          | SERIAL PK    | Row key (participates in training) |
| `age`         | INT          | 18–75                          |
| `gender`      | TEXT         | 'M', 'F', 'Other'              |
| `city`        | TEXT         | 8–10 cities spread across states |
| `state`       | TEXT         | 3–4 US states                   |
| `annual_spend`| NUMERIC(10,2)| $200–$15,000                   |
| `category`    | TEXT         | 'beauty', 'electronics', 'home', 'fitness' |
| `loyalty_yrs` | INT          | 0–15                           |
| `embedding`   | vector(64)   | Added after training            |

**Generation rules (correlations introduced intentionally):**
- Category `beauty` skews toward female, higher spend, NY/CA
- Category `electronics` skews toward male, mid-spend, TX/FL
- Category `home` correlates with older age, longer loyalty
- Category `fitness` correlates with younger age, lower spend
- Cluster-sized cities (e.g., 5 small, 3 large) so embeddings learn city groupings

**Size:** ~500 rows — enough for word2vec to learn, small enough to train instantly.

---

## 3. Embedding Pipeline (the core LDM implementation)

### 3.1 Column classification
- **Categorical:** gender, city, state, category
- **Numeric:** age, annual_spend, loyalty_yrs
- **Key:** id

### 3.2 Numeric binning
`KBinsDiscretizer` (k-means strategy) bins each numeric column into ~6 buckets.
Values in the same bucket share one token (e.g., `age:B3` for ages 32–38).

### 3.3 Tokenization
Each row becomes a bag of column-tagged tokens:
```
id:1 city:New_York state:NY gender:F age:B3 spend:B4 category:beauty loyalty:B2
```
(underscores replace spaces in values to keep tokens atomic.)

### 3.4 Training
- **Model:** `gensim.models.Word2Vec` — CBOW (`sg=0`), `vector_size=64`, `window=10` (covers full row)
- **Training data:** list of tokenized rows as sentences
- **Epochs:** 30 (cheap — ~200 tokens, ~500 sentences)
- Result: one 64-d vector per unique token

### 3.5 Row embedding
For each row: mean of its token vectors (exclude the `id:*` token from the mean to avoid
the row embedding being dominated by its own identity; the id token participates in
training for co-occurrence but is not included in row-level representation).

### 3.6 Storage
Row embeddings written to `customers.embedding` via UPDATE. HNSW index created after.

---

## 4. Queries (matching the video's 5 types)

Implemented in `query.py`:

| # | Type          | SQL logic                                           | Priority |
|---|---------------|-----------------------------------------------------|----------|
| 1 | **Similarity**| `SELECT ... ORDER BY embedding <=> target LIMIT k` | P0       |
| 2 | **Dissimilarity / Anomaly** | Farthest-N from global mean embedding  | P0       |
| 3 | **Clustering** | K-means (scikit-learn) over embeddings → cluster labels back to PG, then `GROUP BY cluster` summary | P1 |
| 4 | **Analogy**   | `vec(city_A) − vec(city_A_rows_mean) + vec(city_B_rows_mean)` → find nearest city tokens | P1 |
| 5 | **Commonality** | Find token weights in a group's mean embedding, compare to global | Stretch |

Each query prints results with row context (age, city, category, spend) so the user can
judge semantic quality.

---

## 5. File Structure

```
ldm-research/
├── docker-compose.yml     # Postgres 16 + pgvector image
├── requirements.txt       # gensim, pandas, psycopg2-binary, scikit-learn, numpy
├── README.md              # Setup + run instructions
├── db/
│   └── init.sql           # CREATE TABLE, CREATE EXTENSION vector
├── lib/
│   ├── db.py              # get_conn(), helper functions
│   ├── tokenizer.py       # classify columns, bin numerics, tokenize rows
│   └── embedder.py        # train_word2vec(), compute_row_embeddings()
├── generate.py            # Generate 500 synthetic customers → load into PG
├── train.py               # Read from PG → train → write embeddings back
└── query.py               # Run similarity + anomaly demos (P0), clustering/analogy (P1)
```

---

## 6. Non-Goals (YAGNI)

- No API / web layer
- No incremental model refresh (one-shot training)
- No unstructured text columns (pure structured data)
- No LLM integration for NL-to-SQL (out of scope for this POC)
- No performance benchmarks

---

## 7. Success Criteria

1. `docker compose up -d` + `pip install -r requirements.txt` → ready
2. `python generate.py` → 500 rows in PG within 5 seconds
3. `python train.py` → embeddings computed, stored, index built within 10 seconds
4. `python query.py` → similarity query returns rows that make semantic sense
   (e.g., "customers like #42" show similar category/city/spend bands)
5. Anomaly query surfaces obvious outliers

---

## 8. Spec Self-Review

- **Placeholders:** None — all values explicit.
- **Consistency:** Tokenization, training, and query sections agree on column names,
  vector size (64), and data types.
- **Scope:** Single table, 3 scripts, 3 library modules. Focused — no decomposition needed.
- **Ambiguity:** Row embedding explicitly excludes `id:*` token (clarified in 3.5).
  Numeric binning strategy pinned to k-means (KBinsDiscretizer).
