# LDM POC — Large Database Model Demo

Demonstrates the core LDM concept from IBM's db2Vec / SQL Data Insights:
train a self-supervised model directly on relational database rows, then
run semantic queries (similarity, anomaly detection) via standard SQL.

**Dataset:** [Kaggle Fraud Detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection) —
~1.3M simulated credit card transactions (2019–2020), sampled to ~20K rows with
fraud oversampling (15%) for meaningful anomaly signal.

**How it works:** Each database row becomes a "sentence" of column-tagged tokens.
A CBOW word2vec model learns which values tend to appear together, giving similar
vectors to values that show up in similar row contexts. Row embeddings are stored
back in PostgreSQL and queried via pgvector — all without using any fraud labels
during training.

## Quickstart

```bash
# 1. Start PostgreSQL with pgvector
docker compose up -d

# 2. Install Python deps
pip install -r requirements.txt

# 3. Download + sample + load fraud dataset (~60MB download, ~30s processing)
python generate.py

# 4. Train word2vec on row-sentences, store embeddings
python train.py

# 5. Explore transactions with the Streamlit UI
streamlit run app.py

# or run queries from the command line
python query.py 42           # find transactions similar to #42
python query.py 42 --tokens  # also show learned token clusters
```

## Architecture

```
Kaggle Fraud ──► generate.py ──► PostgreSQL (Docker + pgvector) ◄── train.py
                                       │
                                   query.py              app.py (Streamlit)
```

## Data Features (per transaction)

| Feature       | Type        | Description                                 |
|---------------|-------------|---------------------------------------------|
| category      | categorical | gas_transport, grocery_pos, shopping_net, … |
| gender        | categorical | M / F                                       |
| state         | categorical | NY, CA, TX, FL, …                           |
| job           | categorical | engineer, doctor, teacher, …                |
| day_of_week   | categorical | monday, tuesday, …                          |
| amt           | numeric     | Transaction amount ($)                      |
| age           | numeric     | Cardholder age                              |
| hour_of_day   | numeric     | Hour of transaction (0–23)                  |
| is_fraud      | boolean     | Ground-truth label (not used in training)   |

## Query Types

| Type          | SQL Logic                                                   |
|---------------|-------------------------------------------------------------|
| Similarity    | `ORDER BY embedding <=> target_embedding LIMIT k`           |
| Anomaly       | Farthest-N from global mean embedding                      |
| Token cluster | Word2Vec `most_similar()` — see what the model learned      |

## Streamlit UI

`app.py` provides an interactive explorer with:

- **Target selection** — pick by ID, fraud/legit filtered, or random
- **Similarity view** — top 10 most similar transactions with distance scores
- **Anomaly dashboard** — top 20 farthest from the "average transaction" with fraud overlap metrics
- **Token clusters** — inspect which categories, states, jobs, and days the model groups together

## Files

| File               | Purpose                                                        |
|--------------------|----------------------------------------------------------------|
| `app.py`           | Streamlit UI for interactive exploration                       |
| `generate.py`      | Download Kaggle fraud data → sample → PostgreSQL               |
| `train.py`         | Tokenize → bin numerics → train word2vec → store embeddings    |
| `query.py`         | Similarity + anomaly + token inspection (CLI)                  |
| `lib/tokenizer.py` | Column classification, k-means binning, row→token sentences    |
| `lib/embedder.py`  | Word2Vec (CBOW) training, row embedding computation            |
| `lib/db.py`        | PostgreSQL connection + query helpers                          |
| `db/init.sql`      | DDL — transactions table, embeddings table, HNSW index         |
| `docs/design.md`   | Design specification and rationale                             |

## Related Work

There is **no official open-source IBM LDM** — SQL Data Insights (IBM's commercial
implementation) is proprietary. But the same core idea — training a self-supervised
model on database rows, then querying it semantically — exists in several open-source
projects:

| Project | Approach | Difference from this POC |
|---------|----------|--------------------------|
| [db-embedding-tools](https://github.com/parimarjan/db-embedding-tools) | Word2Vec trained on rows fetched via user-supplied SQL queries | Closest in spirit; this POC adds k-means numeric binning, pgvector storage, and a Streamlit UI |
| [postgres-retrofit (RETRO)](https://github.com/guenthermi/postgres-retrofit) | Academic framework (CIKM '20) — embeds text values, refines with relational retrofitting | RETRO focuses on ML over text values; this POC focuses on row-level semantic SQL queries |
| [db2vec](https://github.com/DevsHero/db2vec) | Rust CLI embedding SQL dumps with pretrained LLM embedders into vector DBs | Uses external embedders (Ollama/TEI/Gemini), not self-supervised row training — and is unrelated to IBM's "db2Vec" name |
| [IBM/db2-ai-cookbook](https://github.com/IBM/db2-ai-cookbook) | IBM's official open-source recipes: vector search, RAG, hybrid search on Db2 | Uses externally generated embeddings; this POC trains the model on your own rows |

**What distinguishes this project:** it is a faithful, minimal re-implementation of the
IBM approach — rows tokenized into column-tagged sentences, CBOW word2vec trained
entirely on the data itself (no labels, no external models), embeddings stored back in
PostgreSQL and queried via `pgvector` SQL. The fraud dataset conveniently provides
ground-truth labels to *evaluate* the unsupervised model, e.g. how often anomalies
surface real fraud.

## Teardown

```bash
docker compose down -v   # removes container + volume (data gone)
```

## Credits

Developed by **Quantumflare AI SDN BHD** — [www.quantumflare.ai](https://www.quantumflare.ai)
