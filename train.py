"""Train word2vec embeddings on transaction row-sentences and store in embeddings table.

Run:  python train.py

Pipeline:
  1. Read transactions from PG
  2. Tokenize each row → column-tagged word-sentences
  3. Train CBOW word2vec on the sentences
  4. Compute row embeddings (mean of non-key token vectors)
  5. Write embeddings to embeddings table (source_table='transactions')
  6. Save model for inspection
"""

import sys
import os
import pandas as pd
from lib.db import get_conn, fetch_all, execute
from lib.tokenizer import tokenize_rows
from lib.embedder import train_model, compute_row_embeddings

MODEL_PATH = "model/ldm_word2vec.model"
VECTOR_SIZE = 64
EPOCHS = 30
SOURCE_TABLE = "transactions"
MODEL_VERSION = "v1"


def main():
    conn = get_conn()

    # ── 1. Read transactions ─────────────────────────────────────
    rows = fetch_all(conn, "SELECT * FROM transactions ORDER BY id")
    if not rows:
        print("No rows in transactions table. Run generate.py first.")
        sys.exit(1)
    df = pd.DataFrame(rows)
    print(f"✓ Read {len(df)} rows from transactions")
    fraud_pct = df["is_fraud"].mean() * 100
    print(f"  Fraud rate: {fraud_pct:.1f}%")

    # ── 2. Tokenize ──────────────────────────────────────────────
    sentences, binner = tokenize_rows(df)
    vocab = sorted(set(t for s in sentences for t in s))
    print(f"✓ Tokenized → {len(vocab)} unique tokens across {len(sentences)} row-sentences")
    print(f"  Example: {' '.join(sentences[0])}")

    # ── 3. Train word2vec ────────────────────────────────────────
    model = train_model(sentences, vector_size=VECTOR_SIZE, epochs=EPOCHS)
    print(f"✓ Trained word2vec (CBOW, {VECTOR_SIZE}d, {EPOCHS} epochs)")
    print(f"  Vocabulary: {len(model.wv)} vectors")

    # ── 4. Compute row embeddings ────────────────────────────────
    embeddings = compute_row_embeddings(sentences, model, vector_size=VECTOR_SIZE)
    print(f"✓ Computed row embeddings ({embeddings.shape[1]}d per row)")

    # ── 5. Store in embeddings table ─────────────────────────────
    execute(conn, "DELETE FROM embeddings WHERE source_table = %s AND model_version = %s",
            (SOURCE_TABLE, MODEL_VERSION))

    batch_sql = """
        INSERT INTO embeddings (source_table, source_id, embedding, model_version)
        VALUES (%s, %s, %s::vector, %s)
    """
    for i in range(len(df)):
        emb_str = "[" + ",".join(f"{v:.8f}" for v in embeddings[i]) + "]"
        execute(conn, batch_sql, (SOURCE_TABLE, int(df.at[i, "id"]), emb_str, MODEL_VERSION))

    print(f"✓ Stored {len(df)} embeddings in embeddings table")

    # ── 6. Save model ────────────────────────────────────────────
    os.makedirs("model", exist_ok=True)
    model.save(MODEL_PATH)
    print(f"✓ Saved model to {MODEL_PATH}")

    conn.close()
    print("\nDone. Run: streamlit run app.py   or   python query.py [tx_id]")


if __name__ == "__main__":
    main()
