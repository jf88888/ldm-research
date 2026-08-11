"""Demonstrate LDM semantic queries on credit card transactions.

Usage:
    python query.py [tx_id]          # similarity + anomaly for that transaction
    python query.py [tx_id] --tokens # also show learned token clusters
"""

import sys
import numpy as np
from lib.db import get_conn, fetch_all
from gensim.models import Word2Vec

MODEL_PATH = "model/ldm_word2vec.model"
SOURCE = "transactions"
BAR = "─" * 78


def show_tx(r):
    return (
        f"#{r['id']:5d}  {r['category']:16s}  {r['gender']:1s}  {r['state']:4s}  "
        f"${r['amt']:>9.2f}  {r['hour_of_day']:2d}h  {r['day_of_week']:8s}"
    )


def similarity(conn, target_id: int, limit: int = 10):
    """Transactions most similar to target_id by cosine distance."""
    target = fetch_all(conn, """
        SELECT t.*, e.embedding
        FROM transactions t
        JOIN embeddings e ON e.source_table = %s AND e.source_id = t.id
        WHERE t.id = %s
    """, (SOURCE, target_id))

    if not target:
        print(f"No transaction with id={target_id}")
        return
    t = target[0]
    fraud_flag = "🚨 FRAUD" if t["is_fraud"] else "✓ legit"
    print(f"\n{BAR}")
    print(f"TARGET  {show_tx(t)}  |  {t['age']}y/o  {t['job']}  [{fraud_flag}]")
    print(f"{BAR}")

    similar = fetch_all(conn, """
        SELECT t.*,
               e.embedding <=> (SELECT emb.embedding FROM embeddings emb
                                WHERE emb.source_table = %s AND emb.source_id = %s) AS dist
        FROM transactions t
        JOIN embeddings e ON e.source_table = %s AND e.source_id = t.id
        WHERE t.id != %s
        ORDER BY dist
        LIMIT %s
    """, (SOURCE, target_id, SOURCE, target_id, limit))

    n_fraud = sum(1 for r in similar if r["is_fraud"])
    print(f"\n  Top {limit} most similar transactions  (fraud in results: {n_fraud}/{limit}):")
    print(f"  {'─'*74}")
    for r in similar:
        flag = "🚨" if r["is_fraud"] else "  "
        print(f"  {flag} d={r['dist']:.4f}  {show_tx(r)}  |  {r['age']}y/o  {r['job']}")

    return similar


def anomaly(conn, limit: int = 10):
    """Transactions farthest from global mean embedding."""
    print(f"\n{BAR}")
    print("ANOMALY  (farthest from global mean — likely unusual or fraudulent patterns)")
    print(f"{BAR}\n")

    rows = fetch_all(conn, """
        SELECT t.*, e.embedding::text AS emb_text
        FROM transactions t
        JOIN embeddings e ON e.source_table = %s AND e.source_id = t.id
    """, (SOURCE,))

    all_embs = []
    ids = []
    is_fraud = []
    for r in rows:
        emb_str = r["emb_text"].strip("[]")
        vec = np.array([float(x) for x in emb_str.split(",")])
        all_embs.append(vec)
        ids.append(r["id"])
        is_fraud.append(r["is_fraud"])

    global_mean = np.mean(all_embs, axis=0)
    dists = [(ids[i], float(np.linalg.norm(all_embs[i] - global_mean)), is_fraud[i])
             for i in range(len(ids))]
    dists.sort(key=lambda x: -x[1])

    for anom_id, d, fraud in dists[:limit]:
        r = fetch_all(conn, "SELECT * FROM transactions WHERE id = %s", (anom_id,))
        if r:
            r = r[0]
            flag = "🚨 FRAUD" if fraud else "  legit"
            print(f"  d={d:.4f}  {show_tx(r)}  |  {r['age']}y/o  {r['job']}  [{flag}]")

    # Fraud overlap stats
    total_fraud = sum(1 for _, _, f in dists if f)
    top_n = 50
    fraud_in_top = sum(1 for i in range(min(top_n, len(dists))) if dists[i][2])
    print(f"\n  ── Fraud overlap ──")
    print(f"  {total_fraud} frauds in {len(dists)} total transactions ({total_fraud / len(dists):.1%})")
    print(f"  {fraud_in_top} frauds in top {top_n} anomalies ({fraud_in_top / top_n:.0%})")
    print(f"  → anomaly detection {'surfaces fraud patterns ✓' if fraud_in_top > total_fraud * top_n / len(dists) else 'is near random'}")


def token_inspection(model: Word2Vec, topn: int = 8):
    """Show what the model learned — which tokens cluster together."""
    print(f"\n{BAR}")
    print("TOKEN CLUSTERS  (what values has the model learned are similar?)")
    print(f"{BAR}\n")

    for label, query_tokens in [
        ("categories", ["category:gas_transport", "category:grocery_pos", "category:shopping_net"]),
        ("states", ["state:NY", "state:CA", "state:TX"]),
        ("jobs", ["job:engineer", "job:doctor", "job:teacher"]),
        ("days", ["day_of_week:saturday", "day_of_week:sunday", "day_of_week:wednesday"]),
    ]:
        print(f"  ▸ {label}:")
        for qt in query_tokens:
            if qt not in model.wv:
                continue
            neighbours = model.wv.most_similar(qt, topn=topn)
            parts = [f"{n} ({s:.3f})" for n, s in neighbours if not n.startswith("id:")]
            print(f"    {qt:35s} →  {', '.join(parts[:5])}")
        print()


def main():
    target_id = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    show_tokens = "--tokens" in sys.argv

    conn = get_conn()

    similarity(conn, target_id, limit=10)
    anomaly(conn, limit=10)

    if show_tokens:
        try:
            model = Word2Vec.load(MODEL_PATH)
            token_inspection(model)
        except FileNotFoundError:
            print(f"\n  Model not found at {MODEL_PATH}. Run train.py first.")

    conn.close()


if __name__ == "__main__":
    main()
