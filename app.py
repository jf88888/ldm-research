"""Streamlit UI for LDM POC — explore semantic similarity on credit card transactions.

Run:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
from lib.db import get_conn, fetch_all

st.set_page_config(page_title="LDM — Fraud Explorer", page_icon="🔍", layout="wide")

MODEL_PATH = "model/ldm_word2vec.model"
SOURCE = "transactions"

# ── Data loading ──────────────────────────────────────────────────────────

@st.cache_resource
def get_connection():
    return get_conn()


@st.cache_data(ttl=60)
def load_transactions():
    conn = get_connection()
    return pd.DataFrame(fetch_all(conn, f"""
        SELECT t.*, e.embedding::text AS emb_text
        FROM transactions t
        JOIN embeddings e ON e.source_table = '{SOURCE}' AND e.source_id = t.id
        ORDER BY t.id
    """))


@st.cache_data(ttl=60)
def load_anomaly_dists():
    df = load_transactions()
    all_embs = []
    ids = []
    is_fraud = []
    for _, r in df.iterrows():
        emb_str = r["emb_text"].strip("[]")
        vec = np.array([float(x) for x in emb_str.split(",")])
        all_embs.append(vec)
        ids.append(r["id"])
        is_fraud.append(r["is_fraud"])
    global_mean = np.mean(all_embs, axis=0)
    dists = [(ids[i], float(np.linalg.norm(all_embs[i] - global_mean)), is_fraud[i])
             for i in range(len(ids))]
    dists.sort(key=lambda x: -x[1])
    return dists


@st.cache_data(ttl=60)
def get_similar(_conn, target_id: int, limit: int = 10):
    return fetch_all(_conn, f"""
        SELECT t.*,
               e.embedding <=> (SELECT emb.embedding FROM embeddings emb
                                WHERE emb.source_table = '{SOURCE}' AND emb.source_id = %s) AS dist
        FROM transactions t
        JOIN embeddings e ON e.source_table = '{SOURCE}' AND e.source_id = t.id
        WHERE t.id != %s
        ORDER BY dist
        LIMIT %s
    """, (target_id, target_id, limit))


@st.cache_resource
def load_model():
    from gensim.models import Word2Vec
    try:
        return Word2Vec.load(MODEL_PATH)
    except FileNotFoundError:
        return None


def tx_display(r):
    return {
        "ID": int(r["id"]),
        "Category": r["category"],
        "Gender": r["gender"],
        "State": r["state"],
        "Amount": f"${r['amt']:,.2f}",
        "Hour": int(r["hour_of_day"]),
        "Day": r["day_of_week"],
        "Age": int(r["age"]),
        "Job": r["job"],
    }


# ── Load ──────────────────────────────────────────────────────────────────

df = load_transactions()
conn = get_connection()

# ── Sidebar ───────────────────────────────────────────────────────────────

st.sidebar.title("🔍 LDM — Fraud Explorer")
st.sidebar.caption(f"Credit card transactions — {len(df):,} rows")

search_mode = st.sidebar.radio("Find transaction by:", ["ID", "Fraud status", "Random"])

target_id = None

if search_mode == "ID":
    target_id = st.sidebar.number_input("Transaction ID", min_value=1,
                                         max_value=int(df["id"].max()), value=1, step=1)

elif search_mode == "Fraud status":
    show_fraud = st.sidebar.selectbox("Show", ["legit", "fraud"])
    mask = df["is_fraud"] if show_fraud == "fraud" else ~df["is_fraud"]
    filtered = df[mask]
    st.sidebar.caption(f"{len(filtered):,} {show_fraud} transactions")
    if len(filtered) == 0:
        st.stop()
    idx = st.sidebar.slider("Pick", 0, len(filtered) - 1, 0)
    target_id = int(filtered.iloc[idx]["id"])

else:
    if st.sidebar.button("🎲 Random"):
        target_id = int(np.random.choice(df["id"].values))
        st.rerun()
    else:
        target_id = int(np.random.choice(df["id"].values))

# ── Target ────────────────────────────────────────────────────────────────

row = df[df["id"] == target_id].iloc[0]
fraud_color = "#ff4b4b" if row["is_fraud"] else "#4bff4b"
fraud_label = "🚨 FRAUD" if row["is_fraud"] else "✓ LEGITIMATE"

st.title("🔍 LDM — Credit Card Transaction Similarity")
st.caption("Semantic embeddings trained on transaction row-sentences (word2vec CBOW) — no labels used.")

cols = st.columns(4)
cols[0].metric("ID", f"#{int(row['id'])}")
cols[1].metric("Category", row["category"])
cols[2].metric("Amount", f"${row['amt']:,.2f}")
cols[3].markdown(f"### {fraud_label}")

cols2 = st.columns(4)
cols2[0].metric("State", row["state"])
cols2[1].metric("Gender / Age", f"{row['gender']} / {int(row['age'])}y")
cols2[2].metric("Hour / Day", f"{int(row['hour_of_day'])}h / {row['day_of_week']}")
cols2[3].metric("Job", row["job"])

st.divider()

# ── Similarity ────────────────────────────────────────────────────────────

st.subheader(f"🎯 Top 10 transactions most similar to #{target_id}")

similar = get_similar(conn, target_id, limit=10)
if similar:
    sim_df = pd.DataFrame([tx_display(r) for r in similar])
    sim_df["Distance"] = [round(r["dist"], 4) for r in similar]
    sim_df["Fraud"] = ["🚨 YES" if r["is_fraud"] else "—" for r in similar]

    fraud_in_sim = sum(1 for r in similar if r["is_fraud"])
    st.caption(f"🚨 {fraud_in_sim}/10 of these similar transactions are fraudulent")

    sim_df = sim_df[["ID", "Category", "Gender", "State", "Amount", "Hour", "Day", "Age", "Job", "Distance", "Fraud"]]
    st.dataframe(sim_df, use_container_width=True, hide_index=True,
                 column_config={"Distance": st.column_config.NumberColumn(format="%.4f")})
else:
    st.info("No similar transactions found.")

st.divider()

# ── Anomalies ─────────────────────────────────────────────────────────────

st.subheader("🚨 Top 20 Anomalies (Farthest from the 'Average Transaction')")

dists = load_anomaly_dists()
top_anom = dists[:20]
anom_ids = [a[0] for a in top_anom]
anom_d = [a[1] for a in top_anom]
anom_f = [a[2] for a in top_anom]

rows = df[df["id"].isin(anom_ids)]
anom_df = pd.DataFrame([tx_display(rows[rows["id"] == aid].iloc[0]) for aid in anom_ids])
anom_df["Distance"] = [round(d, 4) for d in anom_d]
anom_df["Fraud"] = ["🚨 YES" if f else "—" for f in anom_f]

fraud_in_top = sum(anom_f)
st.caption(f"🚨 {fraud_in_top}/20 anomalies are real fraud")

anom_df = anom_df[["ID", "Category", "Gender", "State", "Amount", "Hour", "Day", "Age", "Job", "Distance", "Fraud"]]
st.dataframe(anom_df, use_container_width=True, hide_index=True,
             column_config={"Distance": st.column_config.NumberColumn(format="%.4f")})

# Fraud overlap stats
total_fraud = sum(1 for _, _, f in dists if f)
fraud_in_top50 = sum(1 for i in range(min(50, len(dists))) if dists[i][2])
expected_random = total_fraud / len(dists) * 50
col_a, col_b, col_c = st.columns(3)
col_a.metric("Total frauds in dataset", f"{total_fraud} ({total_fraud/len(dists):.1%})")
col_b.metric("Frauds in top 50 anomalies", f"{fraud_in_top50} ({fraud_in_top50/50:.0%})")
col_c.metric("Random baseline (top 50)", f"~{expected_random:.0f} ({expected_random/50:.0%})")

if fraud_in_top50 > expected_random * 1.5:
    st.success(f"✓ Anomaly detection surfaces fraud at {fraud_in_top50/expected_random:.1f}x the random rate "
               f"({fraud_in_top50}/50 vs ~{expected_random:.0f}/50 expected by chance)")
else:
    st.warning("Anomaly detection is near random — try different columns or more data.")

st.divider()

# ── Token clusters ───────────────────────────────────────────────────────

st.subheader("🧠 Token Clusters — What the Model Learned")

model = load_model()
if model is None:
    st.warning(f"Model not found. Run `python train.py` first.")
else:
    queries = [
        ("Categories", ["category:gas_transport", "category:grocery_pos", "category:shopping_net"]),
        ("States", ["state:NY", "state:CA", "state:TX", "state:FL"]),
        ("Jobs", ["job:engineer", "job:doctor", "job:teacher", "job:other"]),
        ("Days", ["day_of_week:saturday", "day_of_week:sunday"]),
    ]

    for label, tokens in queries:
        st.caption(f"**{label}**")
        cols = st.columns(len(tokens))
        for i, tok in enumerate(tokens):
            if tok not in model.wv:
                cols[i].caption(f"`{tok}` — N/A")
                continue
            neighbours = model.wv.most_similar(tok, topn=5)
            parts = [f"`{n}` ({s:.3f})" for n, s in neighbours if not n.startswith("id:")]
            with cols[i]:
                cleaned = tok.split(":")[1]
                st.markdown(f"**{cleaned}**")
                for p in parts[:4]:
                    st.markdown(f"↳ {p}")

st.sidebar.divider()
st.sidebar.caption(f"Source: Kaggle kartik2112/fraud-detection | PG18 + pgvector | word2vec CBOW 64d")
