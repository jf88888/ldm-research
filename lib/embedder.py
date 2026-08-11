"""Word2Vec training and row-embedding computation for LDM.

Trains CBOW word2vec on row-sentences so tokens appearing in similar
row contexts end up nearby. Row embeddings are the mean of each row's
non-key token vectors.
"""

import numpy as np
from gensim.models import Word2Vec


def train_model(
    sentences: list[list[str]],
    vector_size: int = 64,
    epochs: int = 30,
) -> Word2Vec:
    """Train CBOW word2vec on tokenized row sentences.

    A window of 50 ensures every token sees every other token in the row
    (the "bag of words" property — column position doesn't matter).
    """
    model = Word2Vec(
        sentences=sentences,
        vector_size=vector_size,
        window=50,
        min_count=1,
        sg=0,  # CBOW
        epochs=epochs,
        workers=1,
        seed=42,
    )
    return model


def compute_row_embeddings(
    sentences: list[list[str]],
    model: Word2Vec,
    key_prefix: str = "id:",
    vector_size: int = 64,
) -> np.ndarray:
    """Mean-pool non-key token vectors for each row.

    The key token (e.g. "id:4729") participates in training so the model
    learns co-occurrence structure, but is excluded from the row embedding
    so the rows are represented purely by their attributes.
    """
    embeddings = []
    for tokens in sentences:
        vecs = [
            model.wv[t]
            for t in tokens
            if not t.startswith(key_prefix) and t in model.wv
        ]
        if vecs:
            embeddings.append(np.mean(vecs, axis=0))
        else:
            embeddings.append(np.zeros(vector_size))
    return np.array(embeddings)
