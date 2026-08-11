"""Row tokenization for LDM training — the "bag of words" step.

Converts a dataframe of customer rows into column-tagged token sentences.
Numeric columns are binned (k-means) so values like 37 and 38 share a token.
Categorical values are tagged with their column name to avoid collisions.
"""

import pandas as pd
from sklearn.preprocessing import KBinsDiscretizer

CATEGORICAL_COLS = ["category", "gender", "state", "job", "day_of_week"]
NUMERIC_COLS = ["amt", "age", "hour_of_day"]
KEY_COL = "id"
N_BINS = 6


def _clean(val: str) -> str:
    return str(val).replace(" ", "_").replace("'", "")


def tokenize_rows(df: pd.DataFrame, binner: dict | None = None) -> tuple[list[list[str]], dict]:
    """Convert each row to a list of column-prefixed tokens.

    Args:
        df: DataFrame with categorical + numeric columns plus an id column.
        binner: If None, fits new KBinsDiscretizer per numeric column.
                If provided (dict of col→fitted discretizer), uses it for transform.

    Returns:
        sentences: list of token lists, one per row.
        binner: fitted discretizers keyed by column name.
    """
    df = df.copy()

    if binner is None:
        binner = {}
        for col in NUMERIC_COLS:
            kbd = KBinsDiscretizer(
                n_bins=N_BINS, encode="ordinal", strategy="kmeans", subsample=None
            )
            df[f"{col}_bin"] = kbd.fit_transform(df[[col]]).astype(int).ravel()
            binner[col] = kbd
    else:
        for col in NUMERIC_COLS:
            df[f"{col}_bin"] = binner[col].transform(df[[col]]).astype(int).ravel()

    sentences = []
    for _, row in df.iterrows():
        tokens = [f"{KEY_COL}:{int(row[KEY_COL])}"]

        for col in CATEGORICAL_COLS:
            tokens.append(f"{col}:{_clean(row[col])}")

        for col in NUMERIC_COLS:
            tokens.append(f"{col}:B{int(row[f'{col}_bin'])}")

        sentences.append(tokens)

    return sentences, binner
