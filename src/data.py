"""Build a small, reproducible English subset of the Amazon ESCI dataset.

Output (data/subset/):
  queries.parquet   query_id, query, role ("dev" | "test")
  qrels.parquet     query_id, product_id, gain (E=3, S=2, C=1, I=0)
  products.parquet  product_id, text (title + brand + color + first bullet)

The product corpus pools every labelled candidate of the evaluated queries
plus the candidates of extra "distractor" queries, so each query has to find
its products among tens of thousands of unrelated ones.
"""
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

RAW = Path("data")
OUT = RAW / "subset"
GAIN = {"E": 3, "S": 2, "C": 1, "I": 0}
SEED = 42
N_DEV, N_TEST, N_DISTRACTOR = 500, 1000, 1500


def product_text(row) -> str:
    parts = [row.product_title or ""]
    if row.product_brand:
        parts.append(f"Brand: {row.product_brand}")
    if row.product_color:
        parts.append(f"Color: {row.product_color}")
    if row.product_bullet_point:
        parts.append(row.product_bullet_point.split("\n")[0][:300])
    return ". ".join(p.strip() for p in parts if p and p.strip())


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ex = pq.read_table(RAW / "shopping_queries_dataset_examples.parquet").to_pandas()
    ex = ex[(ex.product_locale == "us") & (ex.small_version == 1)]

    qs = ex[["query_id", "query", "split"]].drop_duplicates("query_id")
    train_q = qs[qs.split == "train"].sample(frac=1, random_state=SEED)
    test_q = qs[qs.split == "test"].sample(frac=1, random_state=SEED)

    dev = train_q.iloc[:N_DEV].assign(role="dev")
    distract = train_q.iloc[N_DEV:N_DEV + N_DISTRACTOR]
    test = test_q.iloc[:N_TEST].assign(role="test")
    queries = pd.concat([dev, test])[["query_id", "query", "role"]]

    qrels = ex[ex.query_id.isin(queries.query_id)][["query_id", "product_id", "esci_label"]]
    qrels = qrels.assign(gain=qrels.esci_label.map(GAIN)).drop(columns="esci_label")

    pool_ids = set(ex[ex.query_id.isin(pd.concat([queries.query_id, distract.query_id]))].product_id)
    prods = pq.read_table(
        RAW / "shopping_queries_dataset_products.parquet",
        filters=[("product_locale", "=", "us")],
    ).to_pandas()
    prods = prods[prods.product_id.isin(pool_ids)].drop_duplicates("product_id")
    prods = prods.fillna("")
    prods["text"] = [product_text(r) for r in prods.itertuples()]

    queries.to_parquet(OUT / "queries.parquet", index=False)
    qrels.to_parquet(OUT / "qrels.parquet", index=False)
    prods[["product_id", "text"]].to_parquet(OUT / "products.parquet", index=False)
    print(f"queries: dev={len(dev)} test={len(test)} | qrels={len(qrels)} | products={len(prods)}")


if __name__ == "__main__":
    main()
