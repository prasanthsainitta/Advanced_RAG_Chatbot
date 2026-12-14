"""
Runs each retrieval strategy over the labelled dataset and reports
Recall@K and MRR so strategies can be compared directly.
"""

import json
from pathlib import Path
from typing import Callable

import pandas as pd

from evaluation.metrics import mean_recall_at_k, mean_reciprocal_rank

# A retriever takes a question and returns an ordered list of chunk_ids.
Retriever = Callable[[str], list[str]]


def load_dataset(path: str | Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_retriever(
    name: str,
    retriever: Retriever,
    dataset: list[dict],
    ks: tuple[int, ...] = (5, 10),
) -> dict:

    results = []
    for item in dataset:
        retrieved_ids = retriever(item["question"])
        results.append(
            {
                "question": item["question"],
                "retrieved_ids": retrieved_ids,
                "relevant_ids": item["relevant_chunk_ids"],
            }
        )

    row = {"method": name}
    for k in ks:
        row[f"Recall@{k}"] = round(mean_recall_at_k(results, k), 4)
    row["MRR"] = round(mean_reciprocal_rank(results), 4)
    return row


def compare_retrievers(
    retrievers: dict[str, Retriever],
    dataset: list[dict],
    ks: tuple[int, ...] = (5, 10),
) -> pd.DataFrame:

    rows = [
        evaluate_retriever(name, fn, dataset, ks)
        for name, fn in retrievers.items()
    ]
    return pd.DataFrame(rows)


def save_report(df: pd.DataFrame, output_dir: str | Path = "evaluation/reports") -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "retrieval_comparison.csv"
    df.to_csv(path, index=False)
    return path