from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cs439")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from final_project.compression import (
    build_token_scores,
    compress_head,
    compress_keyword,
    compress_tail,
)
from final_project.data import ISSUE_PHRASES, make_dataset


def evaluate_variant(
    name: str,
    train_docs: list[str],
    test_docs: list[str],
    train_labels: list[str],
    test_labels: list[str],
) -> dict[str, float | str]:
    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            ("clf", LogisticRegression(max_iter=2000)),
        ]
    )
    pipe.fit(train_docs, train_labels)
    preds = pipe.predict(test_docs)
    avg_tokens = sum(len(doc.split()) for doc in test_docs) / len(test_docs)
    return {
        "variant": name,
        "avg_tokens": round(avg_tokens, 2),
        "accuracy": round(accuracy_score(test_labels, preds), 4),
        "macro_f1": round(f1_score(test_labels, preds, average="macro"), 4),
    }


def run_experiment(results_dir: Path) -> dict[str, pd.DataFrame]:
    results_dir.mkdir(parents=True, exist_ok=True)

    docs, labels = make_dataset()
    train_docs, test_docs, train_labels, test_labels = train_test_split(
        docs,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    label_counts, label_token_counts = build_token_scores(train_docs, train_labels)
    label_list = sorted(ISSUE_PHRASES)

    variants = {
        "Full Text": lambda text: text,
        "Head-12": lambda text: compress_head(text, budget=12),
        "Tail-12": lambda text: compress_tail(text, budget=12),
        "Keyword-12": lambda text: compress_keyword(
            text,
            labels=label_list,
            label_counts=label_counts,
            label_token_counts=label_token_counts,
            budget=12,
        ),
    }

    rows: list[dict[str, float | str]] = []
    for name, fn in variants.items():
        rows.append(
            evaluate_variant(
                name=name,
                train_docs=[fn(text) for text in train_docs],
                test_docs=[fn(text) for text in test_docs],
                train_labels=train_labels,
                test_labels=test_labels,
            )
        )
    results_df = pd.DataFrame(rows)
    results_df.to_csv(results_dir / "token_results.csv", index=False)

    budget_rows: list[dict[str, float | int | str]] = []
    for budget in [8, 12, 16, 24]:
        budget_variants = {
            "Head": lambda text, b=budget: compress_head(text, budget=b),
            "Tail": lambda text, b=budget: compress_tail(text, budget=b),
            "Keyword": lambda text, b=budget: compress_keyword(
                text,
                labels=label_list,
                label_counts=label_counts,
                label_token_counts=label_token_counts,
                budget=b,
            ),
        }
        for name, fn in budget_variants.items():
            row = evaluate_variant(
                name=name,
                train_docs=[fn(text) for text in train_docs],
                test_docs=[fn(text) for text in test_docs],
                train_labels=train_labels,
                test_labels=test_labels,
            )
            budget_rows.append(
                {
                    "method": name,
                    "budget": budget,
                    "avg_tokens": row["avg_tokens"],
                    "accuracy": row["accuracy"],
                    "macro_f1": row["macro_f1"],
                }
            )
    budget_df = pd.DataFrame(budget_rows)
    budget_df.to_csv(results_dir / "token_budget_sweep.csv", index=False)

    summary_df = pd.DataFrame(
        [
            {
                "dataset_rows": len(docs),
                "train_rows": len(train_docs),
                "test_rows": len(test_docs),
                "classes": len(ISSUE_PHRASES),
                "full_text_avg_tokens": round(
                    sum(len(doc.split()) for doc in test_docs) / len(test_docs), 2
                ),
                "compressed_budget": 12,
            }
        ]
    )
    summary_df.to_csv(results_dir / "token_summary.csv", index=False)

    examples = []
    for idx in range(3):
        text = test_docs[idx]
        examples.append(
            {
                "label": test_labels[idx],
                "original": text,
                "head_12": compress_head(text, 12),
                "tail_12": compress_tail(text, 12),
                "keyword_12": compress_keyword(
                    text,
                    labels=label_list,
                    label_counts=label_counts,
                    label_token_counts=label_token_counts,
                    budget=12,
                ),
            }
        )
    examples_df = pd.DataFrame(examples)
    examples_df.to_csv(results_dir / "token_examples.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(results_df["variant"], results_df["accuracy"], color=["#5B8FF9", "#C2C8D5", "#61DDAA", "#F6BD16"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy Under Different Token Budgets")
    for idx, value in enumerate(results_df["accuracy"]):
        ax.text(idx, value + 0.02, f"{value:.3f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(results_dir / "token_accuracy_chart.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for method, color in [("Head", "#C2C8D5"), ("Tail", "#61DDAA"), ("Keyword", "#F6BD16")]:
        df = budget_df[budget_df["method"] == method]
        ax.plot(df["budget"], df["accuracy"], marker="o", linewidth=2, label=method, color=color)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Token Budget")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy vs. Token Budget")
    ax.legend()
    fig.tight_layout()
    fig.savefig(results_dir / "token_budget_curve.png", dpi=200)
    plt.close(fig)

    return {
        "main_results": results_df,
        "budget_sweep": budget_df,
        "summary": summary_df,
        "examples": examples_df,
    }
