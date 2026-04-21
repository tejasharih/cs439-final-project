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
from final_project.data import ISSUE_PHRASES, make_dataset, make_noisy_dataset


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


def _run_single_dataset(
    docs: list[str],
    labels: list[str],
    dataset_name: str,
) -> dict[str, pd.DataFrame]:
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
        row = evaluate_variant(
            name=name,
            train_docs=[fn(text) for text in train_docs],
            test_docs=[fn(text) for text in test_docs],
            train_labels=train_labels,
            test_labels=test_labels,
        )
        row["dataset"] = dataset_name
        rows.append(row)
    results_df = pd.DataFrame(rows)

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
                    "dataset": dataset_name,
                    "method": name,
                    "budget": budget,
                    "avg_tokens": row["avg_tokens"],
                    "accuracy": row["accuracy"],
                    "macro_f1": row["macro_f1"],
                }
            )
    budget_df = pd.DataFrame(budget_rows)

    examples = []
    for idx in range(min(3, len(test_docs))):
        text = test_docs[idx]
        examples.append(
            {
                "dataset": dataset_name,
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

    summary_df = pd.DataFrame(
        [
            {
                "dataset": dataset_name,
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

    return {
        "main_results": results_df,
        "budget_sweep": budget_df,
        "summary": summary_df,
        "examples": examples_df,
    }


def run_experiment(results_dir: Path) -> dict[str, pd.DataFrame]:
    results_dir.mkdir(parents=True, exist_ok=True)

    dataset_builders = {
        "late_signal": make_dataset,
        "noisy_mixed": make_noisy_dataset,
    }

    outputs_by_dataset: dict[str, dict[str, pd.DataFrame]] = {}
    for dataset_name, builder in dataset_builders.items():
        docs, labels = builder()
        outputs_by_dataset[dataset_name] = _run_single_dataset(docs, labels, dataset_name)

    main_results = pd.concat(
        [payload["main_results"] for payload in outputs_by_dataset.values()],
        ignore_index=True,
    )
    budget_sweep = pd.concat(
        [payload["budget_sweep"] for payload in outputs_by_dataset.values()],
        ignore_index=True,
    )
    summary = pd.concat(
        [payload["summary"] for payload in outputs_by_dataset.values()],
        ignore_index=True,
    )
    examples = pd.concat(
        [payload["examples"] for payload in outputs_by_dataset.values()],
        ignore_index=True,
    )

    main_results.to_csv(results_dir / "token_results.csv", index=False)
    budget_sweep.to_csv(results_dir / "token_budget_sweep.csv", index=False)
    summary.to_csv(results_dir / "token_summary.csv", index=False)
    examples.to_csv(results_dir / "token_examples.csv", index=False)

    for dataset_name in dataset_builders:
        outputs = outputs_by_dataset[dataset_name]
        outputs["main_results"].to_csv(results_dir / f"{dataset_name}_results.csv", index=False)
        outputs["budget_sweep"].to_csv(results_dir / f"{dataset_name}_budget_sweep.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    datasets = list(dataset_builders)
    x_positions = list(range(len(datasets)))
    width = 0.18
    variant_order = ["Full Text", "Head-12", "Tail-12", "Keyword-12"]
    colors = ["#5B8FF9", "#C2C8D5", "#61DDAA", "#F6BD16"]
    for idx, (variant, color) in enumerate(zip(variant_order, colors)):
        values = []
        for dataset_name in datasets:
            row = main_results[
                (main_results["dataset"] == dataset_name)
                & (main_results["variant"] == variant)
            ].iloc[0]
            values.append(float(row["accuracy"]))
        shifted = [x + (idx - 1.5) * width for x in x_positions]
        ax.bar(shifted, values, width=width, label=variant, color=color)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(datasets)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Compression Strategy Accuracy Across Benchmarks")
    ax.legend()
    fig.tight_layout()
    fig.savefig(results_dir / "token_accuracy_chart.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, dataset_name in zip(axes, datasets):
        dataset_df = budget_sweep[budget_sweep["dataset"] == dataset_name]
        for method, color in [("Head", "#C2C8D5"), ("Tail", "#61DDAA"), ("Keyword", "#F6BD16")]:
            df = dataset_df[dataset_df["method"] == method]
            ax.plot(df["budget"], df["accuracy"], marker="o", linewidth=2, label=method, color=color)
        ax.set_title(dataset_name)
        ax.set_xlabel("Token Budget")
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("Accuracy")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(results_dir / "token_budget_curve.png", dpi=200)
    plt.close(fig)

    return {
        "main_results": main_results,
        "budget_sweep": budget_sweep,
        "summary": summary,
        "examples": examples,
    }
