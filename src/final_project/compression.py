from __future__ import annotations

from collections import Counter


def normalize(text: str) -> list[str]:
    return text.lower().replace(".", "").split()


def compress_head(text: str, budget: int = 12) -> str:
    return " ".join(normalize(text)[:budget])


def compress_tail(text: str, budget: int = 12) -> str:
    tokens = normalize(text)
    return " ".join(tokens[-budget:])


def build_token_scores(train_docs: list[str], train_labels: list[str]) -> tuple[Counter, Counter]:
    label_counts = Counter(train_labels)
    label_token_counts: Counter = Counter()
    for text, label in zip(train_docs, train_labels):
        for tok in set(normalize(text)):
            label_token_counts[(label, tok)] += 1
    return label_counts, label_token_counts


def token_score(
    token: str,
    labels: list[str],
    label_counts: Counter,
    label_token_counts: Counter,
) -> float:
    freqs = [label_token_counts[(label, token)] / label_counts[label] for label in labels]
    best = max(freqs)
    others = sum(freqs) - best
    return best - others / max(len(freqs) - 1, 1)


def compress_keyword(
    text: str,
    labels: list[str],
    label_counts: Counter,
    label_token_counts: Counter,
    budget: int = 12,
) -> str:
    tokens = normalize(text)
    ranked = sorted(
        [
            (token_score(tok, labels, label_counts, label_token_counts), idx, tok)
            for idx, tok in enumerate(tokens)
        ],
        key=lambda item: (-item[0], item[1]),
    )
    kept = sorted(ranked[:budget], key=lambda item: item[1])
    return " ".join(tok for _, _, tok in kept)
