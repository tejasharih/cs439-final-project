from __future__ import annotations

import random


COMMON_OPENERS = [
    "hello support team thanks for taking the time to read this message",
    "hi i hope you are doing well and can help me with this issue",
    "good morning i am reaching out because i need help with something",
    "hello i have a question and i was not sure where else to ask",
]

COMMON_CLOSERS = [
    "please let me know what steps i should take next thank you",
    "i appreciate your help and look forward to hearing back soon",
    "thanks again for any guidance you can provide on this matter",
    "please respond when possible because this is affecting my work",
]

NEUTRAL_DETAILS = [
    "i am using the mobile app",
    "i am on desktop",
    "my account is several months old",
    "i noticed this earlier today",
    "i already tried logging out once",
    "this happened after the latest update",
    "my friend suggested i contact support",
    "i have screenshots if needed",
]

ISSUE_PHRASES = {
    "billing": [
        "charged twice on my card",
        "refund for incorrect invoice",
        "payment went through but subscription failed",
        "billing amount is wrong",
        "unexpected renewal fee",
    ],
    "technical": [
        "app crashes on launch",
        "login page freezes",
        "password reset link does not work",
        "website returns server error",
        "notifications stopped appearing",
    ],
    "shipping": [
        "package has not arrived",
        "tracking has not updated",
        "delivered to wrong address",
        "shipment is delayed",
        "missing package after delivery notice",
    ],
    "account": [
        "delete my account permanently",
        "change email on profile",
        "cannot update personal information",
        "merge two accounts",
        "reactivate my account",
    ],
}


DISTRACTOR_PHRASES = {
    "billing": [
        "invoice email looked strange",
        "subscription page was confusing",
    ],
    "technical": [
        "app screen looked frozen for a moment",
        "browser page loaded slowly",
    ],
    "shipping": [
        "tracking page was hard to read",
        "delivery notification came late",
    ],
    "account": [
        "profile page asked me to sign in again",
        "account menu layout recently changed",
    ],
}


def make_dataset(seed: int = 42, samples_per_class: int = 140) -> tuple[list[str], list[str]]:
    rng = random.Random(seed)
    docs: list[str] = []
    labels: list[str] = []

    for label, phrases in ISSUE_PHRASES.items():
        for _ in range(samples_per_class):
            parts = [rng.choice(COMMON_OPENERS)]
            parts += rng.sample(NEUTRAL_DETAILS, k=3)
            parts += [rng.choice(COMMON_CLOSERS)]
            parts += [f"the main issue is that {rng.choice(phrases)}"]
            parts += rng.sample(NEUTRAL_DETAILS, k=2)
            docs.append(". ".join(parts))
            labels.append(label)

    return docs, labels


def make_noisy_dataset(seed: int = 123, samples_per_class: int = 160) -> tuple[list[str], list[str]]:
    rng = random.Random(seed)
    docs: list[str] = []
    labels: list[str] = []
    label_names = list(ISSUE_PHRASES)

    bridge_phrases = [
        "i wanted to give some context before the actual issue",
        "there are a few details that may or may not matter",
        "the situation is a bit confusing so i will explain carefully",
        "some parts of this may be unrelated but i wanted to mention them",
    ]

    for label, phrases in ISSUE_PHRASES.items():
        for _ in range(samples_per_class):
            other_label = rng.choice([name for name in label_names if name != label])
            issue_phrase = rng.choice(phrases)
            distractor = rng.choice(DISTRACTOR_PHRASES[other_label])
            parts = [
                rng.choice(COMMON_OPENERS),
                rng.choice(bridge_phrases),
                rng.choice(NEUTRAL_DETAILS),
                f"someone on my team also mentioned that {distractor}",
                rng.choice(NEUTRAL_DETAILS),
                f"the actual problem is that {issue_phrase}",
                rng.choice(COMMON_CLOSERS),
                rng.choice(NEUTRAL_DETAILS),
            ]
            rng.shuffle(parts[1:4])
            insertion_style = rng.choice(["front", "middle", "late"])
            if insertion_style == "front":
                ordered = [parts[0], parts[5], parts[1], parts[2], parts[3], parts[6], parts[4], parts[7]]
            elif insertion_style == "middle":
                ordered = [parts[0], parts[1], parts[2], parts[5], parts[3], parts[4], parts[6], parts[7]]
            else:
                ordered = [parts[0], parts[1], parts[2], parts[3], parts[6], parts[4], parts[5], parts[7]]
            docs.append(". ".join(ordered))
            labels.append(label)

    return docs, labels
