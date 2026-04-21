# Project Summary

## Current Direction

Our current final project studies token optimization for budget-constrained text
classification.

The practical question is:

> If we only get a small token budget, how should we compress an input so we
> preserve the information needed for the task?

## Why This Is Better Than the Earlier Version

The project now includes two benchmarks instead of one:

1. `late_signal`
   The task-relevant phrase appears late in the message, which makes front
   truncation a weak baseline.

2. `noisy_mixed`
   The message includes distractor phrases and more variable placement of the
   true issue phrase, making the problem less artificial and more challenging.

This gives us a stronger story for the paper:

- one benchmark shows the core token-budget phenomenon clearly
- the second benchmark tests whether the method still works under noisier inputs

## Main Compression Strategies

- `Full Text`
- `Head-k`
- `Tail-k`
- `Keyword-k`

## Expected Project Value

This is useful as an ML final project because it connects:

- LLM cost and context-window constraints
- extractive compression
- downstream task accuracy
- controlled experimentation

## Best Next Extensions

- replace one synthetic benchmark with a real dataset
- compare more budgets or sentence-selection baselines
- test the same compression outputs with an LLM classifier
