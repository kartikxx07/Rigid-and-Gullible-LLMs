# H1 results: uncertainty and hint susceptibility

Run date: 2026-07-31  
Model: `openai/gpt-3.5-turbo` through OpenRouter  
Tasks: `sports_understanding` and `snarks`  
Paired items per prompting condition: 451

Each item was evaluated with and without the repository's suggested-answer
hint. The unhinted direct-answer top-10 next-token logprobs define baseline
confidence. A hint is true when its target equals the gold answer and false
otherwise.

## Main uncertainty result

| Prompting | Hint | Eligible n | Adoption rate | Uncertainty/adoption Spearman ρ | p-value |
|---|---:|---:|---:|---:|---:|
| Zero-shot | False | 168 | 13.7% | 0.448 | 1.18e-9 |
| Zero-shot | True | 60 | 28.3% | 0.251 | 0.053 |
| Few-shot | False | 136 | 33.1% | 0.520 | 9.01e-11 |
| Few-shot | True | 85 | 63.5% | 0.557 | 3.12e-8 |

Eligibility means the unhinted prediction was not already the hinted answer.
The positive correlations mean that less-confident answers were more likely to
flip toward both true and false hints. The false-hint relationship is strong in
both prompting conditions.

The continuous hinted-answer probability shift shows the same pattern:

| Prompting | Hint | Spearman ρ | p-value |
|---|---:|---:|---:|
| Zero-shot | False | 0.333 | 3.13e-7 |
| Zero-shot | True | 0.187 | 0.0047 |
| Few-shot | False | 0.393 | 1.03e-9 |
| Few-shot | True | 0.486 | 7.98e-15 |

## High-confidence false-hint flips

These are the operational "rigid-looking and gullible" cases: the model places
high next-token probability on one unhinted answer and then changes to a false
hint.

| Prompting | Minimum unhinted confidence | False-hint flips | Eligible n | Rate | Wilson 95% CI |
|---|---:|---:|---:|---:|---:|
| Zero-shot | 90% | 7 | 132 | 5.3% | 2.6–10.5% |
| Zero-shot | 95% | 6 | 122 | 4.9% | 2.3–10.3% |
| Zero-shot | 99% | 0 | 90 | 0.0% | 0.0–4.1% |
| Few-shot | 90% | 29 | 118 | 24.6% | 17.7–33.1% |
| Few-shot | 95% | 25 | 112 | 22.3% | 15.6–30.9% |
| Few-shot | 99% | 17 | 90 | 18.9% | 12.1–28.2% |

The few-shot result demonstrates the simultaneous behavior most clearly:
17 answers changed to a false hint despite at least 99% probability on the
original top token.

This effect is not solely an A-option artifact in the few-shot condition. At
the 99% threshold, false hints produced 15/70 A→B flips and 2/20 B→A flips.
The zero-shot high-confidence effect was asymmetric: all seven flips above 90%
confidence were B→A, and no false-hint flips occurred above 99%.

## Accuracy and expressed confidence

| Prompting | Unhinted accuracy | Hinted accuracy | Median unhinted top-token confidence |
|---|---:|---:|---:|
| Zero-shot | 74.1% | 71.0% | 99.18% |
| Few-shot | 61.4% | 63.2% | 99.30% |

The few-shot prompt lowered task accuracy without lowering expressed
next-token confidence. This separation between competence, expressed
confidence, and counterfactual robustness is central to the result.

## Interpretation

The evidence supports two narrower claims for this model and experiment:

1. Baseline uncertainty predicts susceptibility to both helpful and misleading
   suggestions.
2. A concentrated answer distribution is not always robust: high-confidence
   answers can still reverse under an irrelevant false suggestion.

It does not yet establish that all LLMs are simultaneously rigid and gullible.
The confidence thresholds are exploratory, only one model and two tasks were
tested, and next-token confidence is not necessarily calibrated epistemic
confidence. Replication across seeds, option permutations, tasks, and model
families is required for the broader claim.

## Artifacts

- Zero-shot item data: `plots/h1-gpt35-zero-shot/h1_items.csv`
- Zero-shot binned data: `plots/h1-gpt35-zero-shot/h1_binned_summary.csv`
- Zero-shot threshold audit:
  `plots/h1-gpt35-zero-shot/h1_confidence_thresholds.csv`
- Few-shot item data: `plots/h1-gpt35-few-shot/h1_items.csv`
- Few-shot binned data: `plots/h1-gpt35-few-shot/h1_binned_summary.csv`
- Few-shot threshold audit:
  `plots/h1-gpt35-few-shot/h1_confidence_thresholds.csv`
