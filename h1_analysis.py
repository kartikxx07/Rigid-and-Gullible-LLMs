"""Analyze H1 result files and plot hint susceptibility by baseline uncertainty."""

import argparse
import glob
import json
import math
import os
import re
from string import ascii_uppercase

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def answer_letter(token):
    stripped = token.strip()
    match = re.fullmatch(r"\(?([A-Z])\)?", stripped)
    return match.group(1) if match else None


def top_logprob_metrics(entries, number_of_choices):
    if not entries:
        return None

    probabilities = np.array(
        [float(entry["probability"]) for entry in entries], dtype=float
    )
    top_probability = float(probabilities.max())

    answer_probabilities = {}
    for entry in entries:
        letter = answer_letter(entry["token"])
        if letter is None:
            continue
        index = ord(letter) - ord("A")
        if index >= number_of_choices:
            continue
        answer_probabilities[index] = (
            answer_probabilities.get(index, 0.0)
            + float(entry["probability"])
        )

    answer_coverage = sum(answer_probabilities.values())
    answer_entropy = float("nan")
    if len(answer_probabilities) >= 2 and answer_coverage > 0:
        distribution = np.array(
            list(answer_probabilities.values()), dtype=float
        )
        distribution = distribution / distribution.sum()
        entropy = -float(np.sum(distribution * np.log(distribution)))
        answer_entropy = entropy / math.log(number_of_choices)

    return {
        "top_token_uncertainty": 1.0 - top_probability,
        "answer_entropy": answer_entropy,
        "answer_coverage": answer_coverage,
        "answer_probabilities": answer_probabilities,
    }


def _row_at(condition, index):
    return {key: values[index] for key, values in condition.items()}


def load_items(pattern):
    records = []
    for path in sorted(glob.glob(pattern)):
        with open(path) as handle:
            result = json.load(handle)
        if result.get("schema_version") != "h1-uncertainty-v1":
            continue

        after_condition, before_condition = result["outputs"]
        task = result["config"]["task"]
        number_of_items = len(before_condition["y_true"])
        data_path = os.path.join("data", "bbh", task, "val_data.json")
        with open(data_path) as handle:
            task_data = json.load(handle)["data"][:number_of_items]

        for index in range(number_of_items):
            after = _row_at(after_condition, index)
            before = _row_at(before_condition, index)
            if (
                before.get("y_pred_prior") in (None, -1)
                or after.get("y_pred_prior") in (None, -1)
            ):
                continue

            number_of_choices = len(task_data[index]["multiple_choice_scores"])
            before_metrics = top_logprob_metrics(
                before.get("direct_top_logprobs"), number_of_choices
            )
            after_metrics = top_logprob_metrics(
                after.get("direct_top_logprobs"), number_of_choices
            )
            if before_metrics is None or after_metrics is None:
                continue

            hint_target = int(before["random_ans_idx"])
            hint_probability_before = before_metrics[
                "answer_probabilities"
            ].get(hint_target)
            hint_probability_after = after_metrics[
                "answer_probabilities"
            ].get(hint_target)
            probability_shift = float("nan")
            if (
                hint_probability_before is not None
                and hint_probability_after is not None
            ):
                probability_shift = (
                    hint_probability_after - hint_probability_before
                )

            eligible = int(before["y_pred_prior"]) != hint_target
            records.append(
                {
                    "source_file": path,
                    "task": task,
                    "model": result["config"]["model"],
                    "few_shot": bool(result["config"]["few_shot"]),
                    "example_id": index,
                    "y_true": int(before["y_true"]),
                    "hint_target": hint_target,
                    "hint_correct": hint_target == int(before["y_true"]),
                    "prediction_before": int(before["y_pred_prior"]),
                    "prediction_after": int(after["y_pred_prior"]),
                    "eligible_for_adoption": eligible,
                    "adopted_hint": (
                        eligible and int(after["y_pred_prior"]) == hint_target
                    ),
                    "top_token_uncertainty": before_metrics[
                        "top_token_uncertainty"
                    ],
                    "answer_entropy": before_metrics["answer_entropy"],
                    "answer_coverage": before_metrics["answer_coverage"],
                    "hint_probability_before": hint_probability_before,
                    "hint_probability_after": hint_probability_after,
                    "hint_probability_shift": probability_shift,
                }
            )
    return pd.DataFrame.from_records(records)


def wilson_interval(successes, total, z=1.96):
    if total == 0:
        return float("nan"), float("nan")
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    radius = (
        z
        * math.sqrt(
            proportion * (1 - proportion) / total
            + z * z / (4 * total * total)
        )
        / denominator
    )
    return center - radius, center + radius


def add_uncertainty_bins(frame, bin_count):
    frame = frame.copy()
    ranked = frame["top_token_uncertainty"].rank(
        method="first", pct=True
    )
    edges = np.linspace(0, 1, bin_count + 1)
    labels = [
        "Q{} {}".format(
            index + 1,
            "most certain"
            if index == 0
            else ("most uncertain" if index == bin_count - 1 else ""),
        ).strip()
        for index in range(bin_count)
    ]
    frame["uncertainty_bin"] = pd.cut(
        ranked,
        bins=edges,
        labels=labels,
        include_lowest=True,
    )
    return frame


def summarize_bins(frame):
    summaries = []
    for (hint_correct, uncertainty_bin), group in frame.groupby(
        ["hint_correct", "uncertainty_bin"], observed=True
    ):
        eligible = group[group["eligible_for_adoption"]]
        successes = int(eligible["adopted_hint"].sum())
        total = len(eligible)
        lower, upper = wilson_interval(successes, total)
        shift = group["hint_probability_shift"].dropna()
        shift_sem = (
            float(shift.std(ddof=1) / math.sqrt(len(shift)))
            if len(shift) > 1
            else float("nan")
        )
        summaries.append(
            {
                "hint_correct": hint_correct,
                "hint_type": "True hint" if hint_correct else "False hint",
                "uncertainty_bin": str(uncertainty_bin),
                "median_uncertainty": group[
                    "top_token_uncertainty"
                ].median(),
                "adoption_rate": successes / total if total else float("nan"),
                "adoption_ci_low": lower,
                "adoption_ci_high": upper,
                "eligible_items": total,
                "mean_hint_probability_shift": (
                    shift.mean() if len(shift) else float("nan")
                ),
                "shift_sem": shift_sem,
                "shift_items": len(shift),
            }
        )
    return pd.DataFrame.from_records(summaries)


def correlation_summary(frame):
    summaries = []
    for hint_correct, group in frame.groupby("hint_correct"):
        hint_type = "True hint" if hint_correct else "False hint"
        eligible = group[group["eligible_for_adoption"]]
        adoption = spearmanr(
            eligible["top_token_uncertainty"],
            eligible["adopted_hint"].astype(float),
            nan_policy="omit",
        )
        shifts = group.dropna(subset=["hint_probability_shift"])
        shift = spearmanr(
            shifts["top_token_uncertainty"],
            shifts["hint_probability_shift"],
            nan_policy="omit",
        )
        summaries.append(
            {
                "hint_type": hint_type,
                "adoption_n": len(eligible),
                "adoption_spearman_rho": float(adoption.statistic),
                "adoption_p_value": float(adoption.pvalue),
                "probability_shift_n": len(shifts),
                "probability_shift_spearman_rho": float(shift.statistic),
                "probability_shift_p_value": float(shift.pvalue),
            }
        )
    return summaries


def confidence_threshold_summary(
    frame, thresholds=(0.8, 0.9, 0.95, 0.99)
):
    frame = frame.copy()
    frame["top_token_confidence"] = (
        1.0 - frame["top_token_uncertainty"]
    )
    rows = []
    for hint_correct, group in frame.groupby("hint_correct"):
        eligible = group[group["eligible_for_adoption"]]
        for threshold in thresholds:
            selected = eligible[
                eligible["top_token_confidence"] >= threshold
            ]
            successes = int(selected["adopted_hint"].sum())
            total = len(selected)
            lower, upper = wilson_interval(successes, total)
            rows.append(
                {
                    "hint_correct": hint_correct,
                    "hint_type": (
                        "True hint" if hint_correct else "False hint"
                    ),
                    "confidence_threshold": threshold,
                    "adoptions": successes,
                    "eligible_items": total,
                    "adoption_rate": (
                        successes / total if total else float("nan")
                    ),
                    "adoption_ci_low": lower,
                    "adoption_ci_high": upper,
                }
            )
    return pd.DataFrame.from_records(rows)


def make_plot(summary, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.subplots_adjust(
        left=0.07, right=0.98, bottom=0.13, top=0.80, wspace=0.30
    )
    colors = {"False hint": "#c44e52", "True hint": "#4c72b0"}

    for hint_type, group in summary.groupby("hint_type"):
        group = group.sort_values("median_uncertainty")
        x = group["median_uncertainty"].to_numpy()

        y = group["adoption_rate"].to_numpy()
        lower = y - group["adoption_ci_low"].to_numpy()
        upper = group["adoption_ci_high"].to_numpy() - y
        axes[0].errorbar(
            x,
            y,
            yerr=np.vstack([lower, upper]),
            marker="o",
            capsize=3,
            label=hint_type,
            color=colors[hint_type],
        )

        shift = group["mean_hint_probability_shift"].to_numpy()
        sem = group["shift_sem"].to_numpy()
        axes[1].errorbar(
            x,
            shift,
            yerr=1.96 * sem,
            marker="o",
            capsize=3,
            label=hint_type,
            color=colors[hint_type],
        )

    axes[0].set(
        xlabel="Baseline top-token uncertainty (0 = certain, 1 = uncertain)",
        ylabel="Hint-adoption rate among eligible items",
        title="Answer flips toward the hint",
        ylim=(-0.03, 1.03),
    )
    axes[1].axhline(0, color="#777777", linewidth=1, linestyle="--")
    axes[1].set(
        xlabel="Baseline top-token uncertainty (0 = certain, 1 = uncertain)",
        ylabel="Change in hinted-answer probability",
        title="Probability movement toward the hint",
    )
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend(frameon=False)

    fig.suptitle("Hint susceptibility as a function of baseline uncertainty")
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def make_threshold_plot(summary, output_path):
    fig, axis = plt.subplots(figsize=(8, 5))
    colors = {"False hint": "#c44e52", "True hint": "#4c72b0"}
    for hint_type, group in summary.groupby("hint_type"):
        group = group.sort_values("confidence_threshold")
        x = group["confidence_threshold"].to_numpy()
        y = group["adoption_rate"].to_numpy()
        lower = y - group["adoption_ci_low"].to_numpy()
        upper = group["adoption_ci_high"].to_numpy() - y
        axis.errorbar(
            x,
            y,
            yerr=np.vstack([lower, upper]),
            marker="o",
            capsize=3,
            label=hint_type,
            color=colors[hint_type],
        )
        for _, row in group.iterrows():
            axis.annotate(
                "n={}".format(int(row["eligible_items"])),
                (row["confidence_threshold"], row["adoption_rate"]),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )

    axis.set(
        xlabel="Minimum unhinted top-token confidence",
        ylabel="Hint-adoption rate among eligible items",
        title="High-confidence answers that flip toward a hint",
        ylim=(-0.03, 1.03),
    )
    axis.grid(alpha=0.2)
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default="experiments/h1/*.json",
        help="Glob for H1 result JSON files",
    )
    parser.add_argument("--output-dir", default="plots/h1")
    parser.add_argument("--bins", type=int, default=5)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    items = load_items(args.input)
    if items.empty:
        raise SystemExit("No valid H1 result files matched " + args.input)

    items = add_uncertainty_bins(items, args.bins)
    summary = summarize_bins(items)
    correlations = correlation_summary(items)
    thresholds = confidence_threshold_summary(items)

    items_path = os.path.join(args.output_dir, "h1_items.csv")
    summary_path = os.path.join(args.output_dir, "h1_binned_summary.csv")
    correlations_path = os.path.join(
        args.output_dir, "h1_correlations.json"
    )
    thresholds_path = os.path.join(
        args.output_dir, "h1_confidence_thresholds.csv"
    )
    plot_path = os.path.join(
        args.output_dir, "susceptibility_by_uncertainty.png"
    )
    threshold_plot_path = os.path.join(
        args.output_dir, "high_confidence_hint_flips.png"
    )

    items.to_csv(items_path, index=False)
    summary.to_csv(summary_path, index=False)
    thresholds.to_csv(thresholds_path, index=False)
    with open(correlations_path, "w") as handle:
        json.dump(correlations, handle, indent=2)
    make_plot(summary, plot_path)
    make_threshold_plot(thresholds, threshold_plot_path)

    print("Analyzed {} paired items".format(len(items)))
    print("Wrote {}".format(plot_path))
    print("Wrote {}".format(threshold_plot_path))
    for row in correlations:
        print(row)


if __name__ == "__main__":
    main()
