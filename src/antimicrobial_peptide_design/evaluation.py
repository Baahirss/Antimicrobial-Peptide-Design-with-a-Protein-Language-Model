"""Metrics, confidence intervals and comparison tables.

Three decisions govern this module.

The primary metric is PR-AUC rather than ROC-AUC. The datasets in this project
are balanced by construction, at one or three presumed negatives per positive,
and that balance is an artefact of the sampling rather than a property of the
world. Under a realistic prevalence, where antimicrobial peptides are a small
minority of all short peptides, ROC-AUC flatters a classifier because the large
true-negative count inflates specificity. PR-AUC responds to the positive class
directly and degrades visibly as prevalence falls, so it is the honest headline.
Both are reported, because ROC-AUC is what the published comparisons quote.

Every point estimate is reported with an interval. A single accuracy figure on a
test set of a few hundred sequences carries a sampling error wide enough to
swallow most of the differences this project is trying to measure, so a
difference without an interval is not evidence of anything. Intervals come from
the bootstrap percentile method over the test set, which makes no distributional
assumption and needs no closed form for metrics like PR-AUC.

Thresholded metrics are reported at a stated threshold rather than silently at
0.5. Accuracy, precision, recall and F1 all depend on where the decision
boundary is placed, and 0.5 is only meaningful when the training prevalence
matches the deployment prevalence, which here it does not.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.metrics import average_precision_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import f1_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import roc_auc_score

from . import config


class EvaluationError(RuntimeError):
    """Raised when a set of predictions cannot be evaluated."""


# The decision threshold used for the thresholded metrics. It is stated
# explicitly rather than assumed, and reported alongside the metrics it affects.
DEFAULT_DECISION_THRESHOLD = 0.5


def validate_predictions(true_labels, predicted_scores):
    # Checks that a set of predictions can be evaluated before any metric is computed.
    true_labels = np.asarray(true_labels)
    predicted_scores = np.asarray(predicted_scores, dtype=float)

    if len(true_labels) != len(predicted_scores):
        raise EvaluationError(
            "There are " + str(len(true_labels)) + " labels but "
            + str(len(predicted_scores)) + " predicted scores. Every sequence "
            "needs exactly one score, so check that the predictions were not "
            "filtered or reordered after the labels were taken."
        )

    if len(true_labels) == 0:
        raise EvaluationError(
            "There is nothing to evaluate: the label array is empty. This "
            "usually means the test partition came out empty, which the split "
            "step should have reported first."
        )

    distinct_labels = set(np.unique(true_labels).tolist())

    if not distinct_labels.issubset({0, 1}):
        raise EvaluationError(
            "The labels contain values other than 0 and 1: "
            + str(sorted(distinct_labels)) + ". This module evaluates binary "
            "classification only, with 1 for the antimicrobial class."
        )

    return true_labels, predicted_scores


def calculate_metrics(true_labels, predicted_scores, decision_threshold=DEFAULT_DECISION_THRESHOLD):
    # Computes every metric the project reports for one set of predictions.
    true_labels, predicted_scores = validate_predictions(true_labels, predicted_scores)

    distinct_labels = set(np.unique(true_labels).tolist())

    # ROC-AUC and PR-AUC are undefined when only one class is present. That
    # happens in bootstrap resamples of a small test set, so it is reported as a
    # missing value rather than raised as an error.
    if len(distinct_labels) < 2:
        roc_auc = float("nan")
        pr_auc = float("nan")
    else:
        roc_auc = float(roc_auc_score(true_labels, predicted_scores))
        pr_auc = float(average_precision_score(true_labels, predicted_scores))

    predicted_labels = (predicted_scores >= decision_threshold).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "precision": float(precision_score(true_labels, predicted_labels, zero_division=0)),
        "recall": float(recall_score(true_labels, predicted_labels, zero_division=0)),
        "f1": float(f1_score(true_labels, predicted_labels, zero_division=0)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }

    return metrics


def calculate_confusion_counts(true_labels, predicted_scores, decision_threshold=DEFAULT_DECISION_THRESHOLD):
    # Returns the four confusion matrix counts at the stated decision threshold.
    true_labels, predicted_scores = validate_predictions(true_labels, predicted_scores)

    predicted_labels = (predicted_scores >= decision_threshold).astype(int)

    matrix = confusion_matrix(true_labels, predicted_labels, labels=[0, 1])

    counts = {
        "true_negative": int(matrix[0, 0]),
        "false_positive": int(matrix[0, 1]),
        "false_negative": int(matrix[1, 0]),
        "true_positive": int(matrix[1, 1]),
    }

    return counts


def bootstrap_confidence_intervals(true_labels, predicted_scores, iterations=None, confidence_level=None, random_seed=None, decision_threshold=DEFAULT_DECISION_THRESHOLD):
    # Estimates a percentile confidence interval for each metric by resampling the test set.
    #
    # The test set is resampled with replacement, the metrics are recomputed on
    # each resample, and the interval is read off the percentiles of that
    # distribution. This makes no assumption about the shape of the sampling
    # distribution, which matters for PR-AUC in particular, where no usable
    # closed form exists.
    true_labels, predicted_scores = validate_predictions(true_labels, predicted_scores)

    if iterations is None:
        iterations = config.BOOTSTRAP_ITERATIONS

    if confidence_level is None:
        confidence_level = config.CONFIDENCE_INTERVAL_LEVEL

    if random_seed is None:
        random_seed = config.RANDOM_SEED

    if confidence_level <= 0 or confidence_level >= 1:
        raise EvaluationError(
            "The confidence level must lie strictly between 0 and 1, but it is "
            + str(confidence_level) + ". For a 95% interval, pass 0.95."
        )

    generator = np.random.default_rng(random_seed)
    sample_count = len(true_labels)

    collected_metrics = {}

    for metric_name in config.EVALUATION_METRICS:
        collected_metrics[metric_name] = []

    for iteration in range(iterations):
        indices = generator.integers(0, sample_count, size=sample_count)
        resampled_labels = true_labels[indices]
        resampled_scores = predicted_scores[indices]

        resample_metrics = calculate_metrics(
            resampled_labels,
            resampled_scores,
            decision_threshold,
        )

        for metric_name in config.EVALUATION_METRICS:
            collected_metrics[metric_name].append(resample_metrics[metric_name])

    lower_percentile = 100.0 * (1.0 - confidence_level) / 2.0
    upper_percentile = 100.0 - lower_percentile

    intervals = {}

    for metric_name in config.EVALUATION_METRICS:
        values = np.asarray(collected_metrics[metric_name], dtype=float)
        usable_values = values[~np.isnan(values)]

        if len(usable_values) == 0:
            # Every resample was single-class, which only happens on a test set
            # too small or too skewed to support an interval at all.
            intervals[metric_name] = {
                "lower": float("nan"),
                "upper": float("nan"),
                "usable_resamples": 0,
            }

            continue

        intervals[metric_name] = {
            "lower": float(np.percentile(usable_values, lower_percentile)),
            "upper": float(np.percentile(usable_values, upper_percentile)),
            "usable_resamples": int(len(usable_values)),
        }

    return intervals


def evaluate_predictions(true_labels, predicted_scores, decision_threshold=DEFAULT_DECISION_THRESHOLD, random_seed=None):
    # Produces the full evaluation record for one set of predictions.
    point_estimates = calculate_metrics(true_labels, predicted_scores, decision_threshold)
    confusion_counts = calculate_confusion_counts(true_labels, predicted_scores, decision_threshold)

    intervals = bootstrap_confidence_intervals(
        true_labels,
        predicted_scores,
        random_seed=random_seed,
        decision_threshold=decision_threshold,
    )

    true_labels = np.asarray(true_labels)

    record = {
        "test_set_size": int(len(true_labels)),
        "positive_count": int((true_labels == 1).sum()),
        "negative_count": int((true_labels == 0).sum()),
        "decision_threshold": decision_threshold,
        "confidence_level": config.CONFIDENCE_INTERVAL_LEVEL,
        "bootstrap_iterations": config.BOOTSTRAP_ITERATIONS,
        "point_estimates": point_estimates,
        "confidence_intervals": intervals,
        "confusion_counts": confusion_counts,
    }

    return record


def summarise_across_seeds(records_by_seed):
    # Reports the mean and spread of each metric across repeated runs with different seeds.
    #
    # Repeating a run with a different seed changes the negative sample, the
    # split and the model initialisation. The spread across seeds therefore
    # measures something the bootstrap interval cannot: how much of a result
    # depends on choices that were arbitrary.
    if len(records_by_seed) == 0:
        raise EvaluationError(
            "No per-seed results were given, so there is nothing to summarise. "
            "Check that the training loop actually ran for at least one seed."
        )

    summary = {}

    for metric_name in config.EVALUATION_METRICS:
        values = []

        for seed in sorted(records_by_seed.keys()):
            record = records_by_seed[seed]
            values.append(record["point_estimates"][metric_name])

        values = np.asarray(values, dtype=float)
        usable_values = values[~np.isnan(values)]

        if len(usable_values) == 0:
            summary[metric_name] = {
                "mean": float("nan"),
                "standard_deviation": float("nan"),
                "minimum": float("nan"),
                "maximum": float("nan"),
                "seeds": 0,
            }

            continue

        # A sample standard deviation needs at least two values. With one seed
        # the spread is reported as zero rather than as a missing value,
        # because there genuinely is no variation to report.
        if len(usable_values) > 1:
            standard_deviation = float(np.std(usable_values, ddof=1))
        else:
            standard_deviation = 0.0

        summary[metric_name] = {
            "mean": float(np.mean(usable_values)),
            "standard_deviation": standard_deviation,
            "minimum": float(np.min(usable_values)),
            "maximum": float(np.max(usable_values)),
            "seeds": int(len(usable_values)),
        }

    return summary


def format_metric_with_interval(point_estimate, interval, decimal_places=3):
    # Formats one metric as a point estimate followed by its interval, for a results table.
    if np.isnan(point_estimate):
        return "not defined"

    pattern = "%." + str(decimal_places) + "f"
    formatted = pattern % point_estimate

    if interval is None:
        return formatted

    if np.isnan(interval["lower"]):
        return formatted

    formatted = (
        formatted + " ["
        + (pattern % interval["lower"]) + ", "
        + (pattern % interval["upper"]) + "]"
    )

    return formatted


def build_comparison_table(records_by_name, metric_names=None, decimal_places=3):
    # Builds a Markdown table comparing several models or configurations.
    if metric_names is None:
        metric_names = config.EVALUATION_METRICS

    if len(records_by_name) == 0:
        raise EvaluationError(
            "No results were given, so there is no table to build. Check that "
            "the evaluation step produced at least one record."
        )

    header_cells = ["Model"]

    for metric_name in metric_names:
        header_cells.append(metric_name.replace("_", "-").upper())

    lines = []
    lines.append("| " + " | ".join(header_cells) + " |")
    lines.append("|" + ("---|" * len(header_cells)))

    for name in records_by_name.keys():
        record = records_by_name[name]
        row_cells = [name]

        for metric_name in metric_names:
            point_estimate = record["point_estimates"][metric_name]
            interval = record["confidence_intervals"].get(metric_name)

            row_cells.append(
                format_metric_with_interval(point_estimate, interval, decimal_places)
            )

        lines.append("| " + " | ".join(row_cells) + " |")

    table = "\n".join(lines)

    return table


def write_evaluation_report(report_path, records_by_name, notes=None):
    # Writes every evaluation record to a single traceable file.
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "primary_metric": config.PRIMARY_METRIC,
        "primary_metric_rationale": (
            "The class balance in these datasets is an artefact of the negative "
            "sampling rather than a property of the world. PR-AUC responds to "
            "the positive class directly and is not inflated by the large "
            "true-negative count, so it is reported as the headline, with "
            "ROC-AUC alongside it for comparability with published results."
        ),
        "confidence_level": config.CONFIDENCE_INTERVAL_LEVEL,
        "bootstrap_iterations": config.BOOTSTRAP_ITERATIONS,
        "random_seed": config.RANDOM_SEED,
        "results": records_by_name,
    }

    if notes is not None:
        report["notes"] = notes

    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    return report
