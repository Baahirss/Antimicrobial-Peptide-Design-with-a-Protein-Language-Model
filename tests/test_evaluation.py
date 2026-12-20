"""Tests for the metrics, confidence intervals and comparison tables.

The expected values here are either computed by hand or are properties that must
hold for any correct implementation, such as a perfect classifier scoring 1 and
an interval containing its own point estimate.
"""

import json

import numpy as np
import pytest

from antimicrobial_peptide_design import evaluation


@pytest.fixture
def perfect_predictions():
    # Provides predictions that separate the two classes completely.
    true_labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    predicted_scores = np.array([0.01, 0.05, 0.10, 0.20, 0.80, 0.90, 0.95, 0.99])

    return true_labels, predicted_scores


@pytest.fixture
def uninformative_predictions():
    # Provides predictions that carry no information about the class.
    true_labels = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    predicted_scores = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])

    return true_labels, predicted_scores


def test_perfect_separation_scores_one_on_both_areas(perfect_predictions):
    # Checks the upper bound of both ranking metrics on a completely separable set.
    true_labels, predicted_scores = perfect_predictions
    metrics = evaluation.calculate_metrics(true_labels, predicted_scores)

    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["pr_auc"] == pytest.approx(1.0)
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(1.0)


def test_uninformative_scores_give_chance_roc_auc(uninformative_predictions):
    # Checks that identical scores for both classes give a ROC-AUC of one half.
    true_labels, predicted_scores = uninformative_predictions
    metrics = evaluation.calculate_metrics(true_labels, predicted_scores)

    assert metrics["roc_auc"] == pytest.approx(0.5)


def test_pr_auc_baseline_equals_the_positive_prevalence():
    # Checks the property that distinguishes PR-AUC from ROC-AUC under imbalance.
    #
    # An uninformative classifier scores 0.5 on ROC-AUC whatever the prevalence,
    # but its PR-AUC equals the proportion of positives. That is precisely why
    # PR-AUC is the primary metric here: it falls as the positive class becomes
    # rarer, and ROC-AUC does not.
    true_labels = np.array([1] + [0] * 9)
    predicted_scores = np.full(10, 0.5)

    metrics = evaluation.calculate_metrics(true_labels, predicted_scores)

    assert metrics["pr_auc"] == pytest.approx(0.1)


def test_metrics_are_computed_at_the_stated_threshold():
    # Checks that moving the decision threshold moves the thresholded metrics.
    true_labels = np.array([0, 0, 1, 1])
    predicted_scores = np.array([0.3, 0.6, 0.4, 0.8])

    at_half = evaluation.calculate_metrics(true_labels, predicted_scores, 0.5)
    at_seven_tenths = evaluation.calculate_metrics(true_labels, predicted_scores, 0.7)

    # At 0.5 the predicted positives are the scores 0.6 and 0.8, one of which is
    # a true positive, so recall is one half. At 0.7 only 0.8 is predicted
    # positive, which is correct, so precision becomes 1 and recall stays a half.
    assert at_half["recall"] == pytest.approx(0.5)
    assert at_half["precision"] == pytest.approx(0.5)
    assert at_seven_tenths["precision"] == pytest.approx(1.0)
    assert at_seven_tenths["recall"] == pytest.approx(0.5)


def test_confusion_counts_match_a_hand_worked_example():
    # Checks the four confusion counts against a case small enough to verify by eye.
    true_labels = np.array([0, 0, 1, 1])
    predicted_scores = np.array([0.3, 0.6, 0.4, 0.8])

    counts = evaluation.calculate_confusion_counts(true_labels, predicted_scores, 0.5)

    assert counts["true_negative"] == 1
    assert counts["false_positive"] == 1
    assert counts["false_negative"] == 1
    assert counts["true_positive"] == 1


def test_single_class_labels_give_undefined_areas_rather_than_an_error():
    # Checks that a single-class set reports missing areas instead of failing.
    #
    # Bootstrap resamples of a small test set occasionally contain one class
    # only, so this must not raise or the interval could never be computed.
    true_labels = np.array([1, 1, 1, 1])
    predicted_scores = np.array([0.2, 0.4, 0.6, 0.8])

    metrics = evaluation.calculate_metrics(true_labels, predicted_scores)

    assert np.isnan(metrics["roc_auc"])
    assert np.isnan(metrics["pr_auc"])
    assert metrics["recall"] == pytest.approx(0.5)


def test_mismatched_lengths_raise_an_explanatory_error():
    # Checks that a label and score mismatch is reported rather than broadcast over.
    with pytest.raises(evaluation.EvaluationError) as error:
        evaluation.calculate_metrics(np.array([0, 1, 1]), np.array([0.5, 0.5]))

    assert "exactly one score" in str(error.value)


def test_empty_input_raises_an_explanatory_error():
    # Checks that an empty test partition is reported clearly.
    with pytest.raises(evaluation.EvaluationError) as error:
        evaluation.calculate_metrics(np.array([]), np.array([]))

    assert "nothing to evaluate" in str(error.value)


def test_non_binary_labels_raise_an_explanatory_error():
    # Checks that multi-class labels are rejected rather than silently mishandled.
    with pytest.raises(evaluation.EvaluationError) as error:
        evaluation.calculate_metrics(np.array([0, 1, 2]), np.array([0.1, 0.5, 0.9]))

    assert "binary classification only" in str(error.value)


def test_bootstrap_interval_contains_the_point_estimate(perfect_predictions):
    # Checks the basic consistency property of a percentile interval.
    true_labels, predicted_scores = perfect_predictions

    point_estimates = evaluation.calculate_metrics(true_labels, predicted_scores)
    intervals = evaluation.bootstrap_confidence_intervals(
        true_labels,
        predicted_scores,
        iterations=200,
        random_seed=42,
    )

    accuracy_interval = intervals["accuracy"]

    assert accuracy_interval["lower"] <= point_estimates["accuracy"]
    assert accuracy_interval["upper"] >= point_estimates["accuracy"]


def test_bootstrap_is_reproducible_for_a_fixed_seed(perfect_predictions):
    # Checks that the interval does not change between runs with the same seed.
    true_labels, predicted_scores = perfect_predictions

    first = evaluation.bootstrap_confidence_intervals(
        true_labels, predicted_scores, iterations=100, random_seed=7
    )
    second = evaluation.bootstrap_confidence_intervals(
        true_labels, predicted_scores, iterations=100, random_seed=7
    )

    assert first["accuracy"]["lower"] == second["accuracy"]["lower"]
    assert first["pr_auc"]["upper"] == second["pr_auc"]["upper"]


def test_bootstrap_with_different_seeds_gives_different_intervals():
    # Checks that the seed is actually used, so reproducibility is not an illusion.
    #
    # The predictions here are deliberately imperfect, and the set is large
    # enough that accuracy takes many distinct values across resamples. On a
    # perfectly separable set, or on a set of only a few sequences, the interval
    # bound would land on the same value for any seed and the test would pass
    # without the seed being used at all.
    generator = np.random.default_rng(99)
    true_labels = generator.integers(0, 2, size=200)
    predicted_scores = np.where(true_labels == 1, 0.6, 0.4) + generator.normal(0, 0.25, size=200)

    first = evaluation.bootstrap_confidence_intervals(
        true_labels, predicted_scores, iterations=100, random_seed=1
    )
    second = evaluation.bootstrap_confidence_intervals(
        true_labels, predicted_scores, iterations=100, random_seed=2
    )

    assert first["accuracy"]["lower"] != second["accuracy"]["lower"]


def test_a_wider_test_set_gives_a_narrower_interval():
    # Checks that the interval narrows with more data, as a sampling interval must.
    generator = np.random.default_rng(0)

    def interval_width(sample_count):
        # Builds a set of the given size and returns the width of its accuracy interval.
        labels = generator.integers(0, 2, size=sample_count)
        scores = np.where(labels == 1, 0.7, 0.3) + generator.normal(0, 0.2, size=sample_count)
        intervals = evaluation.bootstrap_confidence_intervals(
            labels, scores, iterations=200, random_seed=3
        )
        width = intervals["accuracy"]["upper"] - intervals["accuracy"]["lower"]

        return width

    small_width = interval_width(40)
    large_width = interval_width(800)

    assert large_width < small_width


def test_an_invalid_confidence_level_raises_an_explanatory_error(perfect_predictions):
    # Checks that a confidence level given as a percentage is caught.
    true_labels, predicted_scores = perfect_predictions

    with pytest.raises(evaluation.EvaluationError) as error:
        evaluation.bootstrap_confidence_intervals(
            true_labels, predicted_scores, iterations=10, confidence_level=95
        )

    assert "pass 0.95" in str(error.value)


def test_evaluate_predictions_records_the_class_counts(perfect_predictions):
    # Checks that the evaluation record states what it was computed on.
    true_labels, predicted_scores = perfect_predictions
    record = evaluation.evaluate_predictions(true_labels, predicted_scores)

    assert record["test_set_size"] == 8
    assert record["positive_count"] == 4
    assert record["negative_count"] == 4
    assert record["decision_threshold"] == pytest.approx(0.5)


def test_summarising_across_seeds_reports_the_spread():
    # Checks that the across-seed summary reports mean and spread, not just a mean.
    records_by_seed = {}

    for seed, value in [(42, 0.80), (43, 0.84), (44, 0.88)]:
        records_by_seed[seed] = {
            "point_estimates": {
                "accuracy": value,
                "precision": value,
                "recall": value,
                "f1": value,
                "roc_auc": value,
                "pr_auc": value,
            }
        }

    summary = evaluation.summarise_across_seeds(records_by_seed)

    assert summary["pr_auc"]["mean"] == pytest.approx(0.84)
    assert summary["pr_auc"]["minimum"] == pytest.approx(0.80)
    assert summary["pr_auc"]["maximum"] == pytest.approx(0.88)
    assert summary["pr_auc"]["seeds"] == 3
    assert summary["pr_auc"]["standard_deviation"] == pytest.approx(0.04)


def test_summarising_no_seeds_raises_an_explanatory_error():
    # Checks that an empty set of runs is reported rather than summarised to nothing.
    with pytest.raises(evaluation.EvaluationError) as error:
        evaluation.summarise_across_seeds({})

    assert "at least one seed" in str(error.value)


def test_metric_formatting_includes_the_interval():
    # Checks that a formatted metric carries its interval alongside the estimate.
    formatted = evaluation.format_metric_with_interval(
        0.8512,
        {"lower": 0.8012, "upper": 0.9013},
    )

    assert formatted == "0.851 [0.801, 0.901]"


def test_metric_formatting_handles_an_undefined_metric():
    # Checks that an undefined metric is labelled rather than printed as a number.
    assert evaluation.format_metric_with_interval(float("nan"), None) == "not defined"


def test_comparison_table_has_one_row_per_model(perfect_predictions):
    # Checks that the comparison table lists every model given to it.
    true_labels, predicted_scores = perfect_predictions

    record = evaluation.evaluate_predictions(true_labels, predicted_scores)
    records_by_name = {"logistic regression": record, "random forest": record}

    table = evaluation.build_comparison_table(records_by_name, metric_names=["pr_auc"])
    lines = table.split("\n")

    assert len(lines) == 4
    assert "logistic regression" in table
    assert "random forest" in table


def test_comparison_table_with_no_results_raises_an_explanatory_error():
    # Checks that an empty results set is reported rather than producing a bare header.
    with pytest.raises(evaluation.EvaluationError) as error:
        evaluation.build_comparison_table({})

    assert "at least one record" in str(error.value)


def test_evaluation_report_records_the_primary_metric(tmp_path, perfect_predictions):
    # Checks that the written report states which metric is the headline and why.
    true_labels, predicted_scores = perfect_predictions
    record = evaluation.evaluate_predictions(true_labels, predicted_scores)

    report_path = tmp_path / "evaluation.json"
    evaluation.write_evaluation_report(report_path, {"baseline": record})

    with open(report_path, encoding="utf-8") as handle:
        written = json.load(handle)

    assert written["primary_metric"] == "pr_auc"
    assert "artefact" in written["primary_metric_rationale"]
    assert "baseline" in written["results"]
