"""Tests for the classifiers, cross-validation and training loop.

The tests use small synthetic feature matrices with a deliberately planted
signal, so that a correct pipeline is expected to separate the classes and a
broken one is not. They also check the two properties that matter most for the
honesty of the results: that scaling is refitted inside each fold, and that
cross-validation folds keep clusters whole.
"""

import json

import numpy as np
import pytest

from antimicrobial_peptide_design import config
from antimicrobial_peptide_design import model_training


@pytest.fixture
def separable_dataset():
    # Builds a small feature matrix with a planted signal and matching cluster assignments.
    generator = np.random.default_rng(0)

    positive_features = generator.normal(1.0, 0.5, size=(60, 4))
    negative_features = generator.normal(-1.0, 0.5, size=(60, 4))

    features = np.vstack([positive_features, negative_features])
    labels = np.array([1] * 60 + [0] * 60)

    # Twelve clusters of ten sequences each, laid out so that every cluster
    # holds sequences of one class only, as real sequence clusters tend to.
    groups = np.repeat(np.arange(12), 10)

    return features, labels, groups


def test_building_an_unknown_classifier_raises_an_explanatory_error():
    # Checks that a mistyped classifier name fails loudly and lists the valid options.
    with pytest.raises(model_training.ModelTrainingError) as error:
        model_training.build_classifier("gradient_boosting")

    assert "logistic_regression" in str(error.value)


def test_every_named_classifier_can_be_built():
    # Checks that the list of classifiers and the builder cannot drift apart.
    for classifier_name in model_training.CLASSIFIER_NAMES:
        pipeline = model_training.build_classifier(classifier_name)

        assert pipeline is not None


def test_every_classifier_scales_inside_the_pipeline():
    # Checks that scaling is part of the pipeline, so it is refitted on each training fold.
    #
    # Scaling the whole dataset before splitting leaks the test partition's mean
    # and variance into training. Keeping the scaler inside the pipeline makes
    # that impossible rather than merely unlikely.
    for classifier_name in model_training.CLASSIFIER_NAMES:
        pipeline = model_training.build_classifier(classifier_name)
        step_names = [name for name, _ in pipeline.steps]

        assert step_names[0] == "scaler"


def test_every_classifier_can_produce_probabilities(separable_dataset):
    # Checks that each classifier yields scores, which the ranking metrics require.
    features, labels, _ = separable_dataset

    for classifier_name in model_training.CLASSIFIER_NAMES:
        pipeline = model_training.build_classifier(classifier_name)
        pipeline.fit(features, labels)
        scores = pipeline.predict_proba(features)[:, 1]

        assert scores.shape == (len(labels),)
        assert np.all(scores >= 0.0)
        assert np.all(scores <= 1.0)


def test_classifiers_are_reproducible_for_a_fixed_seed(separable_dataset):
    # Checks that two runs with the same seed give identical predictions.
    features, labels, _ = separable_dataset

    first = model_training.build_classifier("random_forest", random_seed=11)
    first.fit(features, labels)

    second = model_training.build_classifier("random_forest", random_seed=11)
    second.fit(features, labels)

    assert np.allclose(
        first.predict_proba(features)[:, 1],
        second.predict_proba(features)[:, 1],
    )


def test_a_one_dimensional_feature_matrix_raises_an_explanatory_error():
    # Checks that a flattened feature array is caught rather than misread.
    with pytest.raises(model_training.ModelTrainingError) as error:
        model_training.validate_training_inputs(np.zeros(10), np.zeros(10))

    assert "exactly two" in str(error.value)


def test_mismatched_features_and_labels_raise_an_explanatory_error():
    # Checks that a row count mismatch is reported before any model is fitted.
    with pytest.raises(model_training.ModelTrainingError) as error:
        model_training.validate_training_inputs(np.zeros((5, 3)), np.zeros(4))

    assert "same order" in str(error.value)


def test_a_non_finite_feature_raises_an_explanatory_error():
    # Checks that a missing or infinite feature is reported rather than silently dropped.
    features = np.zeros((4, 2))
    features[1, 1] = np.nan

    with pytest.raises(model_training.ModelTrainingError) as error:
        model_training.validate_training_inputs(features, np.array([0, 1, 0, 1]))

    assert "not finite" in str(error.value)


def test_single_class_labels_raise_an_explanatory_error():
    # Checks that a partition holding only one class is reported clearly.
    with pytest.raises(model_training.ModelTrainingError) as error:
        model_training.validate_training_inputs(np.zeros((4, 2)), np.ones(4))

    assert "both classes" in str(error.value)


def test_mismatched_groups_raise_an_explanatory_error():
    # Checks that a missing cluster assignment is caught rather than recycled.
    with pytest.raises(model_training.ModelTrainingError) as error:
        model_training.validate_training_inputs(
            np.zeros((4, 2)),
            np.array([0, 1, 0, 1]),
            np.array([0, 1, 2]),
        )

    assert "cluster_id column" in str(error.value)


def test_cross_validation_without_groups_is_stratified():
    # Checks that the fallback fold generator stratifies when no clusters are given.
    labels = np.array([0, 1] * 20)
    cross_validator = model_training.build_cross_validator(labels, None, 5)

    assert cross_validator.__class__.__name__ == "StratifiedKFold"


def test_cross_validation_with_groups_keeps_clusters_whole(separable_dataset):
    # Checks that no cluster appears in both the training and validation partitions of a fold.
    #
    # This is the property that makes a cross-validated estimate honest. Without
    # it, related sequences sit on both sides of every fold boundary and the
    # estimate is optimistic for the same reason a random split is.
    features, labels, groups = separable_dataset
    cross_validator = model_training.build_cross_validator(labels, groups, 4)

    for train_indices, validation_indices in cross_validator.split(features, labels, groups):
        training_clusters = set(groups[train_indices].tolist())
        validation_clusters = set(groups[validation_indices].tolist())

        assert len(training_clusters & validation_clusters) == 0


def test_too_few_clusters_for_the_fold_count_raises_an_explanatory_error():
    # Checks that an impossible grouped split is reported with a way to fix it.
    labels = np.array([0, 1] * 10)
    groups = np.repeat(np.arange(3), 20 // 3 + 1)[:20]

    with pytest.raises(model_training.ModelTrainingError) as error:
        model_training.build_cross_validator(labels, groups, 5)

    assert "identity threshold" in str(error.value)


def test_cross_validation_finds_a_planted_signal(separable_dataset):
    # Checks that the cross-validation loop recovers a signal that is genuinely present.
    features, labels, groups = separable_dataset

    result = model_training.cross_validate_classifier(
        "logistic_regression",
        features,
        labels,
        groups,
        fold_count=4,
    )

    assert result["grouped_by_cluster"]
    assert len(result["folds"]) == 4
    assert result["fold_summary"]["pr_auc"]["mean"] > 0.9


def test_cross_validation_reports_no_signal_when_there_is_none():
    # Checks that pure noise is not reported as a result.
    #
    # A pipeline that scores well on random features is leaking, so this test
    # fails loudly if scaling or fold assignment is ever moved outside the loop.
    generator = np.random.default_rng(1)
    features = generator.normal(0.0, 1.0, size=(200, 6))
    labels = generator.integers(0, 2, size=200)
    groups = np.repeat(np.arange(20), 10)

    result = model_training.cross_validate_classifier(
        "logistic_regression",
        features,
        labels,
        groups,
        fold_count=5,
    )

    assert result["fold_summary"]["roc_auc"]["mean"] < 0.65


def test_cross_validation_records_an_out_of_fold_score_for_every_sequence(separable_dataset):
    # Checks that each sequence is scored exactly once, by the fold that held it out.
    features, labels, groups = separable_dataset

    result = model_training.cross_validate_classifier(
        "logistic_regression",
        features,
        labels,
        groups,
        fold_count=4,
    )

    assert not np.any(np.isnan(result["out_of_fold_scores"]))


def test_fold_summary_reports_the_spread_across_folds(separable_dataset):
    # Checks that fold-to-fold variation is reported rather than hidden behind a mean.
    features, labels, groups = separable_dataset

    result = model_training.cross_validate_classifier(
        "logistic_regression",
        features,
        labels,
        groups,
        fold_count=4,
    )

    summary = result["fold_summary"]["pr_auc"]

    assert summary["folds"] == 4
    assert summary["standard_deviation"] >= 0.0


def test_training_and_evaluating_produces_a_full_record(separable_dataset):
    # Checks that a held-out evaluation records the configuration alongside the metrics.
    features, labels, _ = separable_dataset

    # The fixture is ordered with every positive first, so a plain slice would
    # leave the test partition single-class. The rows are shuffled before
    # slicing. This is a test convenience only: the real pipeline partitions by
    # cluster, not at random.
    shuffle = np.random.default_rng(2).permutation(len(labels))
    features = features[shuffle]
    labels = labels[shuffle]

    result = model_training.train_and_evaluate(
        "logistic_regression",
        features[:90],
        labels[:90],
        features[90:],
        labels[90:],
        random_seed=5,
    )

    record = result["record"]

    assert record["classifier"] == "logistic_regression"
    assert record["training_size"] == 90
    assert record["feature_count"] == 4
    assert record["test_set_size"] == 30
    assert record["point_estimates"]["pr_auc"] > 0.9


def test_mismatched_feature_counts_between_partitions_raise_an_explanatory_error(separable_dataset):
    # Checks that differently shaped partitions are caught before training.
    features, labels, _ = separable_dataset

    shuffle = np.random.default_rng(3).permutation(len(labels))
    features = features[shuffle]
    labels = labels[shuffle]

    with pytest.raises(model_training.ModelTrainingError) as error:
        model_training.train_and_evaluate(
            "logistic_regression",
            features[:90],
            labels[:90],
            features[90:, :3],
            labels[90:],
        )

    assert "same column order" in str(error.value)


def test_training_report_records_the_configuration(tmp_path):
    # Checks that the written report states the seed and fold count it used.
    report_path = tmp_path / "training.json"

    model_training.write_training_report(
        report_path,
        "composition_baseline",
        {"logistic_regression": {"point_estimates": {"pr_auc": 0.8}}},
        "amino acid and dipeptide composition with physicochemical features",
    )

    with open(report_path, encoding="utf-8") as handle:
        written = json.load(handle)

    assert written["experiment"] == "composition_baseline"
    assert written["random_seed"] == config.RANDOM_SEED
    assert written["cross_validation_folds"] == config.CROSS_VALIDATION_FOLDS
    assert written["primary_metric"] == "pr_auc"
