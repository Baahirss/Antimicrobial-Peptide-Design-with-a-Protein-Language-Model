"""Classifier definitions, cross-validation and training.

Four decisions govern this module.

Scaling happens inside the pipeline, not before it. Fitting a scaler on the whole
dataset and then splitting leaks the test set's mean and variance into training,
which inflates every metric by a small and untraceable amount. Wrapping the
scaler and the estimator in one pipeline means the scaler is refitted on each
training fold and the leak cannot happen by accident.

Cross-validation folds respect the clusters. A similarity-aware train/test split
prevents leakage across that one boundary, but if the folds inside the training
set are drawn at random, related sequences still sit on both sides of every fold
boundary, and the cross-validated estimate is optimistic for exactly the reason
the split was designed to avoid. Grouped folds keep each cluster whole.

Class weighting is applied rather than resampling. The datasets are already
balanced by construction at one or three negatives per positive, so the weighting
matters mainly at the wider ratio, where it keeps the minority class from being
ignored without discarding negatives or synthesising positives.

Probability outputs are required, not optional. Every metric this project
reports as a headline is computed from ranked scores rather than hard labels, so
an estimator that cannot produce a calibrated-ish score is not usable here.
"""

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config
from . import evaluation


class ModelTrainingError(RuntimeError):
    """Raised when a model cannot be built, trained or cross-validated."""


# Names of the classifiers the project compares. They are listed here rather
# than inferred, so that a results table and a configuration file cannot drift
# apart.
CLASSIFIER_NAMES = [
    "logistic_regression",
    "random_forest",
    "support_vector_machine",
]


def build_classifier(classifier_name, random_seed=None):
    # Builds one classifier wrapped in a pipeline that scales its own training folds.
    if random_seed is None:
        random_seed = config.RANDOM_SEED

    if classifier_name not in CLASSIFIER_NAMES:
        raise ModelTrainingError(
            "Unknown classifier: " + str(classifier_name) + ". The classifiers "
            "this project compares are: " + ", ".join(CLASSIFIER_NAMES) + "."
        )

    if classifier_name == "logistic_regression":
        # A linear model is included as the simplest thing that could work. If
        # a protein language model embedding carries the signal, a linear probe
        # on top of it should already find most of it, and a large gap between
        # this and a non-linear model is itself informative.
        estimator = LogisticRegression(
            max_iter=5000,
            class_weight="balanced",
            random_state=random_seed,
        )
    elif classifier_name == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_seed,
        )
    else:
        # A support vector machine produces a decision function rather than a
        # probability, and a decision function cannot be used for PR-AUC. It is
        # therefore wrapped in a calibrator, which converts the margin into a
        # score by fitting a sigmoid on internally held-out folds.
        #
        # The calibration is done through CalibratedClassifierCV rather than
        # SVC(probability=True), which scikit-learn deprecated in version 1.9.
        # ensemble=False fits one calibrator on cross-validated predictions and
        # keeps a single underlying model, rather than averaging several.
        support_vector_machine = SVC(
            kernel="rbf",
            class_weight="balanced",
            random_state=random_seed,
        )

        estimator = CalibratedClassifierCV(
            support_vector_machine,
            method="sigmoid",
            cv=3,
            ensemble=False,
        )

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("estimator", estimator),
        ]
    )

    return pipeline


def validate_training_inputs(features, labels, groups=None):
    # Checks that the feature matrix, labels and groups line up before training begins.
    features = np.asarray(features, dtype=float)
    labels = np.asarray(labels)

    if features.ndim != 2:
        raise ModelTrainingError(
            "The feature matrix has " + str(features.ndim) + " dimensions but "
            "needs exactly two, with one row per sequence and one column per "
            "feature."
        )

    if len(features) != len(labels):
        raise ModelTrainingError(
            "There are " + str(len(features)) + " feature rows but "
            + str(len(labels)) + " labels. Check that the features were built "
            "from the same frame the labels were taken from, in the same order."
        )

    if len(features) == 0:
        raise ModelTrainingError(
            "The feature matrix is empty, so there is nothing to train on. "
            "Check that the dataset file was loaded and the split column "
            "actually contains the partition being requested."
        )

    if not np.all(np.isfinite(features)):
        raise ModelTrainingError(
            "The feature matrix contains values that are not finite. A missing "
            "or infinite feature usually means a division by a zero-length "
            "sequence or an embedding that failed to extract, so check the "
            "feature-building step rather than removing the rows."
        )

    distinct_labels = set(np.unique(labels).tolist())

    if len(distinct_labels) < 2:
        raise ModelTrainingError(
            "The training labels contain only the class " + str(sorted(distinct_labels))
            + ". A classifier needs both classes, so check that the split did "
            "not place every positive in one partition."
        )

    if groups is not None:
        groups = np.asarray(groups)

        if len(groups) != len(labels):
            raise ModelTrainingError(
                "There are " + str(len(groups)) + " cluster assignments but "
                + str(len(labels)) + " labels. Every sequence needs a cluster, "
                "so check that the cluster_id column survived the split."
            )

    return features, labels, groups


def build_cross_validator(labels, groups=None, fold_count=None):
    # Builds the fold generator, grouped by cluster when cluster assignments are available.
    if fold_count is None:
        fold_count = config.CROSS_VALIDATION_FOLDS

    if groups is None:
        # Without cluster assignments the folds can only be stratified, and the
        # resulting estimate is optimistic for the same reason a random split is.
        cross_validator = StratifiedKFold(
            n_splits=fold_count,
            shuffle=True,
            random_state=config.RANDOM_SEED,
        )

        return cross_validator

    distinct_groups = len(np.unique(groups))

    if distinct_groups < fold_count:
        raise ModelTrainingError(
            "There are only " + str(distinct_groups) + " clusters but "
            + str(fold_count) + " folds were requested. Grouped folds cannot "
            "split a cluster, so either lower CROSS_VALIDATION_FOLDS or raise "
            "the clustering identity threshold so that fewer sequences are "
            "merged into each cluster."
        )

    # GroupKFold keeps every cluster whole. It does not stratify, so the class
    # balance varies between folds; that is reported rather than corrected,
    # because correcting it would mean splitting clusters.
    cross_validator = GroupKFold(n_splits=fold_count)

    return cross_validator


def cross_validate_classifier(classifier_name, features, labels, groups=None, fold_count=None, random_seed=None):
    # Runs grouped cross-validation for one classifier and returns the per-fold results.
    features, labels, groups = validate_training_inputs(features, labels, groups)
    cross_validator = build_cross_validator(labels, groups, fold_count)

    fold_records = []
    out_of_fold_scores = np.full(len(labels), np.nan)

    fold_number = 0

    for train_indices, validation_indices in cross_validator.split(features, labels, groups):
        fold_number = fold_number + 1

        training_labels = labels[train_indices]
        validation_labels = labels[validation_indices]

        if len(set(np.unique(training_labels).tolist())) < 2:
            raise ModelTrainingError(
                "Fold " + str(fold_number) + " has only one class in its "
                "training partition. With grouped folds this means one cluster "
                "holds most of one class, so inspect the clustering report "
                "before trusting any split of this dataset."
            )

        pipeline = build_classifier(classifier_name, random_seed)
        pipeline.fit(features[train_indices], training_labels)

        validation_scores = pipeline.predict_proba(features[validation_indices])[:, 1]
        out_of_fold_scores[validation_indices] = validation_scores

        if len(set(np.unique(validation_labels).tolist())) < 2:
            # A single-class validation fold cannot support the ranking metrics.
            # It is recorded with its composition so the gap is visible rather
            # than quietly averaged away.
            fold_records.append(
                {
                    "fold": fold_number,
                    "training_size": int(len(train_indices)),
                    "validation_size": int(len(validation_indices)),
                    "validation_positive_count": int((validation_labels == 1).sum()),
                    "metrics": None,
                    "note": "single-class validation fold, metrics not defined",
                }
            )

            continue

        fold_metrics = evaluation.calculate_metrics(validation_labels, validation_scores)

        fold_records.append(
            {
                "fold": fold_number,
                "training_size": int(len(train_indices)),
                "validation_size": int(len(validation_indices)),
                "validation_positive_count": int((validation_labels == 1).sum()),
                "metrics": fold_metrics,
            }
        )

    summary = summarise_folds(fold_records)

    result = {
        "classifier": classifier_name,
        "folds": fold_records,
        "fold_summary": summary,
        "grouped_by_cluster": groups is not None,
        "out_of_fold_scores": out_of_fold_scores,
    }

    return result


def summarise_folds(fold_records):
    # Reports the mean and spread of each metric across cross-validation folds.
    summary = {}

    for metric_name in config.EVALUATION_METRICS:
        values = []

        for record in fold_records:
            if record["metrics"] is None:
                continue

            value = record["metrics"][metric_name]

            if not np.isnan(value):
                values.append(value)

        if len(values) == 0:
            summary[metric_name] = {
                "mean": float("nan"),
                "standard_deviation": float("nan"),
                "folds": 0,
            }

            continue

        values = np.asarray(values, dtype=float)

        # A sample standard deviation needs at least two folds. With one fold
        # the spread is reported as zero rather than as a missing value.
        if len(values) > 1:
            standard_deviation = float(np.std(values, ddof=1))
        else:
            standard_deviation = 0.0

        summary[metric_name] = {
            "mean": float(np.mean(values)),
            "standard_deviation": standard_deviation,
            "folds": int(len(values)),
        }

    return summary


def train_and_evaluate(classifier_name, training_features, training_labels, test_features, test_labels, random_seed=None, decision_threshold=evaluation.DEFAULT_DECISION_THRESHOLD):
    # Fits one classifier on the training partition and evaluates it on the held-out test partition.
    training_features, training_labels, _ = validate_training_inputs(
        training_features,
        training_labels,
    )

    test_features = np.asarray(test_features, dtype=float)
    test_labels = np.asarray(test_labels)

    if test_features.shape[1] != training_features.shape[1]:
        raise ModelTrainingError(
            "The training features have " + str(training_features.shape[1])
            + " columns but the test features have " + str(test_features.shape[1])
            + ". Both partitions must be built by the same feature step, in the "
            "same column order."
        )

    pipeline = build_classifier(classifier_name, random_seed)

    start_time = time.time()
    pipeline.fit(training_features, training_labels)
    training_seconds = time.time() - start_time

    test_scores = pipeline.predict_proba(test_features)[:, 1]

    record = evaluation.evaluate_predictions(
        test_labels,
        test_scores,
        decision_threshold=decision_threshold,
        random_seed=random_seed,
    )

    record["classifier"] = classifier_name
    record["training_size"] = int(len(training_labels))
    record["training_seconds"] = round(training_seconds, 2)
    record["feature_count"] = int(training_features.shape[1])

    result = {
        "record": record,
        "model": pipeline,
        "test_scores": test_scores,
    }

    return result


def write_training_report(report_path, experiment_name, results_by_classifier, feature_description, notes=None):
    # Writes the configuration and results of one training experiment to a traceable file.
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "experiment": experiment_name,
        "features": feature_description,
        "random_seed": config.RANDOM_SEED,
        "cross_validation_folds": config.CROSS_VALIDATION_FOLDS,
        "primary_metric": config.PRIMARY_METRIC,
        "results": results_by_classifier,
    }

    if notes is not None:
        report["notes"] = notes

    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    return report
