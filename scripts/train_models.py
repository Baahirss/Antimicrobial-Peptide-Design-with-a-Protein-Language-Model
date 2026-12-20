"""Trains and evaluates the classifiers for one feature representation.

The script runs the same procedure for every classifier: grouped cross-validation
on the training partition, then a single fit on the whole training partition and
one evaluation on the held-out test partition. The cross-validated figure is the
one to use when comparing classifiers, because the test partition is consulted
once; the test figure is the one to report as the result.

Two controls run alongside the real experiment unless they are switched off.

The shuffled-sequence control retrains on composition-preserving shuffles of the
same sequences. A representation that scores as well on shuffled sequences as on
real ones is reading amino acid composition and nothing more, whatever the model
behind it. This is the control that separates a protein language model's
contribution from a count of residues, and it is run for every representation,
not only the embeddings.

The random-split comparison repeats the held-out evaluation using the random
split instead of the similarity-aware one. The difference between the two is a
measure of how much of a reported score comes from related sequences appearing
on both sides of the partition.

Run from the project root, after scripts/prepare_data.py:

    python scripts/train_models.py
    python scripts/train_models.py --representation esm2_650m
    python scripts/train_models.py --scope permissive --ratio 3
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from antimicrobial_peptide_design import config
from antimicrobial_peptide_design import embedding_extractor
from antimicrobial_peptide_design import evaluation
from antimicrobial_peptide_design import experiments
from antimicrobial_peptide_design import model_training


def parse_arguments():
    # Reads the command-line options selecting the dataset and representation.
    parser = argparse.ArgumentParser(
        description="Trains and evaluates the classifiers for one feature representation.",
    )
    parser.add_argument(
        "--scope",
        default=config.DEFAULT_POSITIVE_SCOPE,
        choices=sorted(config.POSITIVE_SCOPE_PRESETS.keys()),
        help="Positive-set scope of the dataset to use.",
    )
    parser.add_argument(
        "--ratio",
        type=int,
        default=config.HEADLINE_NEGATIVE_RATIO,
        help="Presumed negatives per positive in the dataset to use.",
    )
    parser.add_argument(
        "--sampling",
        default="length_matched",
        choices=config.NEGATIVE_SAMPLING_STRATEGIES,
        help="Negative sampling strategy of the dataset to use.",
    )
    parser.add_argument(
        "--representation",
        default="composition",
        choices=experiments.FEATURE_REPRESENTATIONS,
        help="Feature representation to train on.",
    )
    parser.add_argument(
        "--pooling",
        default="mean",
        choices=config.POOLING_STRATEGIES,
        help="Pooling strategy, used only by the embedding representations.",
    )
    parser.add_argument(
        "--skip-shuffled-control",
        action="store_true",
        help="Skip the composition-preserving shuffled-sequence control.",
    )
    parser.add_argument(
        "--skip-random-split",
        action="store_true",
        help="Skip the random-split comparison.",
    )

    arguments = parser.parse_args()

    return arguments


def report_embedding_progress(completed, total):
    # Prints a progress indicator while embeddings are being extracted.
    if completed % 500 != 0:
        if completed != total:
            return None

    print("    embedded " + str(completed) + " of " + str(total) + " sequences", flush=True)

    return completed


def report_metrics(label, record):
    # Prints the headline metrics of one evaluation record with their intervals.
    point_estimates = record["point_estimates"]
    intervals = record["confidence_intervals"]

    print(
        "    " + label.ljust(26)
        + "PR-AUC " + evaluation.format_metric_with_interval(
            point_estimates["pr_auc"], intervals.get("pr_auc")
        ).ljust(24)
        + "ROC-AUC " + evaluation.format_metric_with_interval(
            point_estimates["roc_auc"], intervals.get("roc_auc")
        ),
        flush=True,
    )


def run_one_representation(frame, features, feature_count, split_column, representation_label):
    # Cross-validates and evaluates every classifier on one feature matrix and split.
    labels = frame["label"].to_numpy()
    clusters = frame["cluster_id"].to_numpy()

    train_indices, test_indices = experiments.select_partitions(frame, split_column)

    results_by_classifier = {}

    for classifier_name in model_training.CLASSIFIER_NAMES:
        print("  " + classifier_name, flush=True)

        cross_validation = model_training.cross_validate_classifier(
            classifier_name,
            features[train_indices],
            labels[train_indices],
            clusters[train_indices],
        )

        fold_summary = cross_validation["fold_summary"]

        print(
            "    cross-validated           PR-AUC "
            + ("%.3f" % fold_summary["pr_auc"]["mean"])
            + " (sd " + ("%.3f" % fold_summary["pr_auc"]["standard_deviation"])
            + " over " + str(fold_summary["pr_auc"]["folds"]) + " folds)",
            flush=True,
        )

        held_out = model_training.train_and_evaluate(
            classifier_name,
            features[train_indices],
            labels[train_indices],
            features[test_indices],
            labels[test_indices],
        )

        report_metrics("held-out test", held_out["record"])

        # The fitted model is not kept in the report, which is written as JSON.
        results_by_classifier[classifier_name] = {
            "cross_validation": {
                "fold_summary": fold_summary,
                "folds": cross_validation["folds"],
                "grouped_by_cluster": cross_validation["grouped_by_cluster"],
            },
            "held_out": held_out["record"],
            "feature_count": feature_count,
            "representation": representation_label,
            "split_column": split_column,
        }

    return results_by_classifier


def main():
    # Builds the features for one representation and runs every classifier and control.
    arguments = parse_arguments()
    config.ensure_project_directories()

    dataset_name = experiments.dataset_file_name(
        arguments.scope,
        arguments.ratio,
        arguments.sampling,
    )
    dataset_path = config.PROCESSED_DATA_DIR / dataset_name

    try:
        frame = experiments.load_prepared_dataset(dataset_path)
    except experiments.ExperimentError as error:
        print(str(error), flush=True)

        return 1

    representation_label = experiments.describe_representation(
        arguments.representation,
        arguments.pooling,
    )

    print("Dataset:        " + dataset_name, flush=True)
    print("Sequences:      " + str(len(frame)), flush=True)
    print("Representation: " + representation_label, flush=True)

    if arguments.representation.startswith("esm2"):
        device = embedding_extractor.select_device()
        print("Device:         " + embedding_extractor.describe_device(device), flush=True)

    print("", flush=True)
    print("Building features.", flush=True)

    sequences = frame["sequence"].tolist()

    try:
        features, column_names = experiments.build_feature_matrix(
            sequences,
            arguments.representation,
            pooling_strategy=arguments.pooling,
            progress_callback=report_embedding_progress,
        )
    except (experiments.ExperimentError, embedding_extractor.EmbeddingExtractionError) as error:
        print(str(error), flush=True)

        return 1

    print("  " + str(features.shape[0]) + " sequences by " + str(features.shape[1]) + " features", flush=True)

    all_results = {}

    print("", flush=True)
    print("Similarity-aware split.", flush=True)

    try:
        all_results["similarity_aware"] = run_one_representation(
            frame,
            features,
            len(column_names),
            "similarity_aware_split",
            representation_label,
        )
    except (experiments.ExperimentError, model_training.ModelTrainingError) as error:
        print(str(error), flush=True)

        return 1

    if not arguments.skip_random_split:
        print("", flush=True)
        print("Random split, for comparison.", flush=True)

        try:
            all_results["random"] = run_one_representation(
                frame,
                features,
                len(column_names),
                "random_split",
                representation_label,
            )
        except (experiments.ExperimentError, model_training.ModelTrainingError) as error:
            print(str(error), flush=True)

            return 1

    if not arguments.skip_shuffled_control:
        print("", flush=True)
        print("Shuffled-sequence control, on the similarity-aware split.", flush=True)
        print("  Composition is preserved exactly and residue order is destroyed.", flush=True)

        shuffled_sequences = experiments.build_shuffled_control_sequences(sequences)

        try:
            shuffled_features, _ = experiments.build_feature_matrix(
                shuffled_sequences,
                arguments.representation,
                pooling_strategy=arguments.pooling,
                progress_callback=report_embedding_progress,
            )
        except (experiments.ExperimentError, embedding_extractor.EmbeddingExtractionError) as error:
            print(str(error), flush=True)

            return 1

        try:
            all_results["shuffled_control"] = run_one_representation(
                frame,
                shuffled_features,
                len(column_names),
                "similarity_aware_split",
                representation_label + ", shuffled sequences",
            )
        except (experiments.ExperimentError, model_training.ModelTrainingError) as error:
            print(str(error), flush=True)

            return 1

    report_name = (
        "training_" + arguments.scope + "_ratio_1to" + str(arguments.ratio)
        + "_" + arguments.sampling + "_" + arguments.representation
        + "_" + arguments.pooling + ".json"
    )

    model_training.write_training_report(
        config.REPORTS_DIR / report_name,
        arguments.representation,
        all_results,
        representation_label,
        notes={
            "dataset": dataset_name,
            "shuffled_control_included": not arguments.skip_shuffled_control,
            "random_split_comparison_included": not arguments.skip_random_split,
            "interpretation": (
                "The held-out figures under the similarity-aware split are the "
                "result. The random-split figures are reported only to measure "
                "how much a score depends on related sequences appearing in "
                "both partitions. The shuffled control states what the same "
                "representation achieves from amino acid composition alone."
            ),
        },
    )

    print("", flush=True)
    print("Report written to " + str(config.REPORTS_DIR / report_name), flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())

