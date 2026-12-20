"""Repeats the headline experiment across several random seeds.

A single run of the pipeline fixes three arbitrary choices at once: which
presumed negatives were sampled, how the clusters fell into the train and test
partitions, and how the model was initialised. The bootstrap interval reported
alongside each metric measures sampling error in the test set, but it cannot
measure the effect of those three choices, because they are held fixed while the
test set is resampled.

This script varies them. For each seed it rebuilds the dataset from the filtered
pools, reclusters, resplits, rebuilds the features and retrains, so that the
spread it reports is the spread attributable to decisions that could have gone
another way. That spread is the right yardstick for judging whether a difference
between two representations is real.

The positive set does not change between seeds. It is the whole filtered set,
not a sample, so there is nothing to vary.

Clustering is repeated per seed and is the slow step. Expect several minutes per
seed for the one-to-one dataset.

Run from the project root, after scripts/download_data.py:

    python scripts/repeat_experiments.py
    python scripts/repeat_experiments.py --representation esm2_650m
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from antimicrobial_peptide_design import config
from antimicrobial_peptide_design import data_loader
from antimicrobial_peptide_design import evaluation
from antimicrobial_peptide_design import experiments
from antimicrobial_peptide_design import model_training
from antimicrobial_peptide_design import preprocessing
from antimicrobial_peptide_design import similarity_split


def parse_arguments():
    # Reads the command-line options selecting the configuration to repeat.
    parser = argparse.ArgumentParser(
        description="Repeats the headline experiment across several random seeds.",
    )
    parser.add_argument(
        "--scope",
        default=config.DEFAULT_POSITIVE_SCOPE,
        choices=sorted(config.POSITIVE_SCOPE_PRESETS.keys()),
        help="Positive-set scope to use.",
    )
    parser.add_argument(
        "--ratio",
        type=int,
        default=config.HEADLINE_NEGATIVE_RATIO,
        help="Presumed negatives per positive.",
    )
    parser.add_argument(
        "--sampling",
        default="length_matched",
        choices=config.NEGATIVE_SAMPLING_STRATEGIES,
        help="Negative sampling strategy.",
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
        "--classifier",
        default="random_forest",
        choices=model_training.CLASSIFIER_NAMES,
        help="Classifier to repeat. One is enough to measure seed sensitivity.",
    )

    arguments = parser.parse_args()

    return arguments


def report_clustering_progress(completed, total):
    # Prints a progress indicator during clustering, which is the slowest step.
    if completed % 1000 != 0:
        if completed != total:
            return None

    print("      clustered " + str(completed) + " of " + str(total), flush=True)

    return completed


def run_one_seed(positive_frame, negative_pool, seed, arguments):
    # Rebuilds the dataset, split, features and model for one seed, and evaluates once.
    dataset, sampling_report = preprocessing.build_labelled_dataset(
        positive_frame,
        negative_pool,
        arguments.ratio,
        arguments.sampling,
        seed,
    )

    print("    clustering " + str(len(dataset)) + " sequences", flush=True)
    clustering_start = time.time()

    cluster_ids, clustering_report = similarity_split.cluster_sequences(
        dataset["sequence_id"].tolist(),
        dataset["sequence"].tolist(),
        prefer_mmseqs2=True,
        progress_callback=report_clustering_progress,
    )

    print(
        "      " + str(clustering_report["clusters"]) + " clusters in "
        + str(round(time.time() - clustering_start, 1)) + " s",
        flush=True,
    )

    labels = dataset["label"].to_numpy()

    train_indices, test_indices = similarity_split.assign_clusters_to_partitions(
        cluster_ids,
        labels,
        config.TEST_SET_FRACTION,
        seed,
    )

    features, column_names = experiments.build_feature_matrix(
        dataset["sequence"].tolist(),
        arguments.representation,
        pooling_strategy=arguments.pooling,
    )

    held_out = model_training.train_and_evaluate(
        arguments.classifier,
        features[train_indices],
        labels[train_indices],
        features[test_indices],
        labels[test_indices],
        random_seed=seed,
    )

    record = held_out["record"]
    record["seed"] = seed
    record["clusters"] = clustering_report["clusters"]
    record["train_size"] = int(len(train_indices))
    record["negative_sampling_shortfalls"] = sampling_report.get("bin_shortfalls")

    return record


def main():
    # Runs the configured experiment once per seed and summarises the spread.
    arguments = parse_arguments()
    config.ensure_project_directories()
    config.apply_positive_scope(arguments.scope)

    print("Repeating across seeds: " + ", ".join(str(s) for s in config.REPETITION_SEEDS), flush=True)
    print("Scope:          " + arguments.scope, flush=True)
    print("Ratio:          1 to " + str(arguments.ratio), flush=True)
    print("Representation: " + experiments.describe_representation(
        arguments.representation, arguments.pooling), flush=True)
    print("Classifier:     " + arguments.classifier, flush=True)
    print("", flush=True)

    try:
        raw_positive_frame, raw_negative_frame = data_loader.load_raw_datasets()
    except data_loader.DataLoadingError as error:
        print(str(error), flush=True)

        return 1

    positive_frame, _ = preprocessing.filter_positive_sequences(raw_positive_frame)
    negative_pool, _ = preprocessing.filter_negative_pool(
        raw_negative_frame,
        positive_frame["sequence"].tolist(),
    )

    print(
        "Filtered pools: " + str(len(positive_frame)) + " positives, "
        + str(len(negative_pool)) + " presumed negatives available",
        flush=True,
    )

    records_by_seed = {}

    for seed in config.REPETITION_SEEDS:
        print("", flush=True)
        print("  Seed " + str(seed), flush=True)

        try:
            record = run_one_seed(positive_frame, negative_pool, seed, arguments)
        except (preprocessing.PreprocessingError,
                similarity_split.SimilaritySplitError,
                experiments.ExperimentError,
                model_training.ModelTrainingError) as error:
            print("    Failed: " + str(error), flush=True)

            return 1

        records_by_seed[seed] = record

        print(
            "    PR-AUC " + evaluation.format_metric_with_interval(
                record["point_estimates"]["pr_auc"],
                record["confidence_intervals"].get("pr_auc"),
            )
            + "   ROC-AUC " + ("%.3f" % record["point_estimates"]["roc_auc"]),
            flush=True,
        )

    summary = evaluation.summarise_across_seeds(records_by_seed)

    print("", flush=True)
    print("Across " + str(len(records_by_seed)) + " seeds:", flush=True)

    for metric_name in ["pr_auc", "roc_auc", "f1"]:
        entry = summary[metric_name]
        print(
            "  " + metric_name.ljust(10)
            + "mean " + ("%.3f" % entry["mean"])
            + "   sd " + ("%.3f" % entry["standard_deviation"])
            + "   range " + ("%.3f" % entry["minimum"])
            + " to " + ("%.3f" % entry["maximum"]),
            flush=True,
        )

    report_name = (
        "seeds_" + arguments.scope + "_ratio_1to" + str(arguments.ratio)
        + "_" + arguments.sampling + "_" + arguments.representation
        + "_" + arguments.pooling + "_" + arguments.classifier + ".json"
    )
    report_path = config.REPORTS_DIR / report_name

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seeds": config.REPETITION_SEEDS,
        "scope": arguments.scope,
        "ratio": arguments.ratio,
        "sampling": arguments.sampling,
        "representation": arguments.representation,
        "pooling": arguments.pooling,
        "classifier": arguments.classifier,
        "what_varies_between_seeds": (
            "the sample of presumed negatives, the assignment of clusters to "
            "the train and test partitions, and the model initialisation. The "
            "positive set is the whole filtered set and does not vary."
        ),
        "per_seed": records_by_seed,
        "summary": summary,
    }

    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print("", flush=True)
    print("Report written to " + str(report_path), flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
