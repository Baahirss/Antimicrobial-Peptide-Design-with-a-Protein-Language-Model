"""Builds the labelled datasets and the train/test splits from the raw downloads.

The script produces four datasets, one for each combination of the two class
ratios and the two negative sampling strategies defined in config.py. The
one-to-one length-matched dataset is the headline experimental dataset; the
others exist so that the sensitivity of every result to those two choices can be
measured rather than assumed.

For each dataset it produces two splits: a similarity-aware split in which whole
clusters of related sequences are assigned to one partition, and a stratified
random split. Both are kept, because the difference between them is one of the
results this project reports.

Every filtering decision, sampling report, clustering report and split summary
is written to outputs/reports/ so that the composition of each dataset can be
traced back to the raw downloads.

The positive-set scope is selected on the command line. Dataset files are named
after the scope, so the two scopes can be built side by side and compared
without one overwriting the other.

Run from the project root, after scripts/download_data.py:

    python scripts/prepare_data.py
    python scripts/prepare_data.py --scope permissive
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from antimicrobial_peptide_design import config
from antimicrobial_peptide_design import data_loader
from antimicrobial_peptide_design import preprocessing
from antimicrobial_peptide_design import similarity_split


def parse_arguments():
    # Reads the command-line options controlling which datasets are built.
    parser = argparse.ArgumentParser(
        description="Builds the labelled datasets and train/test splits.",
    )
    parser.add_argument(
        "--scope",
        default=config.DEFAULT_POSITIVE_SCOPE,
        choices=sorted(config.POSITIVE_SCOPE_PRESETS.keys()),
        help=(
            "Positive-set scope. 'strict' keeps only fully unmodified linear "
            "peptides. 'permissive' also keeps disulphide bonds and C-terminal "
            "amidation, neither of which changes the sequence string."
        ),
    )
    parser.add_argument(
        "--ratio",
        type=int,
        default=None,
        choices=[config.HEADLINE_NEGATIVE_RATIO, config.SENSITIVITY_NEGATIVE_RATIO],
        help=(
            "Build only this many presumed negatives per positive. Omitted, "
            "both ratios are built. Useful because clustering is the slow step "
            "and a single variant can be built on its own."
        ),
    )
    parser.add_argument(
        "--sampling",
        default=None,
        choices=config.NEGATIVE_SAMPLING_STRATEGIES,
        help=(
            "Build only this negative sampling strategy. Omitted, both are "
            "built."
        ),
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help=(
            "Leave any dataset whose CSV file is already present untouched. "
            "This makes an interrupted run resumable without repeating the "
            "clustering that has already been done."
        ),
    )

    arguments = parser.parse_args()

    return arguments


def select_requested_variants(requested_ratio, requested_sampling):
    # Returns the ratio and sampling combinations the command line asked for.
    if requested_ratio is None:
        ratios = [
            config.HEADLINE_NEGATIVE_RATIO,
            config.SENSITIVITY_NEGATIVE_RATIO,
        ]
    else:
        ratios = [requested_ratio]

    if requested_sampling is None:
        strategies = list(config.NEGATIVE_SAMPLING_STRATEGIES)
    else:
        strategies = [requested_sampling]

    variants = []

    for negatives_per_positive in ratios:
        for sampling_strategy in strategies:
            variants.append((negatives_per_positive, sampling_strategy))

    return variants


def build_dataset_name(scope_name, negatives_per_positive, sampling_strategy):
    # Builds the file-name stem identifying one dataset variant.
    name = (
        scope_name + "_ratio_1to" + str(negatives_per_positive)
        + "_" + sampling_strategy
    )

    return name


def report_clustering_progress(completed, total):
    # Prints a progress indicator during clustering, which is the slowest step.
    if completed % 1000 != 0:
        if completed != total:
            return None

    print("    clustered " + str(completed) + " of " + str(total) + " sequences", flush=True)

    return completed


def prepare_one_dataset(scope_name, positive_frame, negative_pool, positive_log, negative_log, negatives_per_positive, sampling_strategy):
    # Builds one labelled dataset, both of its splits, and all accompanying reports.
    dataset_name = build_dataset_name(scope_name, negatives_per_positive, sampling_strategy)

    print("", flush=True)
    print("Building dataset: " + dataset_name, flush=True)

    dataset, sampling_report = preprocessing.build_labelled_dataset(
        positive_frame,
        negative_pool,
        negatives_per_positive,
        sampling_strategy,
        config.RANDOM_SEED,
    )

    positive_count = int((dataset["label"] == 1).sum())
    negative_count = int((dataset["label"] == 0).sum())

    print(
        "  " + str(positive_count) + " positives, "
        + str(negative_count) + " presumed negatives",
        flush=True,
    )

    print("  Clustering sequences by identity. This is the slowest step.", flush=True)
    clustering_start = time.time()

    cluster_ids, clustering_report = similarity_split.cluster_sequences(
        dataset["sequence_id"].tolist(),
        dataset["sequence"].tolist(),
        prefer_mmseqs2=True,
        progress_callback=report_clustering_progress,
    )

    clustering_seconds = time.time() - clustering_start
    clustering_report["elapsed_seconds"] = round(clustering_seconds, 1)

    print(
        "  " + str(clustering_report["clusters"]) + " clusters from "
        + str(len(dataset)) + " sequences in "
        + str(round(clustering_seconds, 1)) + " s",
        flush=True,
    )

    dataset["cluster_id"] = cluster_ids

    labels = dataset["label"].to_numpy()

    similarity_train, similarity_test = similarity_split.assign_clusters_to_partitions(
        cluster_ids,
        labels,
        config.TEST_SET_FRACTION,
        config.RANDOM_SEED,
    )

    random_train, random_test = similarity_split.random_split(
        labels,
        config.TEST_SET_FRACTION,
        config.RANDOM_SEED,
    )

    similarity_summary = similarity_split.summarise_split(
        labels,
        similarity_train,
        similarity_test,
        cluster_ids,
    )

    random_summary = similarity_split.summarise_split(
        labels,
        random_train,
        random_test,
        cluster_ids,
    )

    print(
        "  Similarity-aware split: " + str(similarity_summary["train_size"])
        + " train, " + str(similarity_summary["test_size"]) + " test, "
        + str(similarity_summary["clusters_present_in_both_partitions"])
        + " clusters shared across partitions",
        flush=True,
    )
    print(
        "  Random split:           " + str(random_summary["train_size"])
        + " train, " + str(random_summary["test_size"]) + " test, "
        + str(random_summary["clusters_present_in_both_partitions"])
        + " clusters shared across partitions",
        flush=True,
    )

    # The split membership is stored as a column rather than as index lists,
    # so that the dataset file is self-contained and a reader does not have to
    # join two files to reproduce an experiment.
    dataset["similarity_aware_split"] = "train"
    dataset.loc[similarity_test, "similarity_aware_split"] = "test"

    dataset["random_split"] = "train"
    dataset.loc[random_test, "random_split"] = "test"

    dataset_path = config.PROCESSED_DATA_DIR / (dataset_name + ".csv")
    dataset.to_csv(dataset_path, index=False)

    print("  Wrote " + str(dataset_path), flush=True)

    preprocessing.write_preprocessing_report(
        config.REPORTS_DIR / ("preprocessing_" + dataset_name + ".json"),
        positive_log,
        negative_log,
        sampling_report,
        dataset,
    )

    similarity_split.write_split_report(
        config.REPORTS_DIR / ("split_" + dataset_name + ".json"),
        clustering_report,
        similarity_summary,
        random_summary,
    )

    return dataset


def main():
    # Loads the raw downloads, applies all filters, and builds every dataset variant.
    arguments = parse_arguments()
    config.ensure_project_directories()

    scope_name = config.apply_positive_scope(arguments.scope)

    print("Positive-set scope: " + scope_name, flush=True)
    print(
        "  C-terminal amidation excluded: "
        + str(config.EXCLUDE_C_TERMINAL_AMIDATION),
        flush=True,
    )
    print(
        "  bond types allowed: "
        + (", ".join(config.ALLOWED_INTRACHAIN_BOND_TYPES) or "none"),
        flush=True,
    )
    print("", flush=True)

    print("Loading raw downloads.", flush=True)

    try:
        raw_positive_frame, raw_negative_frame = data_loader.load_raw_datasets()
    except data_loader.DataLoadingError as error:
        print("Could not load the raw data.", flush=True)
        print(str(error), flush=True)

        return 1

    print("  DBAASP records: " + str(len(raw_positive_frame)), flush=True)
    print("  UniProt records: " + str(len(raw_negative_frame)), flush=True)

    print("", flush=True)
    print("Filtering positives.", flush=True)

    try:
        positive_frame, positive_log = preprocessing.filter_positive_sequences(raw_positive_frame)
    except preprocessing.PreprocessingError as error:
        print(str(error), flush=True)

        return 1

    for step in positive_log:
        print(
            "  " + step["filter"].ljust(52)
            + str(step["sequences_after"]).rjust(7)
            + "   (removed " + str(step["sequences_removed"]) + ")",
            flush=True,
        )

    print("", flush=True)
    print("Filtering the presumed-negative pool.", flush=True)

    try:
        negative_pool, negative_log = preprocessing.filter_negative_pool(
            raw_negative_frame,
            positive_frame["sequence"].tolist(),
        )
    except preprocessing.PreprocessingError as error:
        print(str(error), flush=True)

        return 1

    for step in negative_log:
        print(
            "  " + step["filter"].ljust(52)
            + str(step["sequences_after"]).rjust(7)
            + "   (removed " + str(step["sequences_removed"]) + ")",
            flush=True,
        )

    variants = select_requested_variants(arguments.ratio, arguments.sampling)

    for negatives_per_positive, sampling_strategy in variants:
        dataset_name = build_dataset_name(
            scope_name,
            negatives_per_positive,
            sampling_strategy,
        )
        dataset_path = config.PROCESSED_DATA_DIR / (dataset_name + ".csv")

        if arguments.skip_existing:
            if dataset_path.exists():
                print("", flush=True)
                print(
                    "Skipping dataset: " + dataset_name
                    + " (already present, and --skip-existing was given)",
                    flush=True,
                )

                continue

        try:
            prepare_one_dataset(
                scope_name,
                positive_frame,
                negative_pool,
                positive_log,
                negative_log,
                negatives_per_positive,
                sampling_strategy,
            )
        except (preprocessing.PreprocessingError, similarity_split.SimilaritySplitError) as error:
            print("  Failed: " + str(error), flush=True)

            return 1

    print("", flush=True)
    print("Dataset preparation complete.", flush=True)
    print("Datasets written to " + str(config.PROCESSED_DATA_DIR), flush=True)
    print("Reports written to " + str(config.REPORTS_DIR), flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
