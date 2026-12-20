"""Produces the exploratory analysis figures and a written dataset summary.

The analysis runs on the headline dataset, which is the one-to-one
length-matched variant. The figures and the summary are regenerated from the
processed data rather than edited by hand, so they cannot drift away from the
dataset they describe.

Run from the project root, after scripts/prepare_data.py:

    python scripts/explore_data.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from antimicrobial_peptide_design import config
from antimicrobial_peptide_design import sequence_features
from antimicrobial_peptide_design import visualisation


HEADLINE_DATASET_NAME = config.DEFAULT_POSITIVE_SCOPE + "_ratio_1to1_length_matched"


def load_headline_dataset():
    # Loads the dataset the exploratory analysis describes.
    dataset_path = config.PROCESSED_DATA_DIR / (HEADLINE_DATASET_NAME + ".csv")

    if not dataset_path.exists():
        raise FileNotFoundError(
            "The processed dataset " + str(dataset_path) + " does not exist. "
            "Run scripts/prepare_data.py first."
        )

    dataset = pd.read_csv(dataset_path)

    return dataset


def summarise_class(subset, class_name):
    # Builds a dictionary of descriptive statistics for one class.
    lengths = subset["sequence_length"].to_numpy()
    features = sequence_features.build_feature_frame(subset["sequence"].tolist())

    summary = {
        "class": class_name,
        "sequences": int(len(subset)),
        "unique_sequences": int(subset["sequence"].nunique()),
        "length_minimum": int(lengths.min()),
        "length_median": float(np.median(lengths)),
        "length_mean": float(lengths.mean()),
        "length_maximum": int(lengths.max()),
        "net_charge_mean": float(features["net_charge"].mean()),
        "net_charge_median": float(features["net_charge"].median()),
        "mean_hydropathy_mean": float(features["mean_hydropathy"].mean()),
        "hydrophobic_moment_mean": float(features["hydrophobic_moment"].mean()),
        "aromaticity_mean": float(features["aromaticity"].mean()),
        "lysine_fraction_mean": float(features["aac_K"].mean()),
        "arginine_fraction_mean": float(features["aac_R"].mean()),
    }

    return summary


def summarise_clusters(dataset):
    # Summarises how sequences are distributed across similarity clusters.
    cluster_sizes = dataset["cluster_id"].value_counts()

    summary = {
        "identity_threshold": config.CLUSTERING_IDENTITY_THRESHOLD,
        "clusters": int(len(cluster_sizes)),
        "sequences": int(len(dataset)),
        "singleton_clusters": int((cluster_sizes == 1).sum()),
        "largest_cluster_size": int(cluster_sizes.max()),
        "sequences_in_multi_member_clusters": int(cluster_sizes[cluster_sizes > 1].sum()),
    }

    summary["proportion_in_multi_member_clusters"] = round(
        summary["sequences_in_multi_member_clusters"] / summary["sequences"],
        4,
    )

    return summary


def generate_figures(dataset):
    # Produces every exploratory figure and returns the paths written.
    figure_paths = []

    figure_paths.append(
        visualisation.plot_class_balance(
            dataset,
            config.FIGURES_DIR / "01_class_balance.png",
        )
    )
    figure_paths.append(
        visualisation.plot_length_distributions(
            dataset,
            config.FIGURES_DIR / "02_length_distribution.png",
        )
    )
    figure_paths.append(
        visualisation.plot_length_matching_check(
            dataset,
            config.FIGURES_DIR / "03_cumulative_length.png",
        )
    )
    figure_paths.append(
        visualisation.plot_amino_acid_composition(
            dataset,
            config.FIGURES_DIR / "04_amino_acid_composition.png",
        )
    )
    figure_paths.append(
        visualisation.plot_physicochemical_distributions(
            dataset,
            config.FIGURES_DIR / "05_physicochemical_descriptors.png",
        )
    )
    figure_paths.append(
        visualisation.plot_cluster_size_distribution(
            dataset,
            config.FIGURES_DIR / "06_cluster_sizes.png",
        )
    )

    return figure_paths


def main():
    # Runs the exploratory analysis and writes the figures and summary.
    config.ensure_project_directories()

    try:
        dataset = load_headline_dataset()
    except FileNotFoundError as error:
        print(str(error), flush=True)

        return 1

    positives = dataset.loc[dataset["label"] == 1]
    negatives = dataset.loc[dataset["label"] == 0]

    print("Exploratory analysis of " + HEADLINE_DATASET_NAME, flush=True)
    print("  Sequences: " + str(len(dataset)), flush=True)
    print("  Antimicrobial: " + str(len(positives)), flush=True)
    print("  Presumed non-antimicrobial: " + str(len(negatives)), flush=True)

    positive_summary = summarise_class(positives, "antimicrobial")
    negative_summary = summarise_class(negatives, "presumed_non_antimicrobial")
    cluster_summary = summarise_clusters(dataset)

    print("", flush=True)
    print("  Mean net charge, antimicrobial:              "
          + str(round(positive_summary["net_charge_mean"], 2)), flush=True)
    print("  Mean net charge, presumed non-antimicrobial: "
          + str(round(negative_summary["net_charge_mean"], 2)), flush=True)
    print("  Mean hydrophobic moment, antimicrobial:      "
          + str(round(positive_summary["hydrophobic_moment_mean"], 3)), flush=True)
    print("  Mean hydrophobic moment, presumed negative:  "
          + str(round(negative_summary["hydrophobic_moment_mean"], 3)), flush=True)

    print("", flush=True)
    print("  Clusters at " + str(int(config.CLUSTERING_IDENTITY_THRESHOLD * 100))
          + "% identity: " + str(cluster_summary["clusters"]), flush=True)
    print("  Largest cluster: " + str(cluster_summary["largest_cluster_size"])
          + " sequences", flush=True)
    print("  Sequences in multi-member clusters: "
          + str(cluster_summary["sequences_in_multi_member_clusters"])
          + " (" + str(round(cluster_summary["proportion_in_multi_member_clusters"] * 100, 1))
          + "%)", flush=True)

    print("", flush=True)
    print("Generating figures.", flush=True)
    figure_paths = generate_figures(dataset)

    for figure_path in figure_paths:
        print("  " + str(figure_path), flush=True)

    summary = {
        "dataset": HEADLINE_DATASET_NAME,
        "classes": [positive_summary, negative_summary],
        "clustering": cluster_summary,
        "figures": [str(path.name) for path in figure_paths],
    }

    summary_path = config.REPORTS_DIR / "exploratory_summary.json"

    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print("", flush=True)
    print("Summary written to " + str(summary_path), flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
