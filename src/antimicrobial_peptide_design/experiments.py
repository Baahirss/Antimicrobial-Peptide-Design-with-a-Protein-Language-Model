"""Loading prepared datasets and assembling feature matrices for an experiment.

This module sits between the prepared dataset files and the training code. It
exists so that the two things an experiment must get right are decided in one
place rather than in every script.

The first is that features, labels and cluster assignments stay aligned. They
are read from one frame and sliced with one index, so a reordering cannot put a
sequence's features against another sequence's label.

The second is that a partition is selected by name rather than by position.
Each prepared dataset carries both a similarity-aware and a random split as
columns, and the comparison between them is one of the project's results, so the
choice has to be explicit at the point of use.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from . import embedding_extractor
from . import sequence_features


class ExperimentError(RuntimeError):
    """Raised when a dataset or feature matrix cannot be assembled."""


# Columns every prepared dataset file is expected to carry.
REQUIRED_DATASET_COLUMNS = [
    "sequence_id",
    "sequence",
    "label",
    "cluster_id",
    "similarity_aware_split",
    "random_split",
]

# The feature representations the project compares.
FEATURE_REPRESENTATIONS = [
    "composition",
    "composition_with_dipeptides",
    "esm2_8m",
    "esm2_150m",
    "esm2_650m",
]


def dataset_file_name(scope_name, negatives_per_positive, sampling_strategy):
    # Builds the file name of one prepared dataset variant.
    name = (
        scope_name + "_ratio_1to" + str(negatives_per_positive)
        + "_" + sampling_strategy + ".csv"
    )

    return name


def load_prepared_dataset(dataset_path):
    # Reads one prepared dataset file and checks that it carries everything an experiment needs.
    dataset_path = Path(dataset_path)

    if not dataset_path.exists():
        raise ExperimentError(
            "No prepared dataset at " + str(dataset_path) + ". Run "
            "scripts/prepare_data.py first, and check that the scope and ratio "
            "in the file name match the experiment being run."
        )

    frame = pd.read_csv(dataset_path)

    missing_columns = []

    for column_name in REQUIRED_DATASET_COLUMNS:
        if column_name not in frame.columns:
            missing_columns.append(column_name)

    if len(missing_columns) > 0:
        raise ExperimentError(
            "The dataset at " + str(dataset_path) + " is missing the columns: "
            + ", ".join(missing_columns) + ". This usually means the file was "
            "written by an older version of scripts/prepare_data.py, so rerun "
            "that script rather than editing the file."
        )

    if len(frame) == 0:
        raise ExperimentError(
            "The dataset at " + str(dataset_path) + " holds no rows. Check the "
            "preprocessing report for the filter that removed everything."
        )

    return frame


def select_partitions(frame, split_column):
    # Returns the row positions of the training and test partitions under one split.
    if split_column not in frame.columns:
        raise ExperimentError(
            "There is no split column called " + str(split_column) + " in this "
            "dataset. The prepared datasets carry 'similarity_aware_split' and "
            "'random_split'."
        )

    split_values = frame[split_column].to_numpy()
    distinct_values = set(pd.unique(split_values).tolist())

    unexpected_values = distinct_values - {"train", "test"}

    if len(unexpected_values) > 0:
        raise ExperimentError(
            "The column " + str(split_column) + " contains values other than "
            "'train' and 'test': " + str(sorted(unexpected_values)) + "."
        )

    train_indices = np.where(split_values == "train")[0]
    test_indices = np.where(split_values == "test")[0]

    if len(train_indices) == 0:
        raise ExperimentError(
            "The training partition of " + str(split_column) + " is empty, so "
            "there is nothing to fit. Check the split report for this dataset."
        )

    if len(test_indices) == 0:
        raise ExperimentError(
            "The test partition of " + str(split_column) + " is empty, so there "
            "is nothing to evaluate. Check the split report for this dataset."
        )

    return train_indices, test_indices


def build_feature_matrix(sequences, representation, model_key=None, pooling_strategy="mean", force_recompute=False, progress_callback=None):
    # Builds the feature matrix for one representation, as a plain array with its column names.
    #
    # The two composition representations are computed from the sequence
    # directly. The three protein language model representations are frozen
    # embeddings, extracted once and cached, because the model is never
    # fine-tuned in this project and the embedding of a sequence therefore never
    # changes between experiments.
    if representation not in FEATURE_REPRESENTATIONS:
        raise ExperimentError(
            "Unknown feature representation: " + str(representation) + ". The "
            "representations this project compares are: "
            + ", ".join(FEATURE_REPRESENTATIONS) + "."
        )

    if representation == "composition":
        frame = sequence_features.build_feature_frame(sequences, include_dipeptides=False)

        return frame.to_numpy(dtype=float), list(frame.columns)

    if representation == "composition_with_dipeptides":
        frame = sequence_features.build_feature_frame(sequences, include_dipeptides=True)

        return frame.to_numpy(dtype=float), list(frame.columns)

    if model_key is None:
        model_key = representation

    # get_embeddings returns the array alongside metadata recording the model,
    # the device and whether the cache was used. Only the array is needed here;
    # the metadata is written into the embedding cache beside the array.
    embeddings, _ = embedding_extractor.get_embeddings(
        sequences,
        model_key=model_key,
        pooling_strategy=pooling_strategy,
        force_recompute=force_recompute,
        progress_callback=progress_callback,
    )

    column_names = []

    for dimension in range(embeddings.shape[1]):
        column_names.append(representation + "_" + pooling_strategy + "_" + str(dimension))

    return np.asarray(embeddings, dtype=float), column_names


def describe_representation(representation, pooling_strategy="mean"):
    # Returns a short human-readable description of a feature representation, for reports.
    descriptions = {
        "composition": "amino acid composition with physicochemical features",
        "composition_with_dipeptides": "amino acid and dipeptide composition with physicochemical features",
        "esm2_8m": "frozen ESM-2 8M embeddings, " + pooling_strategy + " pooled",
        "esm2_150m": "frozen ESM-2 150M embeddings, " + pooling_strategy + " pooled",
        "esm2_650m": "frozen ESM-2 650M embeddings, " + pooling_strategy + " pooled",
    }

    if representation not in descriptions:
        raise ExperimentError(
            "No description for the representation " + str(representation) + "."
        )

    return descriptions[representation]


def build_shuffled_control_sequences(sequences, random_seed=None):
    # Returns composition-preserving shuffles of the sequences, for the negative control.
    #
    # Shuffling a sequence keeps its amino acid composition exactly and destroys
    # the order. A model that scores as well on shuffled sequences as on real
    # ones is reading composition alone, whatever representation it was given.
    # This is the control that distinguishes a protein language model's
    # contribution from a count of residues.
    if random_seed is None:
        random_seed = config.RANDOM_SEED

    shuffled = sequence_features.shuffle_sequences(sequences, random_seed)

    return shuffled
