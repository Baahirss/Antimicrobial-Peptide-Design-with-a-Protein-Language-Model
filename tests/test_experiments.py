"""Tests for dataset loading, partition selection and feature assembly.

The fixtures write small dataset files into a temporary directory, so the tests
run without depending on anything the pipeline has already produced.
"""

import numpy as np
import pandas as pd
import pytest

from antimicrobial_peptide_design import experiments


@pytest.fixture
def dataset_file(tmp_path):
    # Writes a small prepared dataset file with both split columns.
    frame = pd.DataFrame(
        {
            "sequence_id": ["S1", "S2", "S3", "S4", "S5", "S6"],
            "sequence": [
                "GIGKFLHSAKKFGKAFVGEIMNS",
                "KWKLFKKIEKVGQNIRDGIIKAG",
                "LLGDFFRKSKEKIGKEFKRIVQR",
                "MKTIIALSYIFCLVFADYKDDDDK",
                "MRSLLILVLCFLPLAALGKVFER",
                "MASKQLGVLALSLLLAAGSAQAA",
            ],
            "label": [1, 1, 1, 0, 0, 0],
            "cluster_id": [0, 0, 1, 2, 3, 3],
            "similarity_aware_split": ["train", "train", "test", "train", "test", "test"],
            "random_split": ["train", "test", "train", "test", "train", "test"],
        }
    )

    dataset_path = tmp_path / "strict_ratio_1to1_length_matched.csv"
    frame.to_csv(dataset_path, index=False)

    return dataset_path


def test_dataset_file_name_encodes_the_configuration():
    # Checks that a dataset file name states the scope, ratio and sampling strategy.
    name = experiments.dataset_file_name("permissive", 3, "random")

    assert name == "permissive_ratio_1to3_random.csv"


def test_loading_a_missing_dataset_raises_an_explanatory_error(tmp_path):
    # Checks that a missing dataset points at the script that produces it.
    with pytest.raises(experiments.ExperimentError) as error:
        experiments.load_prepared_dataset(tmp_path / "absent.csv")

    assert "prepare_data.py" in str(error.value)


def test_loading_a_dataset_missing_a_column_raises_an_explanatory_error(tmp_path):
    # Checks that a dataset written by an older pipeline is rejected rather than half-used.
    frame = pd.DataFrame({"sequence": ["GIGKFLH"], "label": [1]})
    dataset_path = tmp_path / "incomplete.csv"
    frame.to_csv(dataset_path, index=False)

    with pytest.raises(experiments.ExperimentError) as error:
        experiments.load_prepared_dataset(dataset_path)

    assert "cluster_id" in str(error.value)
    assert "rerun" in str(error.value)


def test_loading_an_empty_dataset_raises_an_explanatory_error(tmp_path):
    # Checks that a dataset with no rows is reported rather than trained on.
    frame = pd.DataFrame(columns=experiments.REQUIRED_DATASET_COLUMNS)
    dataset_path = tmp_path / "empty.csv"
    frame.to_csv(dataset_path, index=False)

    with pytest.raises(experiments.ExperimentError) as error:
        experiments.load_prepared_dataset(dataset_path)

    assert "no rows" in str(error.value)


def test_loading_a_valid_dataset_returns_every_row(dataset_file):
    # Checks that a complete dataset loads without alteration.
    frame = experiments.load_prepared_dataset(dataset_file)

    assert len(frame) == 6
    assert list(frame["label"]) == [1, 1, 1, 0, 0, 0]


def test_partitions_are_selected_by_split_column(dataset_file):
    # Checks that the two split columns select different partitions of the same dataset.
    frame = experiments.load_prepared_dataset(dataset_file)

    similarity_train, similarity_test = experiments.select_partitions(
        frame, "similarity_aware_split"
    )
    random_train, random_test = experiments.select_partitions(frame, "random_split")

    assert sorted(similarity_test.tolist()) == [2, 4, 5]
    assert sorted(random_test.tolist()) == [1, 3, 5]
    assert len(similarity_train) == 3
    assert len(random_train) == 3


def test_partitions_together_cover_every_row(dataset_file):
    # Checks that no sequence is dropped or counted twice by the partition selection.
    frame = experiments.load_prepared_dataset(dataset_file)
    train_indices, test_indices = experiments.select_partitions(
        frame, "similarity_aware_split"
    )

    combined = sorted(train_indices.tolist() + test_indices.tolist())

    assert combined == list(range(len(frame)))


def test_an_unknown_split_column_raises_an_explanatory_error(dataset_file):
    # Checks that a mistyped split name lists the columns that do exist.
    frame = experiments.load_prepared_dataset(dataset_file)

    with pytest.raises(experiments.ExperimentError) as error:
        experiments.select_partitions(frame, "homology_split")

    assert "similarity_aware_split" in str(error.value)


def test_an_unexpected_split_value_raises_an_explanatory_error(dataset_file):
    # Checks that a third partition label is caught rather than silently ignored.
    frame = experiments.load_prepared_dataset(dataset_file)
    frame.loc[0, "similarity_aware_split"] = "validation"

    with pytest.raises(experiments.ExperimentError) as error:
        experiments.select_partitions(frame, "similarity_aware_split")

    assert "validation" in str(error.value)


def test_an_empty_test_partition_raises_an_explanatory_error(dataset_file):
    # Checks that a split leaving nothing held out is reported before training starts.
    frame = experiments.load_prepared_dataset(dataset_file)
    frame["similarity_aware_split"] = "train"

    with pytest.raises(experiments.ExperimentError) as error:
        experiments.select_partitions(frame, "similarity_aware_split")

    assert "nothing to evaluate" in str(error.value)


def test_composition_features_have_one_row_per_sequence():
    # Checks the shape of the composition representation.
    sequences = ["GIGKFLHSAKKFGKAFVGEIMNS", "KWKLFKKIEKVGQNIRDGIIKAG"]
    features, column_names = experiments.build_feature_matrix(sequences, "composition")

    assert features.shape[0] == 2
    assert features.shape[1] == len(column_names)
    assert np.all(np.isfinite(features))


def test_dipeptide_features_add_four_hundred_columns():
    # Checks that the dipeptide representation adds exactly one column per ordered pair.
    sequences = ["GIGKFLHSAKKFGKAFVGEIMNS", "KWKLFKKIEKVGQNIRDGIIKAG"]

    without, without_names = experiments.build_feature_matrix(sequences, "composition")
    with_dipeptides, with_names = experiments.build_feature_matrix(
        sequences, "composition_with_dipeptides"
    )

    assert len(with_names) - len(without_names) == 400


def test_an_unknown_representation_raises_an_explanatory_error():
    # Checks that a mistyped representation lists the valid options.
    with pytest.raises(experiments.ExperimentError) as error:
        experiments.build_feature_matrix(["GIGKFLH"], "prott5")

    assert "esm2_650m" in str(error.value)


def test_every_representation_has_a_description():
    # Checks that the description table and the representation list cannot drift apart.
    for representation in experiments.FEATURE_REPRESENTATIONS:
        description = experiments.describe_representation(representation)

        assert len(description) > 0


def test_shuffled_control_preserves_composition_and_changes_order():
    # Checks the defining property of the shuffled-sequence control.
    #
    # If composition were not preserved exactly, the control would no longer
    # isolate residue order, and a drop in score could be explained by the
    # composition having changed instead.
    sequences = ["GIGKFLHSAKKFGKAFVGEIMNS", "KWKLFKKIEKVGQNIRDGIIKAG"]
    shuffled = experiments.build_shuffled_control_sequences(sequences, random_seed=42)

    for original, control in zip(sequences, shuffled):
        assert sorted(original) == sorted(control)
        assert len(original) == len(control)

    assert shuffled != sequences


def test_shuffled_control_is_reproducible_for_a_fixed_seed():
    # Checks that the control can be reproduced, as every other step can.
    sequences = ["GIGKFLHSAKKFGKAFVGEIMNS", "KWKLFKKIEKVGQNIRDGIIKAG"]

    first = experiments.build_shuffled_control_sequences(sequences, random_seed=42)
    second = experiments.build_shuffled_control_sequences(sequences, random_seed=42)

    assert first == second


def test_shuffled_control_leaves_composition_features_unchanged():
    # Checks that composition features cannot distinguish a shuffled sequence from the original.
    #
    # Amino acid composition is invariant to order by definition, so the
    # shuffled control is expected to produce an identical composition vector.
    # The control is therefore informative about order-dependent features only,
    # which is worth having pinned down rather than assumed.
    sequences = ["GIGKFLHSAKKFGKAFVGEIMNS"]
    shuffled = experiments.build_shuffled_control_sequences(sequences, random_seed=42)

    original_features, names = experiments.build_feature_matrix(sequences, "composition")
    shuffled_features, _ = experiments.build_feature_matrix(shuffled, "composition")

    composition_columns = []

    for position, name in enumerate(names):
        if name.startswith("aac_"):
            composition_columns.append(position)

    assert len(composition_columns) == 20
    assert np.allclose(
        original_features[:, composition_columns],
        shuffled_features[:, composition_columns],
    )
