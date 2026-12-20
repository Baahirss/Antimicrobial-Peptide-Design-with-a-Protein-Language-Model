"""Tests for filtering, deduplication and negative sampling.

The fixtures below are small hand-written frames rather than real downloads, so
the tests run without network access and without any data file being present.
"""

import pandas as pd
import pytest

from antimicrobial_peptide_design import data_loader
from antimicrobial_peptide_design import preprocessing


def build_positive_row(sequence_id, sequence, n_terminal_modification=None, c_terminal_modification=None, has_unusual_amino_acid=False, bond_types="", has_antimicrobial_measurement=True):
    # Builds one DBAASP-shaped row for use in the test fixtures.
    row = {
        "sequence_id": sequence_id,
        "sequence": sequence,
        "sequence_length": len(sequence),
        "source_database": "DBAASP",
        "name": "test peptide",
        "n_terminal_modification": n_terminal_modification,
        "c_terminal_modification": c_terminal_modification,
        "has_unusual_amino_acid": has_unusual_amino_acid,
        "bond_types": bond_types,
        "has_antimicrobial_measurement": has_antimicrobial_measurement,
    }

    return row


def build_negative_row(sequence_id, sequence):
    # Builds one UniProt-shaped row for use in the test fixtures.
    row = {
        "sequence_id": sequence_id,
        "sequence": sequence,
        "sequence_length": len(sequence),
        "source_database": "UniProtKB/Swiss-Prot",
        "name": "test protein",
        "n_terminal_modification": None,
        "c_terminal_modification": None,
        "has_unusual_amino_acid": False,
        "bond_types": "",
        "has_antimicrobial_measurement": False,
    }

    return row


@pytest.fixture
def positive_fixture():
    # Provides a small positive frame covering each filter the pipeline applies.
    rows = [
        build_positive_row("P_KEEP_1", "GIGKFLHSAKKFGKAFVGEIMNS"),
        build_positive_row("P_KEEP_2", "KWKLFKKIEKVGQNIRDGIIKAG"),
        build_positive_row("P_NO_ACTIVITY", "AAAAKKKKLLLLGGGGAAAA", has_antimicrobial_measurement=False),
        build_positive_row("P_MODIFIED", "LLGDFFRKSKEKIGKEFKRIV", c_terminal_modification="AMD"),
        build_positive_row("P_UNUSUAL", "GIGAVLKVLTTGLPALISWIK", has_unusual_amino_acid=True),
        build_positive_row("P_CYCLIC", "RRWWRRWWRRWWRRWW", bond_types="DSB"),
        build_positive_row("P_NON_STANDARD", "GIGKXLHSAKKFGKAFVGEI"),
        build_positive_row("P_TOO_SHORT", "GIGKF"),
        build_positive_row("P_DUPLICATE", "GIGKFLHSAKKFGKAFVGEIMNS"),
    ]

    frame = pd.DataFrame(rows, columns=data_loader.STANDARD_COLUMNS)

    return frame


@pytest.fixture
def negative_pool_fixture():
    # Provides a presumed-negative pool spanning a range of lengths.
    rows = []

    for index in range(200):
        length = 10 + (index % 45)
        sequence = ("ACDEFGHIKLMNPQRSTVWY" * 5)[:length]
        # Vary the sequence so that deduplication does not remove the pool.
        sequence = sequence[:-1] + "ACDEFGHIKLMNPQRSTVWY"[index % 20]
        rows.append(build_negative_row("N_" + str(index), sequence))

    frame = pd.DataFrame(rows, columns=data_loader.STANDARD_COLUMNS)
    frame = frame.loc[~frame["sequence"].duplicated(keep="first")].reset_index(drop=True)

    return frame


def test_standard_amino_acid_check_accepts_a_valid_sequence():
    # Checks that a sequence of standard residues is accepted.
    assert preprocessing.sequence_contains_only_standard_amino_acids("GIGKFLHSAK")


def test_standard_amino_acid_check_rejects_non_standard_residues():
    # Checks that a sequence containing an ambiguity code is rejected.
    assert not preprocessing.sequence_contains_only_standard_amino_acids("GIGKXLHSAK")


def test_standard_amino_acid_check_rejects_an_empty_sequence():
    # Checks that an empty sequence is treated as invalid rather than trivially valid.
    assert not preprocessing.sequence_contains_only_standard_amino_acids("")


def test_positive_filtering_removes_peptides_without_measured_activity(positive_fixture):
    # Checks that a DBAASP entry with no activity measurement is not treated as a positive.
    filtered, _ = preprocessing.filter_positive_sequences(positive_fixture)

    assert "P_NO_ACTIVITY" not in filtered["sequence_id"].tolist()


def test_positive_filtering_removes_modified_peptides(positive_fixture):
    # Checks that peptides the sequence-only model cannot represent are excluded.
    filtered, _ = preprocessing.filter_positive_sequences(positive_fixture)
    remaining_ids = filtered["sequence_id"].tolist()

    assert "P_MODIFIED" not in remaining_ids
    assert "P_UNUSUAL" not in remaining_ids
    assert "P_CYCLIC" not in remaining_ids


def test_positive_filtering_removes_non_standard_and_short_sequences(positive_fixture):
    # Checks the alphabet and length filters.
    filtered, _ = preprocessing.filter_positive_sequences(positive_fixture)
    remaining_ids = filtered["sequence_id"].tolist()

    assert "P_NON_STANDARD" not in remaining_ids
    assert "P_TOO_SHORT" not in remaining_ids


def test_positive_filtering_removes_exact_duplicates(positive_fixture):
    # Checks that a repeated sequence is kept only once.
    filtered, _ = preprocessing.filter_positive_sequences(positive_fixture)

    assert len(filtered["sequence"].unique()) == len(filtered)


def test_positive_filtering_keeps_the_valid_peptides(positive_fixture):
    # Checks that peptides meeting every rule survive.
    filtered, _ = preprocessing.filter_positive_sequences(positive_fixture)
    remaining_ids = filtered["sequence_id"].tolist()

    assert "P_KEEP_1" in remaining_ids
    assert "P_KEEP_2" in remaining_ids


def test_positive_filtering_log_records_every_step(positive_fixture):
    # Checks that the filtering log accounts for each filter, for reproducibility.
    _, filter_log = preprocessing.filter_positive_sequences(positive_fixture)
    filter_names = [step["filter"] for step in filter_log]

    assert "requires_measured_activity_against_named_species" in filter_names
    assert "excludes_n_terminal_modifications" in filter_names
    assert "excludes_disallowed_c_terminal_modifications" in filter_names
    assert "excludes_disallowed_bond_types" in filter_names
    assert "removes_exact_duplicate_sequences" in filter_names


def test_positive_filtering_log_counts_are_consistent(positive_fixture):
    # Checks that each log entry's removal count matches its before and after counts.
    _, filter_log = preprocessing.filter_positive_sequences(positive_fixture)

    for step in filter_log:
        expected_removed = step["sequences_before"] - step["sequences_after"]

        assert step["sequences_removed"] == expected_removed


def test_filtering_everything_raises_an_explanatory_error():
    # Checks that an empty result produces a useful message rather than an empty frame.
    rows = [build_positive_row("P_1", "GIGKF", has_antimicrobial_measurement=False)]
    frame = pd.DataFrame(rows, columns=data_loader.STANDARD_COLUMNS)

    with pytest.raises(preprocessing.PreprocessingError) as error:
        preprocessing.filter_positive_sequences(frame)

    assert "No positive sequences survived" in str(error.value)


def test_negative_filtering_removes_sequences_shared_with_the_positives(negative_pool_fixture):
    # Checks that a sequence appearing in both sources is not used as a presumed negative.
    shared_sequence = negative_pool_fixture["sequence"].iloc[0]
    filtered, _ = preprocessing.filter_negative_pool(negative_pool_fixture, [shared_sequence])

    assert shared_sequence not in filtered["sequence"].tolist()


def test_balanced_dataset_has_equal_class_counts(positive_fixture, negative_pool_fixture):
    # Checks that the headline one-to-one ratio produces a balanced dataset.
    positives, _ = preprocessing.filter_positive_sequences(positive_fixture)
    negatives, _ = preprocessing.filter_negative_pool(
        negative_pool_fixture,
        positives["sequence"].tolist(),
    )

    dataset, _ = preprocessing.build_labelled_dataset(positives, negatives, 1, "random", 42)

    assert (dataset["label"] == 1).sum() == (dataset["label"] == 0).sum()


def test_sensitivity_ratio_produces_three_negatives_per_positive(positive_fixture, negative_pool_fixture):
    # Checks the imbalanced sensitivity dataset.
    positives, _ = preprocessing.filter_positive_sequences(positive_fixture)
    negatives, _ = preprocessing.filter_negative_pool(
        negative_pool_fixture,
        positives["sequence"].tolist(),
    )

    dataset, _ = preprocessing.build_labelled_dataset(positives, negatives, 3, "random", 42)
    positive_count = (dataset["label"] == 1).sum()
    negative_count = (dataset["label"] == 0).sum()

    assert negative_count == positive_count * 3


def test_negatives_are_labelled_as_presumed_rather_than_confirmed(positive_fixture, negative_pool_fixture):
    # Checks that the negative label basis records that these are presumed negatives.
    positives, _ = preprocessing.filter_positive_sequences(positive_fixture)
    negatives, _ = preprocessing.filter_negative_pool(
        negative_pool_fixture,
        positives["sequence"].tolist(),
    )

    dataset, _ = preprocessing.build_labelled_dataset(positives, negatives, 1, "random", 42)
    negative_rows = dataset.loc[dataset["label"] == 0]

    for basis in negative_rows["label_basis"]:
        assert basis == "presumed_negative_no_antimicrobial_annotation"


def test_dataset_construction_is_reproducible_from_a_seed(positive_fixture, negative_pool_fixture):
    # Checks that the same seed produces exactly the same dataset.
    positives, _ = preprocessing.filter_positive_sequences(positive_fixture)
    negatives, _ = preprocessing.filter_negative_pool(
        negative_pool_fixture,
        positives["sequence"].tolist(),
    )

    first, _ = preprocessing.build_labelled_dataset(positives, negatives, 1, "length_matched", 42)
    second, _ = preprocessing.build_labelled_dataset(positives, negatives, 1, "length_matched", 42)

    assert first["sequence"].tolist() == second["sequence"].tolist()


def test_different_seeds_produce_different_negative_samples(positive_fixture, negative_pool_fixture):
    # Checks that the seed genuinely controls which negatives are drawn.
    positives, _ = preprocessing.filter_positive_sequences(positive_fixture)
    negatives, _ = preprocessing.filter_negative_pool(
        negative_pool_fixture,
        positives["sequence"].tolist(),
    )

    first, _ = preprocessing.build_labelled_dataset(positives, negatives, 1, "random", 42)
    second, _ = preprocessing.build_labelled_dataset(positives, negatives, 1, "random", 99)

    first_negatives = set(first.loc[first["label"] == 0, "sequence"])
    second_negatives = set(second.loc[second["label"] == 0, "sequence"])

    assert first_negatives != second_negatives


def test_unknown_sampling_strategy_raises_an_explanatory_error(positive_fixture, negative_pool_fixture):
    # Checks that a mistyped strategy name fails loudly and lists the valid options.
    positives, _ = preprocessing.filter_positive_sequences(positive_fixture)
    negatives, _ = preprocessing.filter_negative_pool(
        negative_pool_fixture,
        positives["sequence"].tolist(),
    )

    with pytest.raises(preprocessing.PreprocessingError) as error:
        preprocessing.build_labelled_dataset(positives, negatives, 1, "stratified", 42)

    assert "length_matched" in str(error.value)


def test_requesting_more_negatives_than_available_raises_an_explanatory_error(positive_fixture):
    # Checks that an undersized pool produces a message naming the shortfall.
    positives, _ = preprocessing.filter_positive_sequences(positive_fixture)

    tiny_pool = pd.DataFrame(
        [build_negative_row("N_1", "ACDEFGHIKLMNPQRST")],
        columns=data_loader.STANDARD_COLUMNS,
    )

    with pytest.raises(preprocessing.PreprocessingError) as error:
        preprocessing.build_labelled_dataset(positives, tiny_pool, 3, "random", 42)

    message = str(error.value)

    assert "are required" in message
    assert "lower the ratio" in message


