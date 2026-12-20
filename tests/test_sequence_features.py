"""Tests for the classical sequence feature calculations.

The expected values here are worked out by hand from the published scales so
that the tests check the arithmetic rather than simply recording whatever the
implementation currently returns.
"""

import math

import pytest

from antimicrobial_peptide_design import sequence_features


def test_amino_acid_composition_sums_to_one():
    # Checks that the twenty composition fractions account for the whole sequence.
    composition = sequence_features.calculate_amino_acid_composition("ACDEFGHIKLMNPQRSTVWY")
    total = sum(composition.values())

    assert math.isclose(total, 1.0, rel_tol=1e-9)


def test_amino_acid_composition_counts_repeats():
    # Checks that a repeated residue produces the correct fraction.
    composition = sequence_features.calculate_amino_acid_composition("AAAAKKKKLLLLGGGG")

    assert math.isclose(composition["aac_A"], 0.25, rel_tol=1e-9)
    assert math.isclose(composition["aac_K"], 0.25, rel_tol=1e-9)
    assert math.isclose(composition["aac_C"], 0.0, abs_tol=1e-9)


def test_dipeptide_composition_has_four_hundred_features():
    # Checks that every ordered residue pair is represented, including absent ones.
    composition = sequence_features.calculate_dipeptide_composition("AKAKAK")

    assert len(composition) == 400


def test_dipeptide_composition_sums_to_one():
    # Checks that the dipeptide fractions account for every adjacent pair.
    composition = sequence_features.calculate_dipeptide_composition("AKAKAK")
    total = sum(composition.values())

    assert math.isclose(total, 1.0, rel_tol=1e-9)


def test_net_charge_counts_basic_and_acidic_residues():
    # Checks the net charge against a hand-counted example.
    # KKRR contributes +4, DD contributes -2, so the net charge is +2.
    net_charge = sequence_features.calculate_net_charge("KKRRDDAAAAAA")

    assert math.isclose(net_charge, 2.0, rel_tol=1e-9)


def test_net_charge_counts_histidine_fractionally():
    # Checks that histidine contributes a fraction of a positive charge, not a whole one.
    net_charge = sequence_features.calculate_net_charge("HHHHHHHHHH")
    expected = 10 * sequence_features.HISTIDINE_CHARGE_FRACTION

    assert math.isclose(net_charge, expected, rel_tol=1e-9)


def test_mean_hydropathy_matches_kyte_doolittle_values():
    # Checks the mean hydropathy against the published scale for a two-residue sequence.
    # Isoleucine is 4.5 and valine is 4.2, so the mean is 4.35.
    mean_hydropathy = sequence_features.calculate_mean_hydropathy("IV")

    assert math.isclose(mean_hydropathy, 4.35, rel_tol=1e-9)


def test_hydrophobic_moment_is_zero_for_a_uniform_sequence_over_a_full_turn():
    # Checks that a sequence of identical residues spanning whole helical turns has no amphipathicity.
    # At 120 degrees per residue, three identical residues are evenly spaced
    # around the helical wheel, so the vectors cancel exactly.
    moment = sequence_features.calculate_hydrophobic_moment("LLL", angle_degrees=120.0)

    assert moment == pytest.approx(0.0, abs=1e-9)


def test_hydrophobic_moment_is_positive_for_an_amphipathic_pattern():
    # Checks that an alternating polar and non-polar pattern produces a non-zero moment.
    moment = sequence_features.calculate_hydrophobic_moment("LKLKLKLKLKLK")

    assert moment > 0.0


def test_aromaticity_counts_only_aromatic_residues():
    # Checks that the aromatic fraction uses only phenylalanine, tryptophan and tyrosine.
    aromaticity = sequence_features.calculate_aromaticity("FWYAAAAA")

    assert math.isclose(aromaticity, 3.0 / 8.0, rel_tol=1e-9)


def test_feature_frame_has_one_row_per_sequence():
    # Checks that the feature matrix is built with one row per input sequence.
    sequences = ["GIGKFLHSAK", "KWKLFKKIEK", "AAAAAAAAAA"]
    frame = sequence_features.build_feature_frame(sequences)

    assert len(frame) == 3


def test_feature_frame_contains_no_missing_values():
    # Checks that feature extraction never produces missing values for valid sequences.
    sequences = ["GIGKFLHSAK", "KWKLFKKIEK", "AAAAAAAAAA"]
    frame = sequence_features.build_feature_frame(sequences)

    assert not frame.isna().any().any()


def test_feature_frame_with_dipeptides_is_wider():
    # Checks that requesting dipeptide features adds the 400 extra columns.
    sequences = ["GIGKFLHSAK"]
    without_dipeptides = sequence_features.build_feature_frame(sequences, include_dipeptides=False)
    with_dipeptides = sequence_features.build_feature_frame(sequences, include_dipeptides=True)

    assert len(with_dipeptides.columns) == len(without_dipeptides.columns) + 400


def test_invalid_residue_raises_an_explanatory_error():
    # Checks that a non-standard residue is rejected rather than silently ignored.
    with pytest.raises(sequence_features.FeatureExtractionError) as error:
        sequence_features.calculate_amino_acid_composition("GIGKXLHSAK")

    assert "standard amino acids" in str(error.value)


def test_empty_sequence_raises_an_explanatory_error():
    # Checks that an empty sequence produces a useful message rather than a division error.
    with pytest.raises(sequence_features.FeatureExtractionError) as error:
        sequence_features.calculate_amino_acid_composition("")

    assert "empty" in str(error.value).lower()


def test_shuffling_preserves_amino_acid_composition():
    # Checks that the shuffled-sequence control changes order without changing composition.
    original = "GIGKFLHSAKKFGKAFVGEIMNS"
    shuffled = sequence_features.shuffle_sequence(original, random_seed=42)

    assert sorted(original) == sorted(shuffled)


def test_shuffling_is_reproducible_from_a_seed():
    # Checks that the same seed produces the same permutation, as reproducibility requires.
    original = "GIGKFLHSAKKFGKAFVGEIMNS"
    first = sequence_features.shuffle_sequence(original, random_seed=7)
    second = sequence_features.shuffle_sequence(original, random_seed=7)

    assert first == second


def test_shuffling_a_collection_is_reproducible_from_one_seed():
    # Checks that shuffling a whole dataset is reproducible from a single seed.
    sequences = ["GIGKFLHSAK", "KWKLFKKIEK", "RRWWRRWWRR"]
    first = sequence_features.shuffle_sequences(sequences, random_seed=11)
    second = sequence_features.shuffle_sequences(sequences, random_seed=11)

    assert first == second
