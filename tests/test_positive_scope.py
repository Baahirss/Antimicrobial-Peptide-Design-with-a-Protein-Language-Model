"""Tests for the configurable positive-set scope.

The scope decides which post-translational modifications disqualify a peptide
from the positive set. It is configurable because the two groups of
modifications are not equivalent: some make the amino acid sequence an
incomplete description of the molecule that was tested, and some do not.

Because the scope presets mutate module-level settings, every test here restores
the original values afterwards.
"""

import pandas as pd
import pytest

from antimicrobial_peptide_design import config
from antimicrobial_peptide_design import data_loader
from antimicrobial_peptide_design import preprocessing


@pytest.fixture(autouse=True)
def restore_scope():
    # Restores the configured scope after each test, so one test cannot affect another.
    original_amidation = config.EXCLUDE_C_TERMINAL_AMIDATION
    original_bonds = list(config.ALLOWED_INTRACHAIN_BOND_TYPES)

    yield

    config.EXCLUDE_C_TERMINAL_AMIDATION = original_amidation
    config.ALLOWED_INTRACHAIN_BOND_TYPES = original_bonds


def build_row(sequence_id, sequence, n_terminal=None, c_terminal=None, bond_types=""):
    # Builds one DBAASP-shaped row for use in the scope fixtures.
    row = {
        "sequence_id": sequence_id,
        "sequence": sequence,
        "sequence_length": len(sequence),
        "source_database": "DBAASP",
        "name": "test peptide",
        "n_terminal_modification": n_terminal,
        "c_terminal_modification": c_terminal,
        "has_unusual_amino_acid": False,
        "bond_types": bond_types,
        "has_antimicrobial_measurement": True,
    }

    return row


@pytest.fixture
def scope_fixture():
    # Provides one peptide per modification category.
    rows = [
        build_row("LINEAR", "GIGKFLHSAKKFGKAFVGEIMNS"),
        build_row("AMIDATED", "KWKLFKKIEKVGQNIRDGIIKAG", c_terminal="AMD"),
        build_row("ACETYLATED", "LLGDFFRKSKEKIGKEFKRIVQR", n_terminal="ACT"),
        build_row("ESTERIFIED", "RRWWRRWWRRWWRRWWRRWW", c_terminal="OME"),
        build_row("DISULPHIDE", "GIGAVLKVLTTGLPALISWIKC", bond_types="DSB"),
        build_row("THIOETHER", "ITSISLCTPGCKTGALMGCNMK", bond_types="TIE"),
        build_row("MIXED_BONDS", "GLFDIVKKVVGALGSLCKRKWC", bond_types="DSB;TIE"),
    ]

    frame = pd.DataFrame(rows, columns=data_loader.STANDARD_COLUMNS)

    return frame


def surviving_ids(frame):
    # Returns the identifiers that survive positive-set filtering under the current scope.
    filtered, _ = preprocessing.filter_positive_sequences(frame)
    identifiers = filtered["sequence_id"].tolist()

    return identifiers


def test_applying_an_unknown_scope_raises_an_explanatory_error():
    # Checks that a mistyped scope name fails loudly and lists the valid options.
    with pytest.raises(ValueError) as error:
        config.apply_positive_scope("lenient")

    assert "permissive" in str(error.value)


def test_strict_scope_excludes_amidation_and_all_bonds(scope_fixture):
    # Checks that the strict scope keeps only fully unmodified linear peptides.
    config.apply_positive_scope("strict")
    identifiers = surviving_ids(scope_fixture)

    assert identifiers == ["LINEAR"]


def test_permissive_scope_keeps_amidation_and_disulphides(scope_fixture):
    # Checks that the permissive scope restores the peptides whose sequence is still complete.
    config.apply_positive_scope("permissive")
    identifiers = surviving_ids(scope_fixture)

    assert "LINEAR" in identifiers
    assert "AMIDATED" in identifiers
    assert "DISULPHIDE" in identifiers


def test_permissive_scope_still_excludes_n_terminal_modification(scope_fixture):
    # Checks that an N-terminal group is excluded under both scopes, because the string is incomplete.
    config.apply_positive_scope("permissive")
    identifiers = surviving_ids(scope_fixture)

    assert "ACETYLATED" not in identifiers


def test_permissive_scope_still_excludes_other_c_terminal_modifications(scope_fixture):
    # Checks that amidation is the only C-terminal modification the permissive scope allows.
    config.apply_positive_scope("permissive")
    identifiers = surviving_ids(scope_fixture)

    assert "ESTERIFIED" not in identifiers


def test_permissive_scope_still_excludes_thioether_bonds(scope_fixture):
    # Checks that lantibiotics stay excluded, because their residues are post-translationally altered.
    config.apply_positive_scope("permissive")
    identifiers = surviving_ids(scope_fixture)

    assert "THIOETHER" not in identifiers


def test_a_peptide_with_one_disallowed_bond_is_excluded(scope_fixture):
    # Checks that an allowed bond does not excuse a disallowed one on the same peptide.
    config.apply_positive_scope("permissive")
    identifiers = surviving_ids(scope_fixture)

    assert "MIXED_BONDS" not in identifiers


def test_permissive_scope_keeps_more_sequences_than_strict(scope_fixture):
    # Checks the direction of the trade-off the two scopes represent.
    config.apply_positive_scope("strict")
    strict_count = len(surviving_ids(scope_fixture))

    config.apply_positive_scope("permissive")
    permissive_count = len(surviving_ids(scope_fixture))

    assert permissive_count > strict_count


def test_bond_type_parsing_handles_an_empty_value():
    # Checks that a peptide with no bonds parses to an empty list rather than a one-item list.
    assert preprocessing.parse_bond_types("") == []
    assert preprocessing.parse_bond_types(None) == []


def test_bond_type_parsing_splits_several_codes():
    # Checks that several bond codes stored in one column are read back separately.
    codes = preprocessing.parse_bond_types("DSB;TIE")

    assert sorted(codes) == ["DSB", "TIE"]


def test_an_unspecified_bond_is_never_allowed():
    # Checks that a bond with no type code does not pass simply because the code is missing.
    config.apply_positive_scope("permissive")

    assert not preprocessing.has_only_allowed_bonds("UNSPECIFIED")
