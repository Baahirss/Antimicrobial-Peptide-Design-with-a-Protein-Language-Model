"""Classical sequence-derived features used as the baseline representation.

These features are the comparison the protein language model has to beat. They
are deliberately the ones that the antimicrobial peptide literature has used for
years: amino acid composition, dipeptide composition, and a small set of
physicochemical descriptors motivated by the proposed membrane-disruption
mechanism, namely net charge, hydrophobicity and amphipathicity.

Xu et al. (2021) found random forests, support vector machines and gradient
boosting on features of this kind to be the strongest classical performers in a
controlled comparison, so this is a fair baseline rather than a convenient one.

Two published scales are used:

    Kyte and Doolittle (1982), J Mol Biol 157(1):105-132, hydropathy index.
    Eisenberg et al. (1984), J Mol Biol 179(1):125-142, consensus scale,
    used for the hydrophobic moment because that is the scale the hydrophobic
    moment was defined on.
"""

import math

import numpy as np
import pandas as pd

from . import config


class FeatureExtractionError(ValueError):
    """Raised when a sequence cannot be converted into features."""


# Kyte and Doolittle (1982) hydropathy index.
KYTE_DOOLITTLE_HYDROPATHY = {
    "A": 1.8,
    "R": -4.5,
    "N": -3.5,
    "D": -3.5,
    "C": 2.5,
    "Q": -3.5,
    "E": -3.5,
    "G": -0.4,
    "H": -3.2,
    "I": 4.5,
    "L": 3.8,
    "K": -3.9,
    "M": 1.9,
    "F": 2.8,
    "P": -1.6,
    "S": -0.8,
    "T": -0.7,
    "W": -0.9,
    "Y": -1.3,
    "V": 4.2,
}

# Eisenberg et al. (1984) normalised consensus hydrophobicity scale.
EISENBERG_CONSENSUS = {
    "A": 0.62,
    "R": -2.53,
    "N": -0.78,
    "D": -0.90,
    "C": 0.29,
    "Q": -0.85,
    "E": -0.74,
    "G": 0.48,
    "H": -0.40,
    "I": 1.38,
    "L": 1.06,
    "K": -1.50,
    "M": 0.64,
    "F": 1.19,
    "P": 0.12,
    "S": -0.18,
    "T": -0.05,
    "W": 0.81,
    "Y": 0.26,
    "V": 1.08,
}

# Residues treated as positively and negatively charged at physiological pH.
POSITIVELY_CHARGED_RESIDUES = ["K", "R"]
NEGATIVELY_CHARGED_RESIDUES = ["D", "E"]

# Histidine is only partly protonated near pH 7.4. A fractional contribution is
# used rather than counting it as a full positive charge or ignoring it.
HISTIDINE_CHARGE_FRACTION = 0.1

AROMATIC_RESIDUES = ["F", "W", "Y"]

# The angle between consecutive residues in an ideal alpha helix, in degrees.
# The hydrophobic moment is evaluated at this angle because the amphipathic
# helix is the structure most often proposed for membrane-active peptides.
ALPHA_HELIX_ANGLE_DEGREES = 100.0


def validate_sequence(sequence):
    # Raises an explanatory error when a sequence cannot be used for feature extraction.
    if sequence is None:
        raise FeatureExtractionError(
            "A sequence of None was passed to feature extraction. Filter "
            "missing sequences out during preprocessing before reaching this "
            "point."
        )

    if len(sequence) == 0:
        raise FeatureExtractionError(
            "An empty sequence was passed to feature extraction. Empty "
            "sequences should be removed by the length filter in "
            "preprocessing.filter_positive_sequences."
        )

    for residue in sequence:
        if residue not in config.STANDARD_AMINO_ACIDS:
            raise FeatureExtractionError(
                "The sequence contains '" + str(residue) + "', which is not "
                "one of the twenty standard amino acids. Sequences with "
                "non-standard residues should be removed by "
                "preprocessing.sequence_contains_only_standard_amino_acids "
                "before feature extraction."
            )

    return True


def calculate_amino_acid_composition(sequence):
    # Calculates the fraction of each of the twenty standard amino acids in a sequence.
    validate_sequence(sequence)

    sequence_length = len(sequence)
    composition = {}

    for amino_acid in config.STANDARD_AMINO_ACIDS:
        count = sequence.count(amino_acid)
        composition["aac_" + amino_acid] = count / sequence_length

    return composition


def calculate_dipeptide_composition(sequence):
    # Calculates the fraction of each of the 400 possible residue pairs in a sequence.
    validate_sequence(sequence)

    composition = {}

    for first_residue in config.STANDARD_AMINO_ACIDS:
        for second_residue in config.STANDARD_AMINO_ACIDS:
            key = "dpc_" + first_residue + second_residue
            composition[key] = 0.0

    pair_count = len(sequence) - 1

    if pair_count <= 0:
        return composition

    for position in range(pair_count):
        pair = sequence[position:position + 2]
        key = "dpc_" + pair
        composition[key] = composition[key] + 1.0

    for key in composition:
        composition[key] = composition[key] / pair_count

    return composition


def calculate_net_charge(sequence):
    # Calculates the approximate net charge of a sequence at physiological pH.
    validate_sequence(sequence)

    positive_count = 0

    for residue in POSITIVELY_CHARGED_RESIDUES:
        positive_count = positive_count + sequence.count(residue)

    negative_count = 0

    for residue in NEGATIVELY_CHARGED_RESIDUES:
        negative_count = negative_count + sequence.count(residue)

    histidine_contribution = sequence.count("H") * HISTIDINE_CHARGE_FRACTION
    net_charge = positive_count + histidine_contribution - negative_count

    return net_charge


def calculate_mean_hydropathy(sequence):
    # Calculates the mean Kyte-Doolittle hydropathy over the residues of a sequence.
    validate_sequence(sequence)

    total = 0.0

    for residue in sequence:
        total = total + KYTE_DOOLITTLE_HYDROPATHY[residue]

    mean_hydropathy = total / len(sequence)

    return mean_hydropathy


def calculate_hydrophobic_moment(sequence, angle_degrees=ALPHA_HELIX_ANGLE_DEGREES):
    # Calculates the Eisenberg hydrophobic moment, a measure of amphipathicity.
    validate_sequence(sequence)

    angle_radians = math.radians(angle_degrees)

    sine_component = 0.0
    cosine_component = 0.0

    for position, residue in enumerate(sequence):
        hydrophobicity = EISENBERG_CONSENSUS[residue]
        sine_component = sine_component + hydrophobicity * math.sin(position * angle_radians)
        cosine_component = cosine_component + hydrophobicity * math.cos(position * angle_radians)

    moment = math.sqrt(sine_component ** 2 + cosine_component ** 2) / len(sequence)

    return moment


def calculate_aromaticity(sequence):
    # Calculates the fraction of residues in a sequence that are aromatic.
    validate_sequence(sequence)

    aromatic_count = 0

    for residue in AROMATIC_RESIDUES:
        aromatic_count = aromatic_count + sequence.count(residue)

    aromaticity = aromatic_count / len(sequence)

    return aromaticity


def calculate_physicochemical_features(sequence):
    # Calculates the small set of physicochemical descriptors used by the baseline models.
    validate_sequence(sequence)

    sequence_length = len(sequence)
    net_charge = calculate_net_charge(sequence)

    features = {
        "length": float(sequence_length),
        "net_charge": net_charge,
        "charge_density": net_charge / sequence_length,
        "mean_hydropathy": calculate_mean_hydropathy(sequence),
        "hydrophobic_moment": calculate_hydrophobic_moment(sequence),
        "aromaticity": calculate_aromaticity(sequence),
    }

    return features


def build_feature_frame(sequences, include_dipeptides=False):
    # Builds a feature matrix for a collection of sequences, one row per sequence.
    rows = []

    for sequence in sequences:
        features = {}
        features.update(calculate_amino_acid_composition(sequence))
        features.update(calculate_physicochemical_features(sequence))

        if include_dipeptides:
            features.update(calculate_dipeptide_composition(sequence))

        rows.append(features)

    frame = pd.DataFrame(rows)

    return frame


def shuffle_sequence(sequence, random_seed):
    # Returns a randomly permuted sequence with exactly the same amino acid composition.
    validate_sequence(sequence)

    generator = np.random.default_rng(random_seed)
    residues = list(sequence)
    generator.shuffle(residues)
    shuffled = "".join(residues)

    return shuffled


def shuffle_sequences(sequences, random_seed):
    # Shuffles every sequence in a collection, preserving composition and destroying order.
    generator = np.random.default_rng(random_seed)
    shuffled_sequences = []

    for sequence in sequences:
        # A seed is drawn per sequence from the top-level generator so that the
        # whole operation is reproducible from a single seed while each
        # sequence receives an independent permutation.
        sequence_seed = int(generator.integers(0, 2 ** 31 - 1))
        shuffled_sequences.append(shuffle_sequence(sequence, sequence_seed))

    return shuffled_sequences
