"""Ranking already-known sequences by predicted score, for further study.

What this module does, and what it deliberately does not do, both matter.

It takes sequences that already exist in a public database, scores them with a
trained classifier, and orders them. That is a triage step: a way of deciding
which of several thousand published peptides might be worth a closer look
first. It is useful precisely because the ordering is cheap and the laboratory
work it precedes is not.

It does not generate sequences, and it does not optimise them. There is no
function here that proposes a modification to raise a predicted score, and that
absence is intentional rather than an omission to be filled in later. A
sequence-only classifier trained on presumed negatives is not a tool for
designing molecules to be more biologically active, and presenting it as one
would misrepresent both what it can do and what it is for.

A predicted score is not evidence of antimicrobial activity. It is a statement
about how closely a sequence resembles the positive class of one particular
dataset, built by one particular set of filtering decisions, and nothing in this
project tests any peptide against any organism. Every function below carries
that distinction into its output rather than leaving it to the reader, which is
why the ranked frame contains a nearest-neighbour identity column and why the
written report repeats the caveat in full.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from . import similarity_split


class PrioritisationError(RuntimeError):
    """Raised when candidate sequences cannot be scored or ranked."""


# Text attached to every ranked output. It is stored as a constant so that the
# caveat cannot be dropped from one output format and kept in another.
PREDICTION_CAVEAT = (
    "These are model predictions, not experimental results. A high score means "
    "a sequence resembles the positive class of the dataset this model was "
    "trained on. It is not evidence of antimicrobial activity, and no peptide "
    "listed here has been tested against any organism in this project. The "
    "negative class consists of presumed negatives, which are sequences with no "
    "antimicrobial annotation rather than sequences shown to be inactive, so a "
    "low score is weaker evidence still. Any use of this ranking beyond "
    "deciding what to read about next would require experimental confirmation."
)


def score_candidates(model, features):
    # Returns the predicted score for each candidate sequence.
    features = np.asarray(features, dtype=float)

    if features.ndim != 2:
        raise PrioritisationError(
            "The candidate feature matrix has " + str(features.ndim)
            + " dimensions but needs exactly two, with one row per sequence."
        )

    if len(features) == 0:
        raise PrioritisationError(
            "There are no candidate sequences to score. Check that the "
            "candidate file was read and that its sequences survived filtering."
        )

    if not hasattr(model, "predict_proba"):
        raise PrioritisationError(
            "The model given cannot produce scores, only hard labels. "
            "Prioritisation needs a ranking, so train the model through "
            "model_training.build_classifier, which wraps every estimator so "
            "that it produces probabilities."
        )

    scores = model.predict_proba(features)[:, 1]

    return scores


def nearest_training_identity(candidate_sequences, training_sequences, progress_callback=None):
    # Returns, for each candidate, its highest sequence identity to any training sequence.
    #
    # A candidate that is nearly identical to a training positive will score
    # highly for an uninteresting reason, and a candidate unlike anything in
    # training is one the model has least basis to judge. Reporting the
    # identity lets both cases be recognised instead of being read as equally
    # confident predictions.
    if len(training_sequences) == 0:
        raise PrioritisationError(
            "No training sequences were given, so nearest-neighbour identity "
            "cannot be computed. Pass the sequences the model was fitted on."
        )

    identities = []
    completed = 0

    for candidate in candidate_sequences:
        best_identity = 0.0

        for training_sequence in training_sequences:
            identity = similarity_split.local_alignment_identity(candidate, training_sequence)

            if identity > best_identity:
                best_identity = identity

            if best_identity >= 1.0:
                break

        identities.append(best_identity)
        completed = completed + 1

        if progress_callback is not None:
            progress_callback(completed, len(candidate_sequences))

    return np.asarray(identities, dtype=float)


def rank_candidates(candidate_frame, scores, nearest_identities=None):
    # Builds the ranked candidate table, highest predicted score first.
    if len(candidate_frame) != len(scores):
        raise PrioritisationError(
            "There are " + str(len(candidate_frame)) + " candidate sequences "
            "but " + str(len(scores)) + " scores. Check that the feature matrix "
            "was built from this frame, in this order."
        )

    ranked = candidate_frame.copy()
    ranked["predicted_score"] = np.asarray(scores, dtype=float)

    if nearest_identities is not None:
        if len(nearest_identities) != len(ranked):
            raise PrioritisationError(
                "There are " + str(len(ranked)) + " candidate sequences but "
                + str(len(nearest_identities)) + " nearest-neighbour "
                "identities. Both are computed per candidate, so one of the "
                "two was built from a different set of sequences."
            )

        ranked["nearest_training_identity"] = np.asarray(nearest_identities, dtype=float)

        # A candidate that is nearly a training sequence is flagged rather than
        # removed, because whether it is interesting depends on the question
        # being asked of the ranking.
        ranked["is_near_duplicate_of_training"] = (
            ranked["nearest_training_identity"] >= config.CLUSTERING_IDENTITY_THRESHOLD
        )

    ranked = ranked.sort_values("predicted_score", ascending=False)
    ranked = ranked.reset_index(drop=True)
    ranked["rank"] = np.arange(1, len(ranked) + 1)

    # The caveat travels with the data, not only with the report, so that a
    # spreadsheet opened on its own still carries it.
    ranked["status"] = "prediction, not experimentally confirmed"

    return ranked


def summarise_ranking(ranked_frame, score_threshold=0.5):
    # Summarises a ranked candidate table without naming individual sequences.
    if "predicted_score" not in ranked_frame.columns:
        raise PrioritisationError(
            "The frame given has no predicted_score column, so it is not a "
            "ranked candidate table. Build it with rank_candidates first."
        )

    scores = ranked_frame["predicted_score"].to_numpy()

    summary = {
        "candidates": int(len(ranked_frame)),
        "score_threshold": score_threshold,
        "candidates_above_threshold": int((scores >= score_threshold).sum()),
        "median_score": float(np.median(scores)),
        "highest_score": float(np.max(scores)),
        "lowest_score": float(np.min(scores)),
    }

    if "nearest_training_identity" in ranked_frame.columns:
        identities = ranked_frame["nearest_training_identity"].to_numpy()

        summary["median_nearest_training_identity"] = float(np.median(identities))
        summary["near_duplicates_of_training"] = int(
            ranked_frame["is_near_duplicate_of_training"].sum()
        )

    return summary


def write_prioritisation_report(report_path, ranked_frame, model_description, dataset_description, score_threshold=0.5):
    # Writes the ranking summary and the caveat that governs how it may be read.
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "caveat": PREDICTION_CAVEAT,
        "model": model_description,
        "training_dataset": dataset_description,
        "random_seed": config.RANDOM_SEED,
        "summary": summarise_ranking(ranked_frame, score_threshold),
    }

    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    return report


def write_ranked_candidates(output_path, ranked_frame):
    # Writes the ranked candidates to a file with the caveat as a leading comment.
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        for line in PREDICTION_CAVEAT.split(". "):
            stripped = line.strip()

            if len(stripped) == 0:
                continue

            if not stripped.endswith("."):
                stripped = stripped + "."

            handle.write("# " + stripped + "\n")

        handle.write("#\n")
        ranked_frame.to_csv(handle, index=False)

    return output_path


def read_ranked_candidates(input_path):
    # Reads a ranked candidate file back, skipping the caveat comment lines.
    input_path = Path(input_path)

    if not input_path.exists():
        raise PrioritisationError(
            "No ranked candidate file at " + str(input_path) + "."
        )

    frame = pd.read_csv(input_path, comment="#")

    return frame
