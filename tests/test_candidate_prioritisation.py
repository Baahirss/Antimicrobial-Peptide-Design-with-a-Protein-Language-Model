"""Tests for scoring, ranking and reporting candidate sequences.

Several of these tests check that the prediction caveat survives every output
path. That is deliberate: the risk this module carries is not a wrong number but
a correct number read as something it is not, so the caveat is treated as part
of the output rather than as documentation.
"""

import json

import numpy as np
import pandas as pd
import pytest

from antimicrobial_peptide_design import candidate_prioritisation
from antimicrobial_peptide_design import model_training


class FakeScoringModel:
    """A stand-in model that returns a fixed score for each candidate."""

    def __init__(self, scores):
        # Stores the scores this stand-in will return.
        self.scores = np.asarray(scores, dtype=float)

    def predict_proba(self, features):
        # Returns the stored scores in the two-column shape scikit-learn uses.
        positive = self.scores[: len(features)]
        negative = 1.0 - positive

        return np.column_stack([negative, positive])


class LabelOnlyModel:
    """A stand-in model that can only produce hard labels, not scores."""

    def predict(self, features):
        # Returns a hard label for each row.
        return np.zeros(len(features), dtype=int)


@pytest.fixture
def candidate_frame():
    # Provides a small set of candidate sequences.
    frame = pd.DataFrame(
        {
            "sequence_id": ["C1", "C2", "C3"],
            "sequence": [
                "GIGKFLHSAKKFGKAFVGEIMNS",
                "KWKLFKKIEKVGQNIRDGIIKAG",
                "MASKQLGVLALSLLLAAGSAQAA",
            ],
        }
    )

    return frame


def test_scoring_requires_a_model_that_produces_scores(candidate_frame):
    # Checks that a label-only model is rejected with a usable instruction.
    with pytest.raises(candidate_prioritisation.PrioritisationError) as error:
        candidate_prioritisation.score_candidates(LabelOnlyModel(), np.zeros((3, 4)))

    assert "build_classifier" in str(error.value)


def test_scoring_an_empty_candidate_set_raises_an_explanatory_error():
    # Checks that an empty candidate set is reported rather than ranked to nothing.
    with pytest.raises(candidate_prioritisation.PrioritisationError) as error:
        candidate_prioritisation.score_candidates(
            FakeScoringModel([]), np.zeros((0, 4))
        )

    assert "no candidate sequences" in str(error.value)


def test_scoring_a_flattened_feature_matrix_raises_an_explanatory_error():
    # Checks that a one-dimensional feature array is caught.
    with pytest.raises(candidate_prioritisation.PrioritisationError) as error:
        candidate_prioritisation.score_candidates(FakeScoringModel([0.5]), np.zeros(4))

    assert "exactly two" in str(error.value)


def test_a_real_classifier_can_score_candidates():
    # Checks that the project's own classifiers satisfy the scoring interface.
    generator = np.random.default_rng(0)
    features = np.vstack(
        [generator.normal(1.0, 0.5, size=(30, 3)), generator.normal(-1.0, 0.5, size=(30, 3))]
    )
    labels = np.array([1] * 30 + [0] * 30)

    pipeline = model_training.build_classifier("logistic_regression")
    pipeline.fit(features, labels)

    scores = candidate_prioritisation.score_candidates(pipeline, features[:5])

    assert scores.shape == (5,)
    assert np.all(scores >= 0.0)
    assert np.all(scores <= 1.0)


def test_ranking_orders_by_descending_score(candidate_frame):
    # Checks that the highest predicted score comes first.
    ranked = candidate_prioritisation.rank_candidates(
        candidate_frame, [0.2, 0.9, 0.5]
    )

    assert list(ranked["sequence_id"]) == ["C2", "C3", "C1"]
    assert list(ranked["rank"]) == [1, 2, 3]


def test_ranking_carries_the_status_column(candidate_frame):
    # Checks that every ranked row states that it is a prediction.
    #
    # A ranked table is likely to be opened on its own, away from the report
    # that explains it, so the caveat has to be in the data.
    ranked = candidate_prioritisation.rank_candidates(
        candidate_frame, [0.2, 0.9, 0.5]
    )

    for status in ranked["status"]:
        assert status == "prediction, not experimentally confirmed"


def test_ranking_rejects_a_score_count_mismatch(candidate_frame):
    # Checks that a score array of the wrong length is caught before ranking.
    with pytest.raises(candidate_prioritisation.PrioritisationError) as error:
        candidate_prioritisation.rank_candidates(candidate_frame, [0.5, 0.5])

    assert "in this order" in str(error.value)


def test_ranking_rejects_an_identity_count_mismatch(candidate_frame):
    # Checks that a mismatched identity array is caught rather than recycled.
    with pytest.raises(candidate_prioritisation.PrioritisationError) as error:
        candidate_prioritisation.rank_candidates(
            candidate_frame, [0.2, 0.9, 0.5], [0.3, 0.4]
        )

    assert "nearest-neighbour" in str(error.value)


def test_nearest_identity_is_one_for_a_sequence_present_in_training(candidate_frame):
    # Checks that an exact match is reported as full identity.
    training_sequences = ["GIGKFLHSAKKFGKAFVGEIMNS", "MASKQLGVLALSLLLAAGSAQAA"]

    identities = candidate_prioritisation.nearest_training_identity(
        candidate_frame["sequence"].tolist(),
        training_sequences,
    )

    assert identities[0] == pytest.approx(1.0)
    assert identities[2] == pytest.approx(1.0)
    assert identities[1] < 1.0


def test_nearest_identity_with_no_training_sequences_raises_an_explanatory_error(candidate_frame):
    # Checks that an empty training set is reported rather than scored as zero identity.
    with pytest.raises(candidate_prioritisation.PrioritisationError) as error:
        candidate_prioritisation.nearest_training_identity(
            candidate_frame["sequence"].tolist(), []
        )

    assert "model was fitted on" in str(error.value)


def test_near_duplicates_of_training_are_flagged(candidate_frame):
    # Checks that a candidate close to a training sequence is marked rather than hidden.
    ranked = candidate_prioritisation.rank_candidates(
        candidate_frame,
        [0.2, 0.9, 0.5],
        [1.0, 0.2, 0.3],
    )

    flagged = ranked.loc[ranked["sequence_id"] == "C1"].iloc[0]

    assert bool(flagged["is_near_duplicate_of_training"])


def test_summary_counts_candidates_above_the_threshold(candidate_frame):
    # Checks the summary arithmetic on a case small enough to verify by eye.
    ranked = candidate_prioritisation.rank_candidates(
        candidate_frame, [0.2, 0.9, 0.5]
    )

    summary = candidate_prioritisation.summarise_ranking(ranked, score_threshold=0.4)

    assert summary["candidates"] == 3
    assert summary["candidates_above_threshold"] == 2
    assert summary["median_score"] == pytest.approx(0.5)
    assert summary["highest_score"] == pytest.approx(0.9)


def test_summarising_an_unranked_frame_raises_an_explanatory_error(candidate_frame):
    # Checks that a frame that was never ranked is reported clearly.
    with pytest.raises(candidate_prioritisation.PrioritisationError) as error:
        candidate_prioritisation.summarise_ranking(candidate_frame)

    assert "rank_candidates" in str(error.value)


def test_the_report_states_that_predictions_are_not_experimental(tmp_path, candidate_frame):
    # Checks that the written report carries the caveat in full.
    ranked = candidate_prioritisation.rank_candidates(candidate_frame, [0.2, 0.9, 0.5])

    report_path = tmp_path / "prioritisation.json"
    candidate_prioritisation.write_prioritisation_report(
        report_path,
        ranked,
        "random forest on frozen ESM-2 650M embeddings",
        "strict scope, 1 to 1, length-matched negatives",
    )

    with open(report_path, encoding="utf-8") as handle:
        written = json.load(handle)

    assert "not experimental results" in written["caveat"]
    assert "presumed negatives" in written["caveat"]
    assert "tested against any organism" in written["caveat"]


def test_the_candidate_file_begins_with_the_caveat(tmp_path, candidate_frame):
    # Checks that the ranked file carries the caveat before any data.
    ranked = candidate_prioritisation.rank_candidates(candidate_frame, [0.2, 0.9, 0.5])

    output_path = tmp_path / "candidates.csv"
    candidate_prioritisation.write_ranked_candidates(output_path, ranked)

    with open(output_path, encoding="utf-8") as handle:
        first_line = handle.readline()

    assert first_line.startswith("#")
    assert "not experimental results" in first_line


def test_a_written_candidate_file_can_be_read_back(tmp_path, candidate_frame):
    # Checks that the caveat comments do not prevent the file being reloaded.
    ranked = candidate_prioritisation.rank_candidates(candidate_frame, [0.2, 0.9, 0.5])

    output_path = tmp_path / "candidates.csv"
    candidate_prioritisation.write_ranked_candidates(output_path, ranked)

    reloaded = candidate_prioritisation.read_ranked_candidates(output_path)

    assert list(reloaded["sequence_id"]) == ["C2", "C3", "C1"]
    assert list(reloaded["rank"]) == [1, 2, 3]


def test_reading_a_missing_candidate_file_raises_an_explanatory_error(tmp_path):
    # Checks that a missing file is reported rather than returning an empty frame.
    with pytest.raises(candidate_prioritisation.PrioritisationError) as error:
        candidate_prioritisation.read_ranked_candidates(tmp_path / "absent.csv")

    assert "No ranked candidate file" in str(error.value)


def test_the_module_offers_no_sequence_optimisation():
    # Checks that no function here proposes modifications to raise a predicted score.
    #
    # This project scores sequences that already exist in public databases. It
    # does not design them. The absence of an optimisation routine is a scope
    # decision, and this test records it so that adding one would be a
    # deliberate act rather than an unnoticed drift.
    forbidden_names = ["optimise", "optimize", "mutate", "design", "generate", "improve"]

    for name in dir(candidate_prioritisation):
        if name.startswith("_"):
            continue

        for forbidden in forbidden_names:
            assert forbidden not in name.lower()
