"""Tests for clustering and similarity-aware splitting.

These tests matter more than most. If the clustering is wrong, closely related
peptides end up on both sides of the split, and every performance number the
project reports is an overestimate. The cases below therefore use sequences
whose relationships are known by construction.
"""

import numpy as np
import pytest

from antimicrobial_peptide_design import similarity_split


def test_identical_sequences_have_full_identity():
    # Checks that a sequence aligned against itself gives an identity of one.
    identity = similarity_split.local_alignment_identity(
        "GIGKFLHSAKKFGKAFVGEIMNS",
        "GIGKFLHSAKKFGKAFVGEIMNS",
    )

    assert identity == pytest.approx(1.0)


def test_a_single_substitution_gives_high_identity():
    # Checks that one changed residue still produces a near-complete match.
    first = "GIGKFLHSAKKFGKAFVGEIMNS"
    second = "GIGKFLHSAKKFGKAFVGEIMNA"
    identity = similarity_split.local_alignment_identity(first, second)

    assert identity > 0.9


def test_unrelated_sequences_have_low_identity():
    # Checks that two sequences with no shared motif fall well below the threshold.
    identity = similarity_split.local_alignment_identity(
        "AAAAAAAAAAAAAAAAAAAA",
        "WWWWWWWWWWWWWWWWWWWW",
    )

    assert identity < 0.2


def test_identity_is_symmetric():
    # Checks that the order of the two arguments does not change the result.
    first = "GIGKFLHSAKKFGKAFVGEIMNS"
    second = "GIGAVLKVLTTGLPALISWIKRKRQQ"

    forward = similarity_split.local_alignment_identity(first, second)
    backward = similarity_split.local_alignment_identity(second, first)

    assert forward == pytest.approx(backward)


def test_a_contained_subsequence_gives_full_identity_against_the_shorter():
    # Checks that identity is measured against the shorter sequence, so a fragment matches its parent.
    parent = "GIGKFLHSAKKFGKAFVGEIMNS"
    fragment = "KFGKAFVGEI"
    identity = similarity_split.local_alignment_identity(parent, fragment)

    assert identity == pytest.approx(1.0)


def test_clustering_groups_a_family_of_variants_together():
    # Checks that near-identical variants are placed in one cluster, which is the leakage case.
    sequences = [
        "GIGKFLHSAKKFGKAFVGEIMNS",
        "GIGKFLHSAKKFGKAFVGEIMNA",
        "GIGKFLHSAKKFGKAFVGEIMKS",
        "GIGKFLHSAKKFGKAFVGEIANS",
    ]

    cluster_ids, report = similarity_split.cluster_sequences_internally(sequences)

    assert len(set(cluster_ids.tolist())) == 1
    assert report["clusters"] == 1


def test_clustering_separates_unrelated_sequences():
    # Checks that sequences sharing no motif are not merged.
    sequences = [
        "AAAAAAAAAAAAAAAAAAAA",
        "WWWWWWWWWWWWWWWWWWWW",
        "DDDDDDDDDDDDDDDDDDDD",
    ]

    cluster_ids, report = similarity_split.cluster_sequences_internally(sequences)

    assert report["clusters"] == 3


def test_clustering_handles_a_mixture_of_families_and_singletons():
    # Checks that a dataset of two families plus unrelated sequences gives the expected cluster count.
    sequences = [
        "GIGKFLHSAKKFGKAFVGEIMNS",
        "GIGKFLHSAKKFGKAFVGEIMNA",
        "KWKLFKKIEKVGQNIRDGIIKAG",
        "KWKLFKKIEKVGQNIRDGIIKAA",
        "DDDDEEEEDDDDEEEEDDDD",
    ]

    cluster_ids, report = similarity_split.cluster_sequences_internally(sequences)

    assert report["clusters"] == 3


def test_clustering_reports_the_method_used():
    # Checks that the report records how clusters were formed, so results are never ambiguous.
    sequences = ["GIGKFLHSAKKFGKAFVGEIMNS", "DDDDEEEEDDDDEEEEDDDD"]
    _, report = similarity_split.cluster_sequences_internally(sequences)

    assert report["method"] == "internal_kmer_prefilter_local_alignment"
    assert "identity_definition" in report


def test_the_kmer_bound_never_exceeds_the_available_words():
    # Checks that the prefilter bound stays within the number of words a sequence has.
    for length in range(5, 61):
        total_kmers = length - similarity_split.KMER_LENGTH + 1
        bound = similarity_split.minimum_shared_kmers(length, 0.4)

        assert bound <= total_kmers
        assert bound >= 0


def test_the_kmer_bound_rises_with_the_identity_threshold():
    # Checks that demanding higher identity requires more shared words, as the bound intends.
    low = similarity_split.minimum_shared_kmers(40, 0.4)
    high = similarity_split.minimum_shared_kmers(40, 0.9)

    assert high > low


def test_union_find_merges_transitively():
    # Checks that merging A with B and B with C places all three in one cluster.
    union_find = similarity_split.UnionFind(3)
    union_find.union(0, 1)
    union_find.union(1, 2)

    assert union_find.find(0) == union_find.find(2)


def test_similarity_aware_split_keeps_clusters_whole():
    # Checks the central property: no cluster appears in both partitions.
    cluster_ids = np.array([0, 0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])
    labels = np.array([1] * 10 + [0] * 10)

    train_indices, test_indices = similarity_split.assign_clusters_to_partitions(
        cluster_ids,
        labels,
        0.2,
        42,
    )

    train_clusters = set(cluster_ids[train_indices].tolist())
    test_clusters = set(cluster_ids[test_indices].tolist())

    assert len(train_clusters.intersection(test_clusters)) == 0


def test_similarity_aware_split_uses_every_sequence_exactly_once():
    # Checks that the two partitions together account for the whole dataset.
    cluster_ids = np.arange(50)
    labels = np.array([1] * 25 + [0] * 25)

    train_indices, test_indices = similarity_split.assign_clusters_to_partitions(
        cluster_ids,
        labels,
        0.2,
        42,
    )

    combined = sorted(train_indices.tolist() + test_indices.tolist())

    assert combined == list(range(50))


def test_similarity_aware_split_is_reproducible_from_a_seed():
    # Checks that the same seed produces the same partitions.
    cluster_ids = np.arange(50)
    labels = np.array([1] * 25 + [0] * 25)

    first_train, first_test = similarity_split.assign_clusters_to_partitions(cluster_ids, labels, 0.2, 42)
    second_train, second_test = similarity_split.assign_clusters_to_partitions(cluster_ids, labels, 0.2, 42)

    assert first_train.tolist() == second_train.tolist()
    assert first_test.tolist() == second_test.tolist()


def test_a_single_oversized_cluster_raises_an_explanatory_error():
    # Checks that an impossible split fails loudly instead of returning an empty test set.
    cluster_ids = np.zeros(20, dtype=int)
    labels = np.array([1] * 10 + [0] * 10)

    with pytest.raises(similarity_split.SimilaritySplitError) as error:
        similarity_split.assign_clusters_to_partitions(cluster_ids, labels, 0.2, 42)

    assert "empty test set" in str(error.value)


def test_random_split_is_stratified_by_class():
    # Checks that the random split preserves the class ratio in both partitions.
    labels = np.array([1] * 100 + [0] * 100)

    train_indices, test_indices = similarity_split.random_split(labels, 0.2, 42)

    assert labels[test_indices].sum() == 20
    assert labels[train_indices].sum() == 80


def test_random_split_uses_every_sequence_exactly_once():
    # Checks that the random split partitions the dataset without loss or duplication.
    labels = np.array([1] * 100 + [0] * 100)

    train_indices, test_indices = similarity_split.random_split(labels, 0.2, 42)
    combined = sorted(train_indices.tolist() + test_indices.tolist())

    assert combined == list(range(200))


def test_split_summary_counts_shared_clusters():
    # Checks that the summary reports cluster leakage, which is the comparison the project makes.
    cluster_ids = np.array([0, 0, 1, 1])
    labels = np.array([1, 0, 1, 0])
    train_indices = np.array([0, 2])
    test_indices = np.array([1, 3])

    summary = similarity_split.summarise_split(labels, train_indices, test_indices, cluster_ids)

    assert summary["clusters_present_in_both_partitions"] == 2


def test_split_summary_reports_class_counts():
    # Checks that the summary records how many positives and negatives are in each partition.
    labels = np.array([1, 1, 0, 0, 0])
    train_indices = np.array([0, 2, 3])
    test_indices = np.array([1, 4])

    summary = similarity_split.summarise_split(labels, train_indices, test_indices)

    assert summary["train_positives"] == 1
    assert summary["train_negatives"] == 2
    assert summary["test_positives"] == 1
    assert summary["test_negatives"] == 1
