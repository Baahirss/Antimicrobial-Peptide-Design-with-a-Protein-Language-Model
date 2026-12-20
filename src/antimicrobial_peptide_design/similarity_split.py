"""Similarity-aware clustering and train/test splitting.

This is the methodological core of the project rather than a preprocessing
detail, which is why it has a module of its own.

Antimicrobial peptide databases contain large families of near-identical
sequences. The magainins, cecropins and many frog skin peptides appear as dozens
of close variants differing by one or two residues. A random train/test split
places members of the same family on both sides, so the test set measures
recall of sequences the model has effectively already seen. Reported performance
is then an overestimate of how the model would behave on a genuinely novel
peptide, which is the only setting in which a prioritisation tool is useful.

The approach taken here is to cluster sequences by pairwise identity and assign
each whole cluster to exactly one partition. A random split is also produced,
and the difference between the two is reported as a result in its own right.

Two implementations are provided. If MMseqs2 is installed and on the system
path it is used, because it is the established tool for this and is what a
reader would expect. If it is not, a self-contained clustering routine runs
instead. The fallback is practical here because the dataset is a few thousand
short peptides rather than a metagenome: a k-mer prefilter removes almost all
pairs, and only the surviving candidates are aligned.

The method actually used is recorded in the split report, so results are never
ambiguous about how the clusters were formed.
"""

import json
import shutil
import subprocess
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import config


class SimilaritySplitError(RuntimeError):
    """Raised when clustering or splitting cannot be completed."""


# Length of the short words used to prefilter candidate pairs before alignment.
KMER_LENGTH = 3

# Local alignment scoring. Simple, transparent scores are used rather than a
# substitution matrix, because the purpose here is detecting near-duplicates
# rather than inferring remote homology, and a reader can verify these values
# against the code without consulting an external table.
MATCH_SCORE = 2
MISMATCH_SCORE = -1
GAP_SCORE = -2


def build_kmer_sets(sequences, kmer_length=KMER_LENGTH):
    # Builds the set of short words contained in each sequence, for candidate prefiltering.
    kmer_sets = []

    for sequence in sequences:
        kmers = set()

        if len(sequence) >= kmer_length:
            for position in range(len(sequence) - kmer_length + 1):
                kmers.add(sequence[position:position + kmer_length])

        kmer_sets.append(kmers)

    return kmer_sets


def build_kmer_index(kmer_sets):
    # Maps each short word to the indices of the sequences containing it.
    index = defaultdict(set)

    for sequence_index, kmers in enumerate(kmer_sets):
        for kmer in kmers:
            index[kmer].add(sequence_index)

    return index


def minimum_shared_kmers(shorter_length, identity_threshold, kmer_length=KMER_LENGTH):
    # Returns the smallest number of shared words two sequences can have at a given identity.
    #
    # A single substitution destroys at most kmer_length words. If two sequences
    # of the shorter length have identity at least the threshold, the number of
    # mismatched positions is at most (1 - threshold) * shorter_length, so the
    # number of surviving shared words is bounded below by the expression here.
    # Pairs falling below this bound cannot reach the threshold and are skipped
    # without alignment. This is the counting bound CD-HIT uses.
    total_kmers = shorter_length - kmer_length + 1

    if total_kmers <= 0:
        return 0

    mismatches = (1.0 - identity_threshold) * shorter_length
    bound = total_kmers - kmer_length * mismatches

    if bound < 0:
        return 0

    return int(np.floor(bound))


def local_alignment_identity(first_sequence, second_sequence):
    # Computes the fraction of identical residues in the best local alignment of two sequences.
    first_length = len(first_sequence)
    second_length = len(second_sequence)

    if first_length == 0:
        return 0.0

    if second_length == 0:
        return 0.0

    # Smith-Waterman dynamic programming. Two matrices are carried: the
    # alignment score, and the count of identical positions along the path that
    # produced that score, so identity can be read off without a traceback.
    score_matrix = np.zeros((first_length + 1, second_length + 1), dtype=np.int32)
    match_matrix = np.zeros((first_length + 1, second_length + 1), dtype=np.int32)

    best_score = 0
    best_matches = 0

    for row in range(1, first_length + 1):
        for column in range(1, second_length + 1):
            residues_match = first_sequence[row - 1] == second_sequence[column - 1]

            if residues_match:
                diagonal_score = score_matrix[row - 1, column - 1] + MATCH_SCORE
                diagonal_matches = match_matrix[row - 1, column - 1] + 1
            else:
                diagonal_score = score_matrix[row - 1, column - 1] + MISMATCH_SCORE
                diagonal_matches = match_matrix[row - 1, column - 1]

            up_score = score_matrix[row - 1, column] + GAP_SCORE
            up_matches = match_matrix[row - 1, column]

            left_score = score_matrix[row, column - 1] + GAP_SCORE
            left_matches = match_matrix[row, column - 1]

            best_cell_score = 0
            best_cell_matches = 0

            if diagonal_score > best_cell_score:
                best_cell_score = diagonal_score
                best_cell_matches = diagonal_matches

            if up_score > best_cell_score:
                best_cell_score = up_score
                best_cell_matches = up_matches

            if left_score > best_cell_score:
                best_cell_score = left_score
                best_cell_matches = left_matches

            score_matrix[row, column] = best_cell_score
            match_matrix[row, column] = best_cell_matches

            if best_cell_score > best_score:
                best_score = best_cell_score
                best_matches = best_cell_matches

    shorter_length = min(first_length, second_length)
    identity = best_matches / shorter_length

    return identity


class UnionFind:
    """Disjoint-set structure used to merge sequences into clusters."""

    def __init__(self, size):
        # Creates one singleton cluster per sequence.
        self.parent = list(range(size))

    def find(self, item):
        # Returns the representative of the cluster containing an item.
        root = item

        while self.parent[root] != root:
            root = self.parent[root]

        # Path compression keeps later lookups cheap.
        while self.parent[item] != root:
            next_item = self.parent[item]
            self.parent[item] = root
            item = next_item

        return root

    def union(self, first_item, second_item):
        # Merges the clusters containing two items.
        first_root = self.find(first_item)
        second_root = self.find(second_item)

        if first_root == second_root:
            return first_root

        self.parent[second_root] = first_root

        return first_root


def cluster_sequences_internally(sequences, identity_threshold=None, progress_callback=None):
    # Clusters sequences by pairwise identity using a k-mer prefilter and local alignment.
    if identity_threshold is None:
        identity_threshold = config.CLUSTERING_IDENTITY_THRESHOLD

    kmer_sets = build_kmer_sets(sequences)
    kmer_index = build_kmer_index(kmer_sets)
    union_find = UnionFind(len(sequences))

    alignments_performed = 0
    pairs_merged = 0

    for first_index in range(len(sequences)):
        # Count shared words with every later sequence in one pass over the
        # words of this sequence, rather than comparing against all others.
        shared_counts = defaultdict(int)

        for kmer in kmer_sets[first_index]:
            for second_index in kmer_index[kmer]:
                if second_index <= first_index:
                    continue

                shared_counts[second_index] = shared_counts[second_index] + 1

        for second_index, shared_count in shared_counts.items():
            if union_find.find(first_index) == union_find.find(second_index):
                continue

            shorter_length = min(
                len(sequences[first_index]),
                len(sequences[second_index]),
            )
            required = minimum_shared_kmers(shorter_length, identity_threshold)

            if shared_count < required:
                continue

            identity = local_alignment_identity(
                sequences[first_index],
                sequences[second_index],
            )
            alignments_performed = alignments_performed + 1

            if identity >= identity_threshold:
                union_find.union(first_index, second_index)
                pairs_merged = pairs_merged + 1

        if progress_callback is not None:
            progress_callback(first_index + 1, len(sequences))

    cluster_labels = []

    for index in range(len(sequences)):
        cluster_labels.append(union_find.find(index))

    # Relabel representatives as consecutive integers so the output is stable
    # and readable.
    unique_roots = sorted(set(cluster_labels))
    root_to_cluster = {}

    for cluster_number, root in enumerate(unique_roots):
        root_to_cluster[root] = cluster_number

    cluster_ids = []

    for label in cluster_labels:
        cluster_ids.append(root_to_cluster[label])

    clustering_report = {
        "method": "internal_kmer_prefilter_local_alignment",
        "kmer_length": KMER_LENGTH,
        "identity_threshold": identity_threshold,
        "identity_definition": "identical residues in the best local alignment, divided by the length of the shorter sequence",
        "scoring": {
            "match": MATCH_SCORE,
            "mismatch": MISMATCH_SCORE,
            "gap": GAP_SCORE,
        },
        "sequences": len(sequences),
        "alignments_performed": alignments_performed,
        "pairs_merged": pairs_merged,
        "clusters": len(unique_roots),
    }

    return np.array(cluster_ids), clustering_report


def mmseqs2_is_available():
    # Reports whether an MMseqs2 executable can be found on the system path.
    executable_path = shutil.which("mmseqs")

    if executable_path is None:
        return False

    return True


def cluster_sequences_with_mmseqs2(sequence_ids, sequences, identity_threshold=None, coverage_threshold=None):
    # Clusters sequences with MMseqs2 easy-cluster and returns one cluster id per sequence.
    if identity_threshold is None:
        identity_threshold = config.CLUSTERING_IDENTITY_THRESHOLD

    if coverage_threshold is None:
        coverage_threshold = config.CLUSTERING_COVERAGE_THRESHOLD

    if not mmseqs2_is_available():
        raise SimilaritySplitError(
            "MMseqs2 was requested but no 'mmseqs' executable was found on "
            "the system path. Either install MMseqs2 or call "
            "cluster_sequences_internally instead."
        )

    with tempfile.TemporaryDirectory() as working_directory:
        working_path = Path(working_directory)
        fasta_path = working_path / "sequences.fasta"
        output_prefix = working_path / "clusters"
        temporary_path = working_path / "tmp"

        with open(fasta_path, "w", encoding="utf-8") as handle:
            for sequence_id, sequence in zip(sequence_ids, sequences):
                handle.write(">" + str(sequence_id) + "\n")
                handle.write(sequence + "\n")

        command = [
            "mmseqs",
            "easy-cluster",
            str(fasta_path),
            str(output_prefix),
            str(temporary_path),
            "--min-seq-id",
            str(identity_threshold),
            "-c",
            str(coverage_threshold),
            "--cov-mode",
            "1",
            # Peptides are short, so sensitivity is raised and more words are
            # kept per sequence than the defaults, which are tuned for proteins.
            "-s",
            "7.5",
            "--kmer-per-seq",
            "50",
        ]

        try:
            subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as error:
            raise SimilaritySplitError(
                "MMseqs2 clustering failed with exit code "
                + str(error.returncode) + ". This usually means the installed "
                "version does not accept one of the options used here. "
                "MMseqs2 output follows:\n" + str(error.stderr)
            )

        cluster_file = Path(str(output_prefix) + "_cluster.tsv")

        if not cluster_file.exists():
            raise SimilaritySplitError(
                "MMseqs2 completed but did not write " + str(cluster_file)
                + ". The output naming convention may differ in this version."
            )

        representative_by_member = {}

        with open(cluster_file, "r", encoding="utf-8") as handle:
            for line in handle:
                parts = line.rstrip("\n").split("\t")

                if len(parts) != 2:
                    continue

                representative_by_member[parts[1]] = parts[0]

    representatives = sorted(set(representative_by_member.values()))
    representative_to_cluster = {}

    for cluster_number, representative in enumerate(representatives):
        representative_to_cluster[representative] = cluster_number

    cluster_ids = []

    for sequence_id in sequence_ids:
        representative = representative_by_member.get(str(sequence_id))

        if representative is None:
            raise SimilaritySplitError(
                "MMseqs2 did not assign sequence " + str(sequence_id)
                + " to any cluster. The identifiers written to the FASTA file "
                "may contain characters MMseqs2 truncates."
            )

        cluster_ids.append(representative_to_cluster[representative])

    clustering_report = {
        "method": "mmseqs2_easy_cluster",
        "identity_threshold": identity_threshold,
        "coverage_threshold": coverage_threshold,
        "coverage_mode": 1,
        "sequences": len(sequences),
        "clusters": len(representatives),
    }

    return np.array(cluster_ids), clustering_report


def cluster_sequences(sequence_ids, sequences, prefer_mmseqs2=True, progress_callback=None):
    # Clusters sequences using MMseqs2 when available and the internal method otherwise.
    if prefer_mmseqs2:
        if mmseqs2_is_available():
            return cluster_sequences_with_mmseqs2(sequence_ids, sequences)

    cluster_ids, clustering_report = cluster_sequences_internally(
        sequences,
        progress_callback=progress_callback,
    )

    return cluster_ids, clustering_report


def assign_clusters_to_partitions(cluster_ids, labels, test_fraction, random_seed):
    # Assigns whole clusters to the training or test partition, keeping class balance close to target.
    generator = np.random.default_rng(random_seed)

    cluster_members = defaultdict(list)

    for index, cluster_id in enumerate(cluster_ids):
        cluster_members[int(cluster_id)].append(index)

    cluster_order = list(cluster_members.keys())
    generator.shuffle(cluster_order)

    # Larger clusters are placed first. Placing a 200-member family after the
    # test partition is nearly full would force it entirely into training and
    # skew the split, so clusters are considered from largest to smallest.
    cluster_order.sort(key=lambda cluster_id: len(cluster_members[cluster_id]), reverse=True)

    total_sequences = len(cluster_ids)
    target_test_size = int(round(total_sequences * test_fraction))

    test_indices = []
    train_indices = []
    current_test_size = 0

    for cluster_id in cluster_order:
        members = cluster_members[cluster_id]

        if current_test_size + len(members) <= target_test_size:
            test_indices.extend(members)
            current_test_size = current_test_size + len(members)
        else:
            train_indices.extend(members)

    if len(test_indices) == 0:
        raise SimilaritySplitError(
            "The similarity-aware split produced an empty test set. This "
            "happens when a single cluster contains more than the target test "
            "fraction of all sequences, which indicates the identity "
            "threshold in config.py is too permissive for this dataset."
        )

    train_indices = np.array(sorted(train_indices))
    test_indices = np.array(sorted(test_indices))

    return train_indices, test_indices


def random_split(labels, test_fraction, random_seed):
    # Produces a stratified random split, used as the comparison against the similarity-aware split.
    generator = np.random.default_rng(random_seed)
    labels = np.asarray(labels)

    train_indices = []
    test_indices = []

    for class_value in np.unique(labels):
        class_indices = np.where(labels == class_value)[0]
        shuffled = generator.permutation(class_indices)
        class_test_size = int(round(len(class_indices) * test_fraction))

        test_indices.extend(shuffled[:class_test_size].tolist())
        train_indices.extend(shuffled[class_test_size:].tolist())

    train_indices = np.array(sorted(train_indices))
    test_indices = np.array(sorted(test_indices))

    return train_indices, test_indices


def summarise_split(labels, train_indices, test_indices, cluster_ids=None):
    # Summarises the size and class balance of a split, and any cluster shared across it.
    labels = np.asarray(labels)

    summary = {
        "train_size": int(len(train_indices)),
        "test_size": int(len(test_indices)),
        "train_positives": int(labels[train_indices].sum()),
        "test_positives": int(labels[test_indices].sum()),
    }

    summary["train_negatives"] = summary["train_size"] - summary["train_positives"]
    summary["test_negatives"] = summary["test_size"] - summary["test_positives"]

    if cluster_ids is not None:
        cluster_ids = np.asarray(cluster_ids)
        train_clusters = set(cluster_ids[train_indices].tolist())
        test_clusters = set(cluster_ids[test_indices].tolist())
        shared_clusters = train_clusters.intersection(test_clusters)

        summary["train_clusters"] = len(train_clusters)
        summary["test_clusters"] = len(test_clusters)
        # For a similarity-aware split this must be zero. For a random split it
        # will not be, and that number is exactly what the comparison is about.
        summary["clusters_present_in_both_partitions"] = len(shared_clusters)

    return summary


def write_split_report(report_path, clustering_report, similarity_summary, random_summary):
    # Writes a record of how the splits were produced and how they differ.
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "random_seed": config.RANDOM_SEED,
        "test_fraction": config.TEST_SET_FRACTION,
        "clustering": clustering_report,
        "similarity_aware_split": similarity_summary,
        "random_split": random_summary,
    }

    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    return report
