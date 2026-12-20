"""Tests for frozen protein language model embedding extraction.

Most of these tests use the 8-million-parameter ESM-2 checkpoint rather than the
650-million-parameter one used for the experiments. It is roughly 30 MB, so it
downloads quickly and runs on CPU, while exercising exactly the same code path.

The tests that need the model are marked so they can be deselected when running
offline:

    python -m pytest -m "not requires_model"
"""

import numpy as np
import pytest

from antimicrobial_peptide_design import config
from antimicrobial_peptide_design import embedding_extractor


TEST_MODEL_KEY = "esm2_8m"
TEST_MODEL_DIMENSION = 320

TEST_SEQUENCES = [
    "GIGKFLHSAKKFGKAFVGEIMNS",
    "KWKLFKKIEK",
    "AAAAAAAAAAAAAAAAAAAA",
    "RRWWRRWWRRWWRRWW",
]


def test_resolving_a_known_model_key_returns_a_checkpoint():
    # Checks that the short keys in config.py map to Hugging Face checkpoints.
    checkpoint = embedding_extractor.resolve_checkpoint("esm2_650m")

    assert checkpoint == config.ESM_MODEL_CHECKPOINTS["esm2_650m"]


def test_resolving_an_unknown_model_key_raises_an_explanatory_error():
    # Checks that a mistyped key fails loudly and lists the valid options.
    with pytest.raises(embedding_extractor.EmbeddingExtractionError) as error:
        embedding_extractor.resolve_checkpoint("esm2_42b")

    assert "esm2_650m" in str(error.value)


def test_device_selection_falls_back_to_cpu_when_gpu_is_not_requested():
    # Checks that the CPU execution path can be selected explicitly.
    device = embedding_extractor.select_device(prefer_gpu=False)

    assert device.type == "cpu"


def test_cache_key_changes_with_the_sequences():
    # Checks that different data cannot collide on one cache entry.
    first = embedding_extractor.build_cache_key(["GIGKFLHSAK"], "esm2_8m", "mean")
    second = embedding_extractor.build_cache_key(["KWKLFKKIEK"], "esm2_8m", "mean")

    assert first != second


def test_cache_key_changes_with_the_model():
    # Checks that embeddings from two models cannot overwrite each other.
    first = embedding_extractor.build_cache_key(["GIGKFLHSAK"], "esm2_8m", "mean")
    second = embedding_extractor.build_cache_key(["GIGKFLHSAK"], "esm2_650m", "mean")

    assert first != second


def test_cache_key_changes_with_the_pooling_strategy():
    # Checks that the pooling ablation cannot read another strategy's cache.
    first = embedding_extractor.build_cache_key(["GIGKFLHSAK"], "esm2_8m", "mean")
    second = embedding_extractor.build_cache_key(["GIGKFLHSAK"], "esm2_8m", "mean_max")

    assert first != second


def test_cache_key_is_stable_for_the_same_input():
    # Checks that an unchanged dataset reuses its cache rather than recomputing.
    first = embedding_extractor.build_cache_key(TEST_SEQUENCES, "esm2_8m", "mean")
    second = embedding_extractor.build_cache_key(TEST_SEQUENCES, "esm2_8m", "mean")

    assert first == second


def test_loading_an_absent_cache_entry_returns_none(tmp_path):
    # Checks that a missing cache entry is reported rather than raising.
    result = embedding_extractor.load_cached_embeddings("absent_key", tmp_path)

    assert result is None


def test_saved_embeddings_can_be_loaded_back(tmp_path):
    # Checks that the cache round-trips the array and its metadata unchanged.
    embeddings = np.arange(12, dtype=np.float32).reshape(3, 4)
    metadata = {"model_key": "esm2_8m", "pooling_strategy": "mean"}

    embedding_extractor.save_cached_embeddings("test_key", embeddings, metadata, tmp_path)
    loaded_embeddings, loaded_metadata = embedding_extractor.load_cached_embeddings("test_key", tmp_path)

    assert np.array_equal(embeddings, loaded_embeddings)
    assert loaded_metadata["model_key"] == "esm2_8m"


def test_extracting_from_an_empty_list_raises_an_explanatory_error():
    # Checks that an empty input is rejected before a model is loaded.
    with pytest.raises(embedding_extractor.EmbeddingExtractionError) as error:
        embedding_extractor.extract_embeddings([], model_key=TEST_MODEL_KEY)

    assert "No sequences" in str(error.value)


@pytest.mark.requires_model
def test_embeddings_have_one_row_per_sequence():
    # Checks that extraction returns one vector per input sequence.
    embeddings, _ = embedding_extractor.extract_embeddings(
        TEST_SEQUENCES,
        model_key=TEST_MODEL_KEY,
    )

    assert embeddings.shape[0] == len(TEST_SEQUENCES)


@pytest.mark.requires_model
def test_mean_pooling_gives_the_model_hidden_size():
    # Checks that mean pooling returns one value per hidden dimension.
    embeddings, metadata = embedding_extractor.extract_embeddings(
        TEST_SEQUENCES,
        model_key=TEST_MODEL_KEY,
        pooling_strategy="mean",
    )

    assert embeddings.shape[1] == TEST_MODEL_DIMENSION
    assert metadata["embedding_dimension"] == TEST_MODEL_DIMENSION


@pytest.mark.requires_model
def test_mean_max_pooling_doubles_the_embedding_width():
    # Checks that concatenating mean and maximum pooling produces twice the width.
    embeddings, _ = embedding_extractor.extract_embeddings(
        TEST_SEQUENCES,
        model_key=TEST_MODEL_KEY,
        pooling_strategy="mean_max",
    )

    assert embeddings.shape[1] == TEST_MODEL_DIMENSION * 2


@pytest.mark.requires_model
def test_embeddings_contain_no_missing_or_infinite_values():
    # Checks that pooling never produces NaN or infinity, which would break training silently.
    embeddings, _ = embedding_extractor.extract_embeddings(
        TEST_SEQUENCES,
        model_key=TEST_MODEL_KEY,
    )

    assert np.isfinite(embeddings).all()


@pytest.mark.requires_model
def test_pooling_ignores_padding():
    # Checks the most important property: a sequence's embedding does not depend on its batch.
    #
    # If the padding mask were wrong, batching a short peptide with a much
    # longer one would change the short peptide's embedding. The comparison runs
    # on CPU in single precision so that the tolerance reflects the masking
    # rather than half-precision rounding.
    import torch

    cpu_device = torch.device("cpu")

    alone, _ = embedding_extractor.extract_embeddings(
        ["KWKLFKKIEK"],
        model_key=TEST_MODEL_KEY,
        device=cpu_device,
    )
    batched, _ = embedding_extractor.extract_embeddings(
        ["KWKLFKKIEK", "GIGKFLHSAKKFGKAFVGEIMNSGIGKFLHSAKKFGKAFVGEIMNS"],
        model_key=TEST_MODEL_KEY,
        device=cpu_device,
    )

    difference = np.abs(alone[0] - batched[0]).max()

    assert difference < 1e-5


@pytest.mark.requires_model
def test_row_order_matches_the_input_order():
    # Checks that the internal length sorting is undone before the embeddings are returned.
    #
    # Sequences are batched by length for speed, so a bug here would silently
    # attach every embedding to the wrong peptide.
    import torch

    cpu_device = torch.device("cpu")

    reference = []

    for sequence in TEST_SEQUENCES:
        single, _ = embedding_extractor.extract_embeddings(
            [sequence],
            model_key=TEST_MODEL_KEY,
            device=cpu_device,
        )
        reference.append(single[0])

    together, _ = embedding_extractor.extract_embeddings(
        TEST_SEQUENCES,
        model_key=TEST_MODEL_KEY,
        device=cpu_device,
    )

    for index in range(len(TEST_SEQUENCES)):
        difference = np.abs(reference[index] - together[index]).max()

        assert difference < 1e-5


@pytest.mark.requires_model
def test_different_sequences_produce_different_embeddings():
    # Checks that the model distinguishes sequences rather than returning a constant vector.
    embeddings, _ = embedding_extractor.extract_embeddings(
        TEST_SEQUENCES,
        model_key=TEST_MODEL_KEY,
    )

    first_difference = np.abs(embeddings[0] - embeddings[1]).max()

    assert first_difference > 1e-3


@pytest.mark.requires_model
def test_cached_embeddings_are_reused(tmp_path):
    # Checks that a second request reads the cache instead of recomputing.
    first_embeddings, first_metadata = embedding_extractor.get_embeddings(
        TEST_SEQUENCES,
        model_key=TEST_MODEL_KEY,
        cache_directory=tmp_path,
    )
    second_embeddings, second_metadata = embedding_extractor.get_embeddings(
        TEST_SEQUENCES,
        model_key=TEST_MODEL_KEY,
        cache_directory=tmp_path,
    )

    assert not first_metadata["loaded_from_cache"]
    assert second_metadata["loaded_from_cache"]
    assert np.array_equal(first_embeddings, second_embeddings)


@pytest.mark.requires_model
def test_unknown_pooling_strategy_raises_an_explanatory_error():
    # Checks that a mistyped pooling strategy fails loudly and lists the valid options.
    with pytest.raises(embedding_extractor.EmbeddingExtractionError) as error:
        embedding_extractor.extract_embeddings(
            TEST_SEQUENCES,
            model_key=TEST_MODEL_KEY,
            pooling_strategy="attention",
        )

    assert "mean_max" in str(error.value)
