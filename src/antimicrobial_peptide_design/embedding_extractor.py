"""Extraction of frozen protein language model representations.

The model is used frozen. No weights are updated and no gradients are computed.
That is the point of the experiment rather than a shortcut: the research
question asks what the pretrained representation contributes, and freezing
isolates that from any task-specific training. It also removes the largest
source of variance available, since fine-tuning a 650-million-parameter model on
a few thousand short peptides would overfit readily.

Embeddings are extracted once and cached to disk. Every downstream experiment,
cross-validation fold, seed repetition and ablation then reads cached arrays
instead of re-running the model, which is what makes a full uncertainty analysis
affordable on a laptop.

Pooling converts the per-residue output into one fixed-length vector per
peptide. Mean pooling is the default. It is close to permutation-invariant with
respect to residue order, which makes it structurally similar to amino acid
composition, and that is precisely why the shuffled-sequence control exists.
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import config


class EmbeddingExtractionError(RuntimeError):
    """Raised when a protein language model cannot be loaded or applied."""


def select_device(prefer_gpu=True):
    # Returns the torch device to run on, falling back to CPU when CUDA is unavailable.
    import torch

    if not prefer_gpu:
        return torch.device("cpu")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def describe_device(device):
    # Returns a human-readable description of the device in use, for the run record.
    import torch

    if device.type == "cuda":
        name = torch.cuda.get_device_name(device)
        total_memory = torch.cuda.get_device_properties(device).total_memory
        memory_gigabytes = round(total_memory / (1024 ** 3), 1)

        return name + " (" + str(memory_gigabytes) + " GB)"

    return "CPU"


def resolve_checkpoint(model_key):
    # Translates a short model key from config.py into a Hugging Face checkpoint name.
    if model_key in config.ESM_MODEL_CHECKPOINTS:
        return config.ESM_MODEL_CHECKPOINTS[model_key]

    raise EmbeddingExtractionError(
        "Unknown model key: " + str(model_key) + ". Known keys are: "
        + ", ".join(sorted(config.ESM_MODEL_CHECKPOINTS.keys()))
        + ". Add new checkpoints to ESM_MODEL_CHECKPOINTS in config.py rather "
        "than passing a checkpoint name directly, so that every run is "
        "recorded against a named configuration."
    )


def load_model(model_key, device=None):
    # Loads a pretrained ESM-2 checkpoint and its tokeniser, ready for inference only.
    import torch
    from transformers import AutoModel, AutoTokenizer

    checkpoint = resolve_checkpoint(model_key)

    if device is None:
        device = select_device()

    try:
        tokeniser = AutoTokenizer.from_pretrained(checkpoint)
        # The pooling layer is left out. It is not part of the pretrained
        # checkpoint, so loading it would add randomly initialised weights, and
        # this project pools the per-residue outputs itself.
        model = AutoModel.from_pretrained(checkpoint, add_pooling_layer=False)
    except OSError as error:
        raise EmbeddingExtractionError(
            "Could not load the checkpoint " + checkpoint + ". The weights "
            "are downloaded from Hugging Face on first use, so this usually "
            "means there is no network connection or no space in the cache "
            "directory. Underlying error: " + str(error)
        )

    model = model.to(device)

    if device.type == "cuda":
        if config.USE_HALF_PRECISION_ON_GPU:
            # Half precision halves the weight footprint on the GPU. It is not
            # used on CPU, where half-precision arithmetic is slow.
            model = model.half()

    model.eval()

    return model, tokeniser, device


def pool_token_embeddings(token_embeddings, attention_mask, strategy):
    # Reduces per-residue embeddings to one fixed-length vector per sequence.
    import torch

    if strategy == "cls":
        # The first position is the start-of-sequence token, which ESM-2 places
        # before the first residue.
        pooled = token_embeddings[:, 0, :]

        return pooled

    # Special tokens and padding must not contribute to the pooled vector. The
    # mask is cleared at the first position (start of sequence) and at the last
    # attended position of each sequence (end of sequence), leaving only real
    # residues.
    residue_mask = attention_mask.clone()
    residue_mask[:, 0] = 0

    sequence_lengths = attention_mask.sum(dim=1)

    for row in range(residue_mask.shape[0]):
        last_attended_position = int(sequence_lengths[row].item()) - 1
        residue_mask[row, last_attended_position] = 0

    residue_mask = residue_mask.unsqueeze(-1).to(token_embeddings.dtype)
    masked_embeddings = token_embeddings * residue_mask
    residue_counts = residue_mask.sum(dim=1)

    # A peptide always has at least one residue after the special tokens are
    # removed, but clamping guards against a division by zero if an empty
    # sequence ever reaches this point.
    residue_counts = residue_counts.clamp(min=1.0)
    mean_pooled = masked_embeddings.sum(dim=1) / residue_counts

    if strategy == "mean":
        return mean_pooled

    if strategy == "mean_max":
        # Positions outside the residue mask are pushed to a large negative
        # value so they cannot win the maximum.
        very_negative = torch.finfo(token_embeddings.dtype).min
        masked_for_max = token_embeddings.masked_fill(residue_mask == 0, very_negative)
        max_pooled = masked_for_max.max(dim=1).values
        pooled = torch.cat([mean_pooled, max_pooled], dim=1)

        return pooled

    raise EmbeddingExtractionError(
        "Unknown pooling strategy: " + str(strategy) + ". Supported "
        "strategies are: " + ", ".join(config.POOLING_STRATEGIES)
    )


def extract_embeddings(sequences, model_key=None, pooling_strategy=None, batch_size=None, device=None, progress_callback=None):
    # Computes one pooled embedding per sequence using a frozen protein language model.
    import torch

    if model_key is None:
        model_key = config.PRIMARY_ESM_MODEL

    if pooling_strategy is None:
        pooling_strategy = config.DEFAULT_POOLING_STRATEGY

    if batch_size is None:
        batch_size = config.EMBEDDING_BATCH_SIZE

    if len(sequences) == 0:
        raise EmbeddingExtractionError(
            "No sequences were supplied for embedding extraction."
        )

    model, tokeniser, device = load_model(model_key, device)

    # Longer sequences are batched together, so padding is close to the length
    # of the longest member of each batch rather than the longest in the whole
    # dataset. This is purely a speed measure and does not change the result,
    # because the original order is restored before returning.
    order = np.argsort([len(sequence) for sequence in sequences])
    sorted_sequences = [sequences[index] for index in order]

    pooled_batches = []

    with torch.no_grad():
        for start in range(0, len(sorted_sequences), batch_size):
            batch = sorted_sequences[start:start + batch_size]

            encoded = tokeniser(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=config.MAXIMUM_SEQUENCE_LENGTH + 2,
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}

            outputs = model(**encoded)
            token_embeddings = outputs.last_hidden_state

            pooled = pool_token_embeddings(
                token_embeddings,
                encoded["attention_mask"],
                pooling_strategy,
            )

            pooled_batches.append(pooled.float().cpu().numpy())

            if progress_callback is not None:
                progress_callback(min(start + batch_size, len(sorted_sequences)), len(sorted_sequences))

    sorted_embeddings = np.vstack(pooled_batches)

    # Undo the length ordering so that row i corresponds to sequences[i].
    embeddings = np.empty_like(sorted_embeddings)
    embeddings[order] = sorted_embeddings

    metadata = {
        "model_key": model_key,
        "checkpoint": resolve_checkpoint(model_key),
        "pooling_strategy": pooling_strategy,
        "batch_size": batch_size,
        "device": describe_device(device),
        "half_precision": device.type == "cuda" and config.USE_HALF_PRECISION_ON_GPU,
        "sequences": len(sequences),
        "embedding_dimension": int(embeddings.shape[1]),
        "extracted_at": datetime.now(timezone.utc).isoformat(),
    }

    return embeddings, metadata


def build_cache_key(sequences, model_key, pooling_strategy):
    # Builds a cache file name that changes whenever the sequences or settings change.
    digest = hashlib.sha256()

    for sequence in sequences:
        digest.update(sequence.encode("utf-8"))
        digest.update(b"\n")

    sequence_hash = digest.hexdigest()[:16]
    cache_key = model_key + "_" + pooling_strategy + "_" + sequence_hash

    return cache_key


def load_cached_embeddings(cache_key, cache_directory=None):
    # Returns cached embeddings and their metadata, or None when no cache entry exists.
    if cache_directory is None:
        cache_directory = config.EMBEDDINGS_DIR

    cache_directory = Path(cache_directory)
    array_path = cache_directory / (cache_key + ".npy")
    metadata_path = cache_directory / (cache_key + ".json")

    if not array_path.exists():
        return None

    if not metadata_path.exists():
        return None

    embeddings = np.load(array_path)

    with open(metadata_path, "r", encoding="utf-8") as handle:
        metadata = json.load(handle)

    return embeddings, metadata


def save_cached_embeddings(cache_key, embeddings, metadata, cache_directory=None):
    # Writes embeddings and their metadata to the cache directory.
    if cache_directory is None:
        cache_directory = config.EMBEDDINGS_DIR

    cache_directory = Path(cache_directory)
    cache_directory.mkdir(parents=True, exist_ok=True)

    array_path = cache_directory / (cache_key + ".npy")
    metadata_path = cache_directory / (cache_key + ".json")

    np.save(array_path, embeddings)

    with open(metadata_path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    return array_path


def get_embeddings(sequences, model_key=None, pooling_strategy=None, cache_directory=None, force_recompute=False, progress_callback=None):
    # Returns embeddings for a set of sequences, computing them only when they are not cached.
    if model_key is None:
        model_key = config.PRIMARY_ESM_MODEL

    if pooling_strategy is None:
        pooling_strategy = config.DEFAULT_POOLING_STRATEGY

    cache_key = build_cache_key(sequences, model_key, pooling_strategy)

    if not force_recompute:
        cached = load_cached_embeddings(cache_key, cache_directory)

        if cached is not None:
            embeddings, metadata = cached
            metadata["loaded_from_cache"] = True

            return embeddings, metadata

    embeddings, metadata = extract_embeddings(
        sequences,
        model_key=model_key,
        pooling_strategy=pooling_strategy,
        progress_callback=progress_callback,
    )
    metadata["loaded_from_cache"] = False

    save_cached_embeddings(cache_key, embeddings, metadata, cache_directory)

    return embeddings, metadata
