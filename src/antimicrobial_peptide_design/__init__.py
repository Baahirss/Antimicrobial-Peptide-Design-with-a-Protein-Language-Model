"""Antimicrobial peptide classification with protein language model representations.

The package is organised so that each stage of the pipeline can be changed
without disturbing the others:

    config                   every filtering decision, seed and setting
    data_sources             network retrieval from DBAASP and UniProt
    data_loader              parsing raw downloads into tabular form
    preprocessing            filtering, deduplication and negative sampling
    sequence_features        classical composition and physicochemical features
    similarity_split         clustering and similarity-aware train/test splits
    embedding_extractor      frozen ESM-2 embeddings with on-disk caching
    model_training           classifier fitting and cross-validation
    evaluation               metrics, bootstrap intervals and seed repetition
    candidate_prioritisation ranking of unseen sequences
    visualisation            figures written to outputs/figures
"""

__version__ = "0.1.0"
