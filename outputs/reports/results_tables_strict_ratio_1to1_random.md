# Results tables

Assembled by scripts/evaluate_models.py from the training reports in outputs/reports/. Every figure below was produced by running the code.

Dataset: strict scope, 1 to 1 positive to presumed-negative ratio, random negatives.

## Feature representations, similarity-aware split

Cross-validated figures are the basis for comparison. The held-out column is a single draw and is reported for completeness.

| Representation | Classifier | Features | Cross-validated PR-AUC | Held-out PR-AUC |
|---|---|---|---|---|
| amino acid composition with physicochemical features | logistic regression | 26 | 0.878 (sd 0.028) | 0.980 [0.952, 0.997] |
| amino acid composition with physicochemical features | random forest | 26 | 0.933 (sd 0.020) | 0.991 [0.980, 0.999] |
| amino acid composition with physicochemical features | support vector machine | 26 | 0.928 (sd 0.026) | 0.983 [0.949, 1.000] |
| frozen ESM-2 650M embeddings, mean pooled | logistic regression | 1280 | 0.933 (sd 0.007) | 0.992 [0.985, 0.997] |
| frozen ESM-2 650M embeddings, mean pooled | random forest | 1280 | 0.941 (sd 0.015) | 0.995 [0.988, 0.999] |
| frozen ESM-2 650M embeddings, mean pooled | support vector machine | 1280 | 0.940 (sd 0.012) | 0.996 [0.991, 1.000] |

## Shuffled-sequence control, cross-validated PR-AUC

Shuffling preserves amino acid composition exactly and destroys residue order. A representation whose score barely falls is reading composition alone.

| Representation | Classifier | Real sequences | Shuffled sequences | Difference |
|---|---|---|---|---|
| amino acid composition with physicochemical features | logistic regression | 0.878 | 0.853 | +0.026 |
| amino acid composition with physicochemical features | random forest | 0.933 | 0.928 | +0.005 |
| amino acid composition with physicochemical features | support vector machine | 0.928 | 0.926 | +0.003 |
| frozen ESM-2 650M embeddings, mean pooled | logistic regression | 0.933 | 0.822 | +0.111 |
| frozen ESM-2 650M embeddings, mean pooled | random forest | 0.941 | 0.891 | +0.050 |
| frozen ESM-2 650M embeddings, mean pooled | support vector machine | 0.940 | 0.901 | +0.040 |

## Similarity-aware against random split, cross-validated PR-AUC

A positive difference means the similarity-aware estimate is the higher of the two, which would be unexpected and should be read against the multi-seed results before being interpreted.

| Representation | Classifier | Similarity-aware | Random split | Difference |
|---|---|---|---|---|
| amino acid composition with physicochemical features | logistic regression | 0.878 | 0.901 | -0.023 |
| amino acid composition with physicochemical features | random forest | 0.933 | 0.951 | -0.018 |
| amino acid composition with physicochemical features | support vector machine | 0.928 | 0.944 | -0.016 |
