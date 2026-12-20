# Results tables

Assembled by scripts/evaluate_models.py from the training reports in outputs/reports/. Every figure below was produced by running the code.

Dataset: permissive scope, 1 to 1 positive to presumed-negative ratio, length_matched negatives.

## Feature representations, similarity-aware split

Cross-validated figures are the basis for comparison. The held-out column is a single draw and is reported for completeness.

| Representation | Classifier | Features | Cross-validated PR-AUC | Held-out PR-AUC |
|---|---|---|---|---|
| amino acid composition with physicochemical features | logistic regression | 26 | 0.826 (sd 0.044) | 0.902 [0.881, 0.924] |
| amino acid composition with physicochemical features | random forest | 26 | 0.906 (sd 0.021) | 0.971 [0.954, 0.985] |
| amino acid composition with physicochemical features | support vector machine | 26 | 0.893 (sd 0.022) | 0.981 [0.970, 0.989] |
| frozen ESM-2 650M embeddings, mean pooled | logistic regression | 1280 | 0.902 (sd 0.020) | 0.983 [0.974, 0.991] |
| frozen ESM-2 650M embeddings, mean pooled | random forest | 1280 | 0.932 (sd 0.018) | 0.992 [0.989, 0.996] |
| frozen ESM-2 650M embeddings, mean pooled | support vector machine | 1280 | 0.944 (sd 0.019) | 0.990 [0.986, 0.994] |

## Shuffled-sequence control, cross-validated PR-AUC

Shuffling preserves amino acid composition exactly and destroys residue order. A representation whose score barely falls is reading composition alone.

| Representation | Classifier | Real sequences | Shuffled sequences | Difference |
|---|---|---|---|---|
| amino acid composition with physicochemical features | logistic regression | 0.826 | 0.787 | +0.039 |
| amino acid composition with physicochemical features | random forest | 0.906 | 0.896 | +0.010 |
| amino acid composition with physicochemical features | support vector machine | 0.893 | 0.886 | +0.007 |
| frozen ESM-2 650M embeddings, mean pooled | logistic regression | 0.902 | 0.781 | +0.121 |
| frozen ESM-2 650M embeddings, mean pooled | random forest | 0.932 | 0.878 | +0.054 |
| frozen ESM-2 650M embeddings, mean pooled | support vector machine | 0.944 | 0.884 | +0.060 |

## Similarity-aware against random split, cross-validated PR-AUC

A positive difference means the similarity-aware estimate is the higher of the two, which would be unexpected and should be read against the multi-seed results before being interpreted.

| Representation | Classifier | Similarity-aware | Random split | Difference |
|---|---|---|---|---|
| amino acid composition with physicochemical features | logistic regression | 0.826 | 0.848 | -0.022 |
| amino acid composition with physicochemical features | random forest | 0.906 | 0.926 | -0.020 |
| amino acid composition with physicochemical features | support vector machine | 0.893 | 0.918 | -0.025 |
| frozen ESM-2 650M embeddings, mean pooled | logistic regression | 0.902 | 0.930 | -0.028 |
| frozen ESM-2 650M embeddings, mean pooled | random forest | 0.932 | 0.941 | -0.010 |
| frozen ESM-2 650M embeddings, mean pooled | support vector machine | 0.944 | 0.951 | -0.008 |
