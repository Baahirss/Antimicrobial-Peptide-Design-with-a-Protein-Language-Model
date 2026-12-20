# Results tables

Assembled by scripts/evaluate_models.py from the training reports in outputs/reports/. Every figure below was produced by running the code.

Dataset: strict scope, 1 to 3 positive to presumed-negative ratio, length_matched negatives.

## Feature representations, similarity-aware split

Cross-validated figures are the basis for comparison. The held-out column is a single draw and is reported for completeness.

| Representation | Classifier | Features | Cross-validated PR-AUC | Held-out PR-AUC |
|---|---|---|---|---|
| amino acid composition with physicochemical features | logistic regression | 26 | 0.777 (sd 0.059) | 0.725 [0.639, 0.812] |
| amino acid composition with physicochemical features | random forest | 26 | 0.848 (sd 0.018) | 0.918 [0.867, 0.959] |
| amino acid composition with physicochemical features | support vector machine | 26 | 0.844 (sd 0.017) | 0.890 [0.843, 0.931] |
| frozen ESM-2 650M embeddings, mean pooled | logistic regression | 1280 | 0.810 (sd 0.072) | 0.892 [0.842, 0.931] |
| frozen ESM-2 650M embeddings, mean pooled | random forest | 1280 | 0.869 (sd 0.026) | 0.816 [0.748, 0.880] |
| frozen ESM-2 650M embeddings, mean pooled | support vector machine | 1280 | 0.877 (sd 0.027) | 0.879 [0.829, 0.922] |

## Shuffled-sequence control, cross-validated PR-AUC

Shuffling preserves amino acid composition exactly and destroys residue order. A representation whose score barely falls is reading composition alone.

| Representation | Classifier | Real sequences | Shuffled sequences | Difference |
|---|---|---|---|---|
| amino acid composition with physicochemical features | logistic regression | 0.777 | 0.734 | +0.043 |
| amino acid composition with physicochemical features | random forest | 0.848 | 0.838 | +0.010 |
| amino acid composition with physicochemical features | support vector machine | 0.844 | 0.834 | +0.009 |
| frozen ESM-2 650M embeddings, mean pooled | logistic regression | 0.810 | 0.690 | +0.121 |
| frozen ESM-2 650M embeddings, mean pooled | random forest | 0.869 | 0.808 | +0.061 |
| frozen ESM-2 650M embeddings, mean pooled | support vector machine | 0.877 | 0.814 | +0.064 |

## Similarity-aware against random split, cross-validated PR-AUC

A positive difference means the similarity-aware estimate is the higher of the two, which would be unexpected and should be read against the multi-seed results before being interpreted.

| Representation | Classifier | Similarity-aware | Random split | Difference |
|---|---|---|---|---|
| amino acid composition with physicochemical features | logistic regression | 0.777 | 0.755 | +0.022 |
| amino acid composition with physicochemical features | random forest | 0.848 | 0.860 | -0.012 |
| amino acid composition with physicochemical features | support vector machine | 0.844 | 0.854 | -0.010 |
