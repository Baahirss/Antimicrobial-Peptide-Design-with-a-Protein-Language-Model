# Results tables

Assembled by scripts/evaluate_models.py from the training reports in outputs/reports/. Every figure below was produced by running the code.

Dataset: strict scope, 1 to 3 positive to presumed-negative ratio, random negatives.

## Feature representations, similarity-aware split

Cross-validated figures are the basis for comparison. The held-out column is a single draw and is reported for completeness.

| Representation | Classifier | Features | Cross-validated PR-AUC | Held-out PR-AUC |
|---|---|---|---|---|
| amino acid composition with physicochemical features | logistic regression | 26 | 0.787 (sd 0.040) | 0.794 [0.702, 0.888] |
| amino acid composition with physicochemical features | random forest | 26 | 0.875 (sd 0.021) | 0.956 [0.907, 0.992] |
| amino acid composition with physicochemical features | support vector machine | 26 | 0.864 (sd 0.026) | 0.926 [0.875, 0.971] |

## Shuffled-sequence control, cross-validated PR-AUC

Shuffling preserves amino acid composition exactly and destroys residue order. A representation whose score barely falls is reading composition alone.

| Representation | Classifier | Real sequences | Shuffled sequences | Difference |
|---|---|---|---|---|
| amino acid composition with physicochemical features | logistic regression | 0.787 | 0.752 | +0.035 |
| amino acid composition with physicochemical features | random forest | 0.875 | 0.867 | +0.008 |
| amino acid composition with physicochemical features | support vector machine | 0.864 | 0.857 | +0.007 |

## Similarity-aware against random split, cross-validated PR-AUC

A positive difference means the similarity-aware estimate is the higher of the two, which would be unexpected and should be read against the multi-seed results before being interpreted.

| Representation | Classifier | Similarity-aware | Random split | Difference |
|---|---|---|---|---|
| amino acid composition with physicochemical features | logistic regression | 0.787 | 0.794 | -0.007 |
| amino acid composition with physicochemical features | random forest | 0.875 | 0.891 | -0.016 |
| amino acid composition with physicochemical features | support vector machine | 0.864 | 0.877 | -0.014 |
