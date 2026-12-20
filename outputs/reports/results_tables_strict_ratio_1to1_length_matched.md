# Results tables

Assembled by scripts/evaluate_models.py from the training reports in outputs/reports/. Every figure below was produced by running the code.

Dataset: strict scope, 1 to 1 positive to presumed-negative ratio, length_matched negatives.

## Feature representations, similarity-aware split

Cross-validated figures are the basis for comparison. The held-out column is a single draw and is reported for completeness.

| Representation | Classifier | Features | Cross-validated PR-AUC | Held-out PR-AUC |
|---|---|---|---|---|
| amino acid composition with physicochemical features | logistic regression | 26 | 0.863 (sd 0.041) | 0.960 [0.924, 0.985] |
| amino acid composition with physicochemical features | random forest | 26 | 0.902 (sd 0.030) | 0.977 [0.952, 0.993] |
| amino acid composition with physicochemical features | support vector machine | 26 | 0.908 (sd 0.024) | 0.969 [0.944, 0.988] |
| frozen ESM-2 150M embeddings, mean pooled | logistic regression | 640 | 0.901 (sd 0.026) | 0.951 [0.912, 0.980] |
| frozen ESM-2 150M embeddings, mean pooled | random forest | 640 | 0.918 (sd 0.009) | 0.953 [0.912, 0.983] |
| frozen ESM-2 150M embeddings, mean pooled | support vector machine | 640 | 0.926 (sd 0.014) | 0.969 [0.945, 0.987] |
| frozen ESM-2 650M embeddings, cls pooled | logistic regression | 1280 | 0.916 (sd 0.019) | 0.968 [0.940, 0.987] |
| frozen ESM-2 650M embeddings, cls pooled | random forest | 1280 | 0.924 (sd 0.014) | 0.963 [0.932, 0.984] |
| frozen ESM-2 650M embeddings, cls pooled | support vector machine | 1280 | 0.928 (sd 0.016) | 0.983 [0.969, 0.994] |
| frozen ESM-2 650M embeddings, mean pooled | logistic regression | 1280 | 0.912 (sd 0.028) | 0.941 [0.896, 0.974] |
| frozen ESM-2 650M embeddings, mean pooled | random forest | 1280 | 0.927 (sd 0.012) | 0.963 [0.934, 0.985] |
| frozen ESM-2 650M embeddings, mean pooled | support vector machine | 1280 | 0.925 (sd 0.017) | 0.978 [0.961, 0.990] |
| frozen ESM-2 650M embeddings, mean_max pooled | logistic regression | 2560 | 0.913 (sd 0.022) | 0.947 [0.902, 0.980] |
| frozen ESM-2 650M embeddings, mean_max pooled | random forest | 2560 | 0.929 (sd 0.011) | 0.961 [0.927, 0.984] |
| frozen ESM-2 650M embeddings, mean_max pooled | support vector machine | 2560 | 0.930 (sd 0.014) | 0.976 [0.956, 0.989] |
| frozen ESM-2 8M embeddings, mean pooled | logistic regression | 320 | 0.904 (sd 0.013) | 0.955 [0.920, 0.979] |
| frozen ESM-2 8M embeddings, mean pooled | random forest | 320 | 0.919 (sd 0.014) | 0.964 [0.933, 0.985] |
| frozen ESM-2 8M embeddings, mean pooled | support vector machine | 320 | 0.918 (sd 0.011) | 0.957 [0.919, 0.983] |

## Shuffled-sequence control, cross-validated PR-AUC

Shuffling preserves amino acid composition exactly and destroys residue order. A representation whose score barely falls is reading composition alone.

| Representation | Classifier | Real sequences | Shuffled sequences | Difference |
|---|---|---|---|---|
| amino acid composition with physicochemical features | logistic regression | 0.863 | 0.837 | +0.025 |
| amino acid composition with physicochemical features | random forest | 0.902 | 0.894 | +0.008 |
| amino acid composition with physicochemical features | support vector machine | 0.908 | 0.900 | +0.007 |
| frozen ESM-2 150M embeddings, mean pooled | logistic regression | 0.901 | 0.809 | +0.091 |
| frozen ESM-2 150M embeddings, mean pooled | random forest | 0.918 | 0.882 | +0.036 |
| frozen ESM-2 150M embeddings, mean pooled | support vector machine | 0.926 | 0.889 | +0.038 |
| frozen ESM-2 650M embeddings, cls pooled | logistic regression | 0.916 | 0.763 | +0.153 |
| frozen ESM-2 650M embeddings, cls pooled | random forest | 0.924 | 0.823 | +0.101 |
| frozen ESM-2 650M embeddings, cls pooled | support vector machine | 0.928 | 0.849 | +0.079 |
| frozen ESM-2 650M embeddings, mean pooled | logistic regression | 0.912 | 0.785 | +0.127 |
| frozen ESM-2 650M embeddings, mean pooled | random forest | 0.927 | 0.882 | +0.045 |
| frozen ESM-2 650M embeddings, mean pooled | support vector machine | 0.925 | 0.884 | +0.042 |
| frozen ESM-2 650M embeddings, mean_max pooled | logistic regression | 0.913 | 0.809 | +0.104 |
| frozen ESM-2 650M embeddings, mean_max pooled | random forest | 0.929 | 0.881 | +0.047 |
| frozen ESM-2 650M embeddings, mean_max pooled | support vector machine | 0.930 | 0.884 | +0.047 |
| frozen ESM-2 8M embeddings, mean pooled | logistic regression | 0.904 | 0.842 | +0.063 |
| frozen ESM-2 8M embeddings, mean pooled | random forest | 0.919 | 0.890 | +0.029 |
| frozen ESM-2 8M embeddings, mean pooled | support vector machine | 0.918 | 0.888 | +0.030 |

## Similarity-aware against random split, cross-validated PR-AUC

A positive difference means the similarity-aware estimate is the higher of the two, which would be unexpected and should be read against the multi-seed results before being interpreted.

| Representation | Classifier | Similarity-aware | Random split | Difference |
|---|---|---|---|---|
| amino acid composition with physicochemical features | logistic regression | 0.863 | 0.885 | -0.022 |
| amino acid composition with physicochemical features | random forest | 0.902 | 0.922 | -0.020 |
| amino acid composition with physicochemical features | support vector machine | 0.908 | 0.924 | -0.016 |
| frozen ESM-2 150M embeddings, mean pooled | logistic regression | 0.901 | 0.916 | -0.015 |
| frozen ESM-2 150M embeddings, mean pooled | random forest | 0.918 | 0.925 | -0.006 |
| frozen ESM-2 150M embeddings, mean pooled | support vector machine | 0.926 | 0.938 | -0.012 |
| frozen ESM-2 650M embeddings, cls pooled | logistic regression | 0.916 | 0.913 | +0.003 |
| frozen ESM-2 650M embeddings, cls pooled | random forest | 0.924 | 0.936 | -0.012 |
| frozen ESM-2 650M embeddings, cls pooled | support vector machine | 0.928 | 0.949 | -0.021 |
| frozen ESM-2 650M embeddings, mean pooled | logistic regression | 0.912 | 0.934 | -0.022 |
| frozen ESM-2 650M embeddings, mean pooled | random forest | 0.927 | 0.938 | -0.011 |
| frozen ESM-2 650M embeddings, mean pooled | support vector machine | 0.925 | 0.944 | -0.019 |
| frozen ESM-2 650M embeddings, mean_max pooled | logistic regression | 0.913 | 0.933 | -0.020 |
| frozen ESM-2 650M embeddings, mean_max pooled | random forest | 0.929 | 0.937 | -0.009 |
| frozen ESM-2 650M embeddings, mean_max pooled | support vector machine | 0.930 | 0.945 | -0.015 |
| frozen ESM-2 8M embeddings, mean pooled | logistic regression | 0.904 | 0.919 | -0.015 |
| frozen ESM-2 8M embeddings, mean pooled | random forest | 0.919 | 0.926 | -0.007 |
| frozen ESM-2 8M embeddings, mean pooled | support vector machine | 0.918 | 0.928 | -0.010 |
