# PCA-768 Baseline Results

**Dataset:** Human Swiss-Prot (2026_04)  
**Track:** A  
**Aspect coverage:** Molecular Function (MF), Cellular Component (CC), Biological Process (BP)  
**Representation:** ESM-2 embeddings reduced to 768 PCA components  
**Models:** Logistic Regression (LR), Multi-Layer Perceptron (MLP)

## Evaluation results

| Aspect | Model | Validation Micro-F1 | Test Micro-F1 | Validation Macro-F1 | Test Macro-F1 | Test Coverage | Threshold |
|---|---|---:|---:|---:|---:|---:|---:|
| MF | LR | 0.3406 | 0.3458 | 0.1465 | 0.1297 | 0.8264 | 0.922 |
| MF | MLP | 0.3851 | 0.3899 | 0.1306 | 0.1232 | 0.8264 | 0.131 |
| CC | LR | 0.3104 | 0.3186 | 0.1407 | 0.1336 | 0.9541 | 0.800 |
| CC | MLP | 0.4348 | 0.4531 | 0.0929 | 0.0971 | 0.9541 | 0.214 |
| BP | LR | 0.1782 | 0.1841 | 0.0645 | 0.0656 | 0.8156 | 0.934 |
| BP | MLP | 0.2266 | 0.2256 | 0.0550 | 0.0519 | 0.8156 | 0.128 |

Values are rounded to four decimal places. Thresholds are selected on validation data and reused for test evaluation.

## Run identifiers

| Aspect | Model | Run ID |
|---|---|---|
| MF | LR | `A-MF-lr-20261222T095719Z-pca768` |
| MF | MLP | `A-MF-mlp-20261222T101700Z-pca768` |
| CC | LR | `A-CC-lr-20261222T102619Z-pca768` |
| CC | MLP | `A-CC-mlp-20261222T103432Z-pca768` |
| BP | LR | `A-BP-lr-20261222T103817Z-pca768` |
| BP | MLP | `A-BP-mlp-20261222T105659Z-pca768` |

## Observations

- MLP has the higher test Micro-F1 in all three aspects.
- LR has the higher test Macro-F1 in all three aspects.
- CC has the highest test Micro-F1 for both models.
- Coverage is equal between LR and MLP within each aspect.

## Next experiments

Continue the same LR/MLP and MF/CC/BP comparison with PCA dimensions 512 and 256. Treat these PCA-768 results as the baseline. Since the test set has already been evaluated during this comparison, use validation metrics for configuration selection and reserve an untouched test set for a final unbiased estimate where the project protocol permits.
