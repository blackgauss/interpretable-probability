# Same-input comparison

Mean over five held-out folds on the first four datasets and two subsamples on the remaining five. Macro one-vs-rest ROC AUC for multiclass. Housing uses RMSE in $100,000 units, lower is better. See [methods and limits](README.md).

| Dataset | Score | Native1 | Native6 | CART | Forest | CatBoost | XGBoost | Linear | Constant |
|---|---|---|---|---|---|---|---|---|---|
| Bank | AUC | 0.6751 | 0.7365 | 0.6751 | 0.7391 | 0.7609 | 0.7140 | 0.7299 | 0.5000 |
| Wine | AUC | 0.7740 | 0.8045 | 0.7739 | 0.8310 | 0.8261 | 0.8043 | 0.8156 | 0.5000 |
| Spam | AUC | 0.9338 | 0.9639 | 0.9342 | 0.9850 | 0.9871 | 0.9862 | 0.9646 | 0.5000 |
| Breast | AUC | 0.9652 | 0.9798 | 0.9684 | 0.9920 | 0.9949 | 0.9942 | 0.9948 | 0.5000 |
| Adult | AUC | 0.8824 | 0.9045 | 0.8823 | 0.9042 | 0.9154 | 0.9148 | 0.8907 | 0.5000 |
| Housing | RMSE | 0.7519 | 0.7108 | 0.7519 | 0.5680 | 0.5470 | 0.5419 | 0.6973 | 1.1498 |
| HAR | AUC | 0.9186 | 0.9284 | 0.8897 | 0.9469 | 0.9438 | 0.9506 | 0.9638 | 0.5000 |
| MNIST | AUC | 0.9623 | 0.9705 | 0.8685 | 0.9871 | 0.9883 | 0.9903 | 0.9809 | 0.5000 |
| Cover | AUC | 0.9206 | 0.9169 | 0.8606 | 0.9409 | 0.9368 | 0.9451 | 0.9220 | 0.5000 |

## Variation and native fit cost

Native6 minus Native1 on each matching fold. The range is descriptive, not a confidence interval. CPU includes CSV reading and saving. RSS is the largest native fit process in the set.

| Dataset | Mean change | Range | Mean fit CPU (s) | Max RSS (MiB) |
|---|---|---|---|---|
| Bank | +0.0613 | +0.0297 to +0.0963 | 0.792 | 35.3 |
| Wine | +0.0306 | +0.0188 to +0.0442 | 0.132 | 6.5 |
| Spam | +0.0301 | +0.0227 to +0.0372 | 1.050 | 40.3 |
| Breast | +0.0146 | +0.0003 to +0.0409 | 0.115 | 5.9 |
| Adult | +0.0221 | +0.0171 to +0.0271 | 1.264 | 57.1 |
| Housing | -0.0412 | -0.0558 to -0.0265 | 0.253 | 8.7 |
| HAR | +0.0098 | +0.0080 to +0.0115 | 1.025 | 15.1 |
| MNIST | +0.0083 | +0.0058 to +0.0107 | 1.267 | 25.8 |
| Cover | -0.0036 | -0.0108 to +0.0036 | 1.923 | 34.3 |

## Forest under a matched training CPU ceiling

The last completed forest prefix inside the measured native budget is retained. See [per-fold timings](budget.csv).

| Dataset | Native6 AUC | Forest AUC | Forest trees | CPU limit (s) | Used (s) |
|---|---|---|---|---|---|
| Bank | 0.7365 | 0.7302 | 100–112 | 0.792 | 0.776 |
| Wine | 0.8045 | 0.8173 | 24–32 | 0.132 | 0.125 |
| Spam | 0.9639 | 0.9849 | 116–136 | 1.050 | 1.041 |
| Breast | 0.9798 | 0.9894 | 32–36 | 0.115 | 0.108 |

## Nested training samples

Mean held-out AUC on the same five folds, subsampling fitting rows without looking at their labels. The schema is frozen from the outer training partition. Forest40 uses 40 trees. See [paired measurements](sample.csv).

| Task | Model | 12.5% | 25% | 50% | 100% |
|---|---|---|---|---|---|
| Bank | Forest40 | 0.6930 | 0.7224 | 0.7267 | 0.7319 |
| Bank | Native6 | 0.6664 | 0.7072 | 0.7374 | 0.7365 |
| Wine | Forest40 | 0.7874 | 0.7917 | 0.8069 | 0.8233 |
| Wine | Native6 | 0.7528 | 0.7681 | 0.7937 | 0.8045 |

![Classification comparison](comparison.svg)

[One exact prediction and its evidence](EVIDENCE.md)
