# One prediction in six partitions

First held-out wine in fold zero, selected by row order. Each row shows a full path and the count of matching training wines scoring at least 6. Thresholds and inputs are rendered in decimal for readability. The replay uses exact fractions.

| Path | Positive / matched |
|---|---:|
| alcohol (9.8) <= 10.25 AND sulphates (0.58) > 0.575 AND volatile acidity (0.28) <= 0.6525 AND volatile acidity (0.28) > 0.265 AND free sulfur dioxide (17) <= 26.5 | 130/248 |
| alcohol (9.8) <= 10.25 AND sulphates (0.58) > 0.575 AND total sulfur dioxide (60) > 50.5 AND total sulfur dioxide (60) <= 95.5 AND volatile acidity (0.28) <= 0.6325 | 39/85 |
| alcohol (9.8) <= 10.25 AND total sulfur dioxide (60) <= 98.5 AND fixed acidity (11.2) > 10.05 AND fixed acidity (11.2) <= 12.55 AND citric acid (0.56) > 0.485 | 12/31 |
| sulphates (0.58) <= 0.585 AND volatile acidity (0.28) <= 0.365 AND total sulfur dioxide (60) > 31.5 AND density (0.998) > 0.99565 | 5/16 |
| alcohol (9.8) <= 10.25 AND sulphates (0.58) > 0.575 AND volatile acidity (0.28) <= 0.6525 AND volatile acidity (0.28) > 0.265 AND free sulfur dioxide (17) <= 26.5 | 130/248 |
| total sulfur dioxide (60) <= 95.5 AND citric acid (0.56) > 0.295 AND density (0.998) > 0.99688 AND total sulfur dioxide (60) <= 61 AND residual sugar (1.9) <= 2.55 | 73/128 |

Each component receives weight 1/6. The average is **936667/2023680** (46.29%). The same training row can occur in multiple groups. The groups do not form six independent pieces of evidence.

Checked 490 paths from the first held-out observation in each of 60 fits. The independent CSV replay agreed with every path, membership list, count, conditional estimate and exact mixture prediction.

## Root stability and model size

On the four five-fold binary datasets, each root is from the single full-feature native tree. The counts measure split-variable recurrence only. The thresholds and lower branches may vary. Leaves are summed across components before averaging over folds.

| Dataset | Most frequent root | Folds | Mean Native1 leaves | Mean Native6 leaves |
|---|---|---|---|---|
| Bank | poutcome_success | 5/5 | 15.6 | 112.0 |
| Wine | alcohol | 5/5 | 26.2 | 152.8 |
| Spam | char_freq_! | 3/5 | 22.6 | 135.2 |
| Breast | worst radius | 2/5 | 8.4 | 52.0 |
