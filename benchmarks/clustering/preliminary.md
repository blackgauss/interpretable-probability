# Results over five seeds

[Protocol and interpretation](../../docs/cluster/benchmarks.md)

## Adjusted Rand index

KMeans, Ward, spectral and GMM get the target count. Oracle uses external labels to choose the best iprob candidate after fitting. It is a diagnostic upper bound. The bridge score excludes bridge points.

| Data | KMeans | Ward | DBSCAN | HDBSCAN | Spectral | GMM | graph6 | graph12 | iprob | Oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| spirals | 0.044 | 0.026 | 0.154 | 0.143 | 0.017 | 0.060 | 0.036 | 0.000 | 0.097 | 0.884 |
| clean | 0.007 | 0.012 | 0.999 | 0.935 | 0.528 | 0.017 | 0.600 | 0.000 | 1.000 | 1.000 |
| noisy | 0.049 | 0.006 | 0.002 | 0.012 | 0.036 | 0.037 | 0.000 | 0.000 | 0.021 | 0.086 |
| moons | 0.256 | 0.341 | 0.947 | 1.000 | 1.000 | 0.505 | 0.926 | 1.000 | 1.000 | 1.000 |
| rings | -0.002 | 0.003 | 0.859 | 1.000 | 1.000 | -0.002 | 1.000 | 1.000 | 1.000 | 1.000 |
| separated | 1.000 | 1.000 | 0.764 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| overlap | 0.443 | 0.405 | 0.002 | 0.024 | 0.442 | 0.454 | 0.000 | 0.000 | 0.005 | 0.331 |
| anisotropic | 0.008 | 0.006 | 0.748 | 0.793 | 0.256 | 0.045 | 0.000 | 0.000 | 0.987 | 0.987 |
| uneven | 0.994 | 1.000 | 0.697 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| bridge | 1.000 | 0.998 | 0.773 | 0.923 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| Wine | 0.027 | 0.051 | 0.003 | 0.008 | 0.035 | 0.000 | 0.000 | 0.000 | 0.000 | 0.073 |
| HAR | 0.282 | 0.309 | 0.322 | 0.321 | 0.290 | 0.293 | 0.000 | 0.000 | 0.317 | 0.336 |
| MNIST | 0.255 | 0.249 | 0.003 | 0.009 | 0.283 | 0.198 | 0.000 | 0.000 | 0.000 | 0.279 |
| Transition | 0.176 | 0.186 | 0.305 | 0.000 | 0.210 | 0.239 | 0.000 | 0.000 | 0.000 | 0.322 |
| Text | 0.162 | 0.108 | 0.000 | 0.000 | 0.205 | 0.139 | 0.000 | 0.000 | 0.000 | 0.182 |

## Two-group proposals

Cells show mean external agreement and number of seeds that actually produced this cut. Different support makes direct comparisons conditional. Missing proposals are never replaced by hand-picked cuts.

| Data | density-2 | direction-2 | distance-2 | gap-2 | mutual-2 | neighbors-2 | ridge-2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| spirals | 0.056 (5) | 0.171 (5) | 0.081 (5) | 0.044 (5) | 0.238 (4) | 0.161 (2) | 0.465 (5) |
| clean | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) |
| noisy | 0.005 (5) | 0.006 (5) | 0.013 (5) | 0.014 (5) | — | 0.051 (2) | 0.006 (5) |
| moons | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) |
| rings | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) |
| separated | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) |
| overlap | 0.026 (5) | 0.014 (5) | 0.204 (5) | 0.026 (5) | 0.196 (1) | — | 0.039 (5) |
| anisotropic | 0.232 (5) | 0.279 (5) | 0.987 (5) | 0.430 (5) | 0.370 (3) | 0.176 (3) | 0.816 (5) |
| uneven | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) |
| bridge | 0.513 (5) | 0.637 (5) | 0.998 (5) | 0.444 (5) | 0.995 (5) | 0.997 (5) | 0.998 (5) |
| Wine | 0.021 (5) | 0.015 (5) | 0.042 (4) | 0.041 (5) | 0.030 (4) | — | — |
| HAR | 0.320 (5) | 0.323 (5) | 0.318 (5) | 0.319 (5) | 0.320 (5) | — | — |
| MNIST | 0.044 (5) | 0.044 (5) | 0.084 (2) | 0.032 (5) | 0.036 (4) | — | — |
| Transition | 0.317 (5) | 0.320 (5) | — | 0.318 (5) | 0.172 (5) | — | — |
| Text | 0.026 (4) | 0.026 (4) | 0.010 (2) | 0.005 (1) | 0.004 (2) | 0.001 (1) | — |

## Native decisions and competition

Hard error compares pair membership with the generator. Soft Brier uses weighted co-assignment. Medoid chooses the candidate minimizing squared discrepancy to the weighted co-assignment matrix. The last two scores use external labels only for evaluation.

| Data | One group / 5 | Mean groups | Largest share | Stability | 6-NN retained | Pair error | Soft Brier | Medoid ARI | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| spirals | 0 | 2.000 | 0.855 | 0.210 | 0.999 | 0.452 | 0.225 | 0.115 | 0.015 |
| clean | 0 | 2.000 | 0.500 | 1.000 | 1.000 | 0.000 | 0.002 | 1.000 | 0.015 |
| noisy | 3 | 1.400 | 0.898 | 0.600 | 0.996 | 0.490 | 0.408 | 0.021 | 0.013 |
| moons | 0 | 2.000 | 0.500 | 1.000 | 1.000 | 0.000 | 0.011 | 0.974 | 0.015 |
| rings | 0 | 2.000 | 0.500 | 1.000 | 1.000 | 0.000 | 0.005 | 1.000 | 0.014 |
| separated | 0 | 2.000 | 0.500 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.015 |
| overlap | 4 | 1.200 | 0.984 | 0.600 | 0.999 | 0.499 | 0.438 | 0.005 | 0.014 |
| anisotropic | 0 | 2.000 | 0.501 | 0.797 | 0.996 | 0.006 | 0.054 | 0.829 | 0.014 |
| uneven | 0 | 2.000 | 0.500 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.014 |
| bridge | 0 | 2.000 | 0.510 | 0.912 | 0.998 | 0.000 | 0.001 | 0.997 | 0.014 |
| noise | 3 | 1.400 | 0.959 | 0.165 | 0.998 | — | — | — | 0.015 |
| gradient | 5 | 1.000 | 1.000 | 0.800 | 1.000 | — | — | — | 0.014 |
| highdim | 5 | 1.000 | 1.000 | 1.000 | 1.000 | — | — | — | 0.041 |
| Wine | 5 | 1.000 | 1.000 | 1.000 | 1.000 | 0.499 | 0.499 | 0.000 | 0.025 |
| HAR | 0 | 2.000 | 0.553 | 0.996 | 0.996 | 0.344 | 0.341 | 0.317 | 0.053 |
| MNIST | 5 | 1.000 | 1.000 | 1.000 | 1.000 | 0.901 | 0.901 | 0.000 | 0.060 |
| Transition | 5 | 1.000 | 1.000 | 1.000 | 1.000 | 0.831 | 0.831 | 0.000 | 0.032 |
| Text | 5 | 1.000 | 1.000 | 1.000 | 1.000 | 0.810 | 0.810 | 0.000 | 0.023 |

## Held-out observations

ARI uses the same nearest training row extension across methods. Native ARI uses the package assignment rule. Probe accuracy uses training labels after fitting to assign each group its majority class.

| Data | KMeans | Ward | DBSCAN | HDBSCAN | Spectral | GMM | graph6 | graph12 | iprob | Native ARI | iprob probe | Constant |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Wine | 0.020 | 0.041 | 0.001 | 0.033 | 0.068 | -0.002 | 0.000 | 0.000 | 0.000 | 0.000 | 0.529 | 0.529 |
| HAR | 0.270 | 0.284 | 0.328 | 0.329 | 0.260 | 0.296 | 0.000 | 0.000 | 0.325 | 0.325 | 0.348 | 0.180 |
| MNIST | 0.214 | 0.200 | -0.000 | 0.013 | 0.229 | 0.143 | 0.000 | 0.000 | 0.000 | 0.000 | 0.087 | 0.087 |
| Transition | 0.122 | 0.129 | 0.250 | 0.000 | 0.206 | 0.265 | 0.000 | 0.000 | 0.000 | 0.000 | 0.184 | 0.184 |
| Text | 0.047 | 0.028 | 0.000 | 0.000 | 0.051 | 0.042 | 0.000 | 0.000 | 0.000 | 0.000 | 0.205 | 0.205 |

## Held-out pair prediction

All candidates use the shared nearest-row extension. The medoid is fixed using the original, unlabeled fitting pairs.

| Data | Selected error | Weighted Brier | Medoid ARI |
|---|---:|---:|---:|
| Wine | 0.500 | 0.500 | 0.000 |
| HAR | 0.339 | 0.340 | 0.325 |
| MNIST | 0.900 | 0.900 | 0.000 |
| Transition | 0.832 | 0.832 | 0.000 |
| Text | 0.807 | 0.807 | 0.000 |
