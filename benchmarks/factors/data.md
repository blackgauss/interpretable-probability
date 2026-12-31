# Anonymous measurement fixtures

Run from the repository root with a new output directory. The optional preparation driver uses NumPy 2.4.6. The zip is read in memory. Neither the Python environment nor the original archive is needed to fit the resulting text observations.

```bash
mkdir -p "$DATA"
curl -fL https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip -o "$DATA/har.zip"
python benchmarks/factors/prepare.py "$DATA"
```

SHA-256 of har.zip is c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031. The 34-case manifest.json pins 136 individual files. Two independent preparations gave manifest SHA-256 6a14d2ad41f0d85b2b269b1821fee91d71614ade001d2c12971a1deb36e45904.

## Observation boundary

Each case has train.txt, val.txt and test.txt. A row is a numeric independent source ID followed by binary measurements, whitespace separated, with no header. IDs serve only for grouping. Every split is shuffled. A random permutation of columns and independent binary category inversions are shared across the three splits of a run. The anonymous observed index i maps to original_columns[i], with binary value XOR flip[i]. All indices start at zero. Only the evaluator may read truth.json, which contains the inverse problem's known grouping, original encoding and generation details. No case name or side file should determine candidate structure.

## Unseen-subject transfer

Reyes-Ortiz, Anguita, Ghio, Oneto and Parra (2013), [Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K), [UCI](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones), CC BY 4.0. The transformation here uses 128-sample inertial windows rather than engineered classification features. The original windows overlap by 50%. Keep every other available row within each subject before subsampling to reduce overlap. Subjects remain the unit of analysis since successive windows still share a person and session.

Seeds 24001–24003 randomly partition the 21 official training subjects into 16 training and five validation subjects. Hold out the nine official test subjects in every run. Draw 125/100/100 windows per subject without replacement for train/validation/test. The 900 test rows per seed represent nine independent people. Average repeated seeds within person before any paired subject resampling. These are technical replicates with overlapping people. Never count the runs as 27 test subjects.

The first six original variables are the within-window population standard deviations for the x,y,z axes of body acceleration and then angular velocity. The last two are the means of total acceleration on x and y. Use strictly above the per-channel training median as the bit before category inversion. No activity label, engineered summary table or subject ID contributes to the bit. Fit and threshold on training rows only. A hidden group may capture movement intensity, sensor orientation, filtering or specific people. There is no ground truth latent graph here. The truth file lists the source row indices selected before shuffle, relative to their official train or test table.

## Synthetic protocols

Use 2,000 training, 500 validation and 500 test draws unless noted. Source IDs are disjoint row indices. All generative binary roots are fair. A channel of strength c flips its input with probability (1−c)/2. Draw each emission strength independently and uniformly between .72 and .90 once per run. The latent tree edges all have strength .60. Seeds are 41000 + 10 times the zero-based family index plus suffix 1, 2 or 3. Families in order:

1. noise, eight independent fair bits.
2. shuffled, eight .80 channels of one latent bit, independently permuted within each split.
3. mix2, eight observations of one binary latent state.
4. mix3, nine observations of one uniformly sampled ternary state. Original column j measures whether the state equals j modulo three.
5. groups, correlated binary parents of three and four variables and one independent nuisance bit.
6. tree, a chain of three hidden nodes with three, four and five emissions respectively.
7. parity, two independent bits and their XOR through a .94 channel plus three noise bits. Direction of the XOR is not identifiable.
8. overlap, the two correlated parent groups above with an additional .94 channel of the XOR of their two latent values.

Wide cases at 16, 32, 64 and 128 observations use seed 51000 plus width, four emissions per latent node and binary heap parent floor((i−1)/2). At width 64 repeat at 500 and 5,000 training draws and with a chain of 16 hidden nodes using seeds 52000, 52001 and 52002 respectively. Scale cases vary the draws and loadings as well as the specified resource dimensions. They are engineering stress probes, not controlled evidence that width causes accuracy differences. In side files link applies only when edges is nonempty. The ordered original emission strengths exclude nuisance and shared variables.
