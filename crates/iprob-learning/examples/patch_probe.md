# What do neighboring patches teach a hidden layer?

Run from the workspace root with the extracted CIFAR-10 binary batches.

```sh
cargo run --release -p iprob-learning --example patch_probe -- "$CIFAR_DIR"
```

Use data_batch_1.bin for training, data_batch_2.bin for validation and test_batch.bin for final evaluation. Split by image before extracting the 4 × 4 grid of 8 × 8 patches. The 16 integers describe color, brightness, local contrast, gradients and spatial differences. For each direction separately, draw 4,096 training examples with replacement using seed 817. Predict eight binary descriptor thresholds one patch right or down. No object labels enter the networks. Shuffle entire target vectors within each split for the control.

The original pilot used the dense optimizer. Here we add checkpoint selection on 512 samples from the second batch with seed 818. Each 16 → 8 → 8 network gets seed 77, up to 100 epochs, batches of 64 and learning rate 0.003. Export a 16-bit fractional approximation without a head refit and divide the exact rational training loss by eight for display. Test MSE uses numerical predictions. Only the separate Brier diagnostic clips them to [0, 1].

Freeze both numerical hidden layers. Concatenate their outputs across patches to get 256 features. For each representation standardize columns using the first training batch, normalize each image to unit length where nonzero, then fit the same numerical ridge probe with penalty one on all 10,000 labeled training images. This small example solves the regularized equations in f64 to reproduce the earlier probe. It provides no exact certificate. On the untouched test batch, iprob_learning::representation::aligned compares predicted and true label partitions exactly. Disagreement counts how often two independent draws share a class under just one partition. It ignores class names, so read it alongside accuracy.

## Reproduction checks

The regenerated training and test descriptors in little-endian f32 order matched the archived 20,480,000 bytes exactly (SHA-256 8096aefcfeb04f1053fb3cc1f9e5c845e40fb3c0259467e8576ed7d7fed87972). A separate local replay through the Rust probe matched the historical raw count and both archived dense-model counts below. Those historical weights are external to the repository. This comparison changes the optimizer and adds validation, so it cannot isolate either effect.

| Frozen features | Dimensions | Test accuracy | Pair disagreement |
| --- | ---: | ---: | ---: |
| Patch RGB averages | 48 | 37.14% | 16.75% |
| Raw descriptors | 256 | 55.25% | 13.12% |
| Historical dense spatial | 256 | 51.88% | 13.78% |
| Historical dense shuffled | 256 | 45.36% | 14.99% |
| Scalable spatial | 256 | 50.63% | 13.92% |
| Scalable shuffled | 256 | 34.79% | 16.69% |

| Fit | Epoch | Exported train MSE | Test MSE | Test Brier |
| --- | ---: | ---: | ---: | ---: |
| Right | 95 | 0.165721 | 0.168860 | 0.167879 |
| Down | 84 | 0.190001 | 0.192400 | 0.191712 |
| Right shuffled | 0 | 0.241672 | 0.241547 | 0.241547 |
| Down shuffled | 79 | 0.242270 | 0.244267 | 0.244266 |

The fourth rightward unit averaged 1.036 on dark patches and 0.307 on bright ones (brightness descriptor above 14). The eighth downward unit went the other way, from 0.260 to 0.884. These are test-set associations. They show sensitivity to local appearance. They do not establish object recognition. In fact, raw descriptors exposed more class information to the same probe. The shuffled rightward model chose the constant predictor, leaving half the control coordinates zero. This affects the accuracy gap even though the nominal dimensions match. These are single-seed diagnostics.
