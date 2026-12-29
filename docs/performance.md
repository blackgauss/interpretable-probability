# On an ordinary computer

[Back to the front page](../README.md)

Running well on consumer hardware is a goal. This is the starting point, on a
laptop with a Ryzen 9 5900HS (8 cores) and 16 GB, from `cargo bench -p
iprob-train --bench laptop` on 28 December 2026. One run, so small differences
mean nothing.

| | size | time | peak memory |
|---|---|---|---|
| linear regression | 10,000 x 10 | 0.8 s | 31 MB |
| linear regression | 1,000 x 50 | 0.7 s | 14 MB |
| ridge, 4 lambdas | 10,000 x 10 | 3.1 s | 31 MB |
| ridge, 4 lambdas | 1,000 x 50 | 6.9 s | 15 MB |
| naive Bayes | 100,000 x 20 | 0.1 s | 267 MB |
| Markov chain, 50 states | 10,000 sequences of 30 | 1.3 s | 938 MB |
| decision tree, depth 8 | 10,000 x 10 | 0.1 s | 31 MB |
| decision tree, depth 8 | 100,000 x 10 | over 10 s | |
| sampling, 1 thread | | 370 million draws/s | 3 MB |
| sampling, 16 threads | | 2.8 billion draws/s | 3 MB |
