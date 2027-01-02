# Composition scale protocol

Frozen before the first run. Use a CPU with default budgets and one Rayon worker. Run three fresh release processes per case, compare exact laws each time, and report median phase times, maximum resident memory and all failures. No statistical sampling. Measure the deterministic cases below.

* Depth 8, 16, 32, 64 and 128 including a point source, with a binary channel that retains its input half the time and resamples uniformly otherwise. Independently compare the rational recurrence and manual Arrow composition to a single output from the compiled and direct model. Replay a 64-node artifact separately. Attempt depth 129 to exercise the layer cap.
* Width 2, 4 and 8 labels through 16 nodes with the same law. Sweep a joint query of 1, 2, 4 and 8 outputs on a 16-node binary chain.
* Shared fan-out 2, 4, 8 and 16 noisy children fed by one uniform bit, followed by a conjunction. Vary expert count 2, 4, 8 under one uniform selector. Append 64 and 512 unused binary descendants to the depth-16 query.
* Ask for 16 octal outputs under a Linux virtual-memory cap of 512 MiB. Both shape preflight and compilation must refuse before allocating the answer. Never call native elimination directly on that request.
* Capture construction, serialization, preflight, compile, execution, ten reruns, direct comparison, proof generation and verification, local table size, shape, actual kernel counts and bit growth, packet and proof bytes. Record process high-water memory separately from table counters. No elapsed-time pass thresholds.
