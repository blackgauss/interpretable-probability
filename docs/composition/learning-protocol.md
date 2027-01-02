# Composed prediction protocol

Freeze before inspecting test results. Run on CPU, one process per trial. All scores use weighted means. Selection uses exact sum-of-classes Brier and picks the first candidate within 0.002 of minimum, in the declared simplicity order. For readability report single-positive-coordinate Brier (half that), natural log loss with probabilities clipped only for reporting at 1e-9, and mean absolute calibration gap across ten equal-width bins weighted by observed mass. Timings include all methods in each run. Preserve every result including negative comparisons. Report mean and range across seeds or successive test blocks; temporal blocks need not be independent.

## Noisy signs

Use seeds 13, 29, 61. Each episode has one fair hidden bit, two independent reports conditional on it and a final reward bit agreeing with the hidden bit with probability 3/4. Reports pass through symmetric error channels with error probabilities (1/5,1/5) or (1/10,2/5). Generate 2,000 independent episodes per seed and setting. Reveal only reports and reward to the learner. Compare constant, flat and individual models, mean, routing by confidence, hard cascade, soft stack and another level, held-out selection, generating reference and a deliberately incorrect reference counting the first report twice. Compare opposite-sign episodes separately.

## Bike demand

Use the UCI Bike Sharing Dataset, day.csv sorted by numeric instant. Predict casual rentals >= 1000 given same-day weather and calendar (an association, not a forecast before weather is known). Use rows 1–365 for the initial fits, 366–465 for stacking, 466–545 for an additional level, 546–605 for validation and 606–731 for final evaluation. The test uncertainty summary uses three contiguous 42-day blocks. No counts, revenue or target-derived features are allowed. Calendar expert uses day of week and season with half-count smoothing. Weather tree uses temperature, humidity and wind speed. The simple flat model sees both views. Use an offline simulated calendar/weather table with identical split lengths for smoke testing.

## Common design

Fit supervised learners only with strictly earlier stages. In synthetic episodes use stages of sizes 800, 400, 300, 200 and 300. Declare calendar categories and sign alphabet up front. Initial trees use depth 4, stacks use depth 3; minimum leaf 5 and two pseudo-observations toward the fit mean. Compare constant, individual views, flat, average, confidence routing (ties favor first), trees on hard labels and positive probabilities, and a second stack on the prior stack plus both experts. Evaluate all candidates on identical rows. Keep original fits frozen throughout. No tuning or test-driven stopping.


## Supplemental control

After seeing the two noise settings, add a third with both error rates 1/2, keeping the seeds, sizes, formulas and selection policy fixed. Neither report contains information about reward under this law. Compare the observed test scores to the known 1/2 probability. For each of the three settings, check all four report patterns against the frozen generative diagram by direct and compiled inference. This supplements the original comparisons without changing their selection.
