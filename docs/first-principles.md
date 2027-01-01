# What is a measurement worth?

A factory inspects parts using a lamp. Replacing the lamp is expensive. A colleague proposes a cheaper improvement. Install a second display so that both operators can read the signal. Will two readings improve the decision?

The answer depends on what was measured twice. It also depends on what the operators can do. We can keep those two questions separate in a program, and still use the same probability calculation for both.

[Run the code](tour.md) · [Inspect the Rust consumer](../examples/tour/src/main.rs)

## Start with the record

Suppose a reference inspection established the condition of each of a hundred parts. These are invented teaching data.

| Part | Off | On | Total |
|---|---:|---:|---:|
| Good | 72 | 8 | 80 |
| Faulty | 4 | 16 | 20 |
| Total | 76 | 24 | 100 |

In Rust, each column or row label belongs to a finite `Space`. The four integers form a `Counts` table. A table records occurrences. A probability `Measure` assigns mass to outcomes, with total one. If we draw one of these records uniformly, its joint law is the table divided by 100. If we claim these chances also describe tomorrow's production, we have made a further assumption. No arithmetic operation can establish that assumption.

Keep the lamp's behaviour separate from the frequency of faults. Dividing **each row by its own sum** gives a conditional probability table. In iprob, `Counts::frequencies` returns an `Arrow` from part condition to lamp reading. Call it K. Each input selects a distribution on outputs.

| Input | K(off) | K(on) |
|---|---:|---:|
| Good | 9/10 | 1/10 |
| Faulty | 1/5 | 4/5 |

This operation has a domain. With no faulty examples the second row would require division by zero. The library rejects that estimate. Supplying a smoothing rule would introduce information beyond the observed counts. The choice belongs to the estimator.

## Make the direction explicit

Let p be the input law (4/5, 1/5). Think of it as an arrow from the one-point space, created by `Arrow::state`. The one point means there is no input to supply. Composition with K produces a prediction about the light. Each possible route contributes its probability.

    P(on) = (4/5)(1/10) + (1/5)(4/5) = 6/25

This is the same calculation as `prior.then(&sensor)`. In general, a composite arrow from x to z has entries

    (K then L)(z | x) = sum over y of K(y | x) L(z | y).

The intermediate y must contain the information L needs. If the second mechanism also uses x, carry x along. Hiding a dependency in a function that appears to take only y silently changes the model.

Now observe that the light is on. The faulty route contributed 4/25 of the original mass. Its share of the surviving mass is (4/25)/(6/25) = **2/3**. Counting the 16 faults among 24 lit parts checks the result directly. This is Bayes' rule, implemented by `sensor.invert(&prior)`. Check the returned `impossible` list. A zero-mass outcome determines no posterior, even though a total arrow needs a stored row there.

What if process improvements reduce the incoming fault rate to 1/100 while K remains unchanged? The faulty contribution becomes 8/1000 and the good contribution 99/1000. The very same light then means a fault probability of only **8/107**. Saving an inverse without the population it describes is an easy way to make an accurate calculation answer the wrong question.

## A decision gives information a price

First award one point for a correct classification and zero otherwise. Without a lamp, always call the part good. That earns 80 points per 100 on average. With the lamp, choose the larger count in each column. Call dark parts good and lit ones faulty. That earns 72 + 16 = 88. The information is worth at most **8 additional correct calls per 100 parts**, before measurement costs.

The function `iprob::value` computes this expected utility for any finite action table. Multiply each route mass by the payoff of an action, sum over hidden states, choose the best action separately for each possible reading, and finally sum over readings. Keeping the maximum inside that last sum is what allows a decision to depend on the observation.

Change the loss for missing a fault to 25 and keep the loss for rejecting a good part at one. Among dark parts, accepting everything costs 4 × 25 = 100, rejecting everything costs 72. Among lit parts the corresponding costs are 400 and 8. Rejecting every part now wins even with the lamp. For these two available actions its decision value has fallen to zero. The lamp still carries statistical information. A third action, such as an inspection, could make it useful again.

## Where a second display goes wrong

`Arrow::copy` duplicates one draw. Its only possible outputs here are (off, off) and (on, on). The pair leads to exactly the same choices as the original. Forgetting one coordinate recovers the first experiment. Copying reconstructs the second. A decision rule for either can therefore be used with the other. This is the simplest example of the reasoning behind [Blackwell's comparison of experiments](https://doi.org/10.1214/aoms/1177729032). The library's `compare` asks about simulation by another channel, a stronger comparison than checking one payoff.

Two sensors drawn independently given the part condition would be a different model. For two positive readings the faulty contribution would be (1/5)(4/5)² and the good contribution (4/5)(1/10)², giving 16/17. Treating two displays of one signal as independent would inflate 2/3 to 16/17. Exact fractions make the error easy to see. They cannot prevent a mistaken independence assumption.

## Where learning enters

A useful interface for supervised estimation is a function from counts to a predictive arrow. Empirical frequencies fit one row at a time. A constant model pools everything. A tree pools rows that follow the same path. A logistic model shares coefficients across inputs. Each makes a different commitment about which cases should inform one another. Once fitted, we can ask each for a prediction on the same target space.

This interface loses information if we collapse a history into a table too early. Measurements taken from the same part share a source. Predicting the next reading on an existing part and predicting a reading on a new part require different splits. Keep source identifiers and dates until the split is fixed. Estimate preprocessing and candidates on training records, choose complexity on validation records and open the test set only for evaluation. The [table demonstration](tour.md) shows how even a correctly selected model can lose on a new sample.

Accuracy throws away the difference between a probability of 0.51 and one of 0.99. A probability score can keep it. For an observed class, sum the squared differences between the predicted vector and the one-hot truth. A binary prediction (1/2, 1/2) incurs 1/2 by this convention. Scoring just the positive coordinate gives 1/4. Name the convention before comparing measurements. For predictive evaluation and model selection see [James, Witten, Hastie and Tibshirani](https://www.statlearning.com/).

## Which distinctions can we afford to forget?

Suppose the display also reports a workstation ID. A map that forgets ID groups readings into blocks. The set of blocks is a **quotient**. Its probability is obtained by adding the mass of the points in each block. In iprob, `Information` describes distinctions between points. A statistic is sufficient for a family when a common reconstruction channel recovers the original laws from the reduced ones. Simply observing equal decisions for one utility establishes much less.

A **symmetry** can justify pooling when a relabelling preserves the relevant law and the question. If we ask which workstation failed, exchanging workstation labels may change the answer. A **relation** records which pairs can occur or which observations are linked. It carries no probability weights on its own. Two models can allow exactly the same pairs and give them very different chances.

Finally imagine the reference inspector is gone. The condition of a part is now a latent variable. The observed rate 6/25 can arise from the mechanism above, or from a lamp that turns on with chance 6/25 regardless of condition. Under the latter model a light leaves the fault chance at 1/5. The observations alone cannot choose between these posteriors. Additional independent evidence, intervention or assumptions are required. This is why a search over hidden diagrams must allow competing explanations.

## Compute only what the question needs

Imagine a root bit with 79 conditionally independent children. We ask only about the root and its first child. In the product of local laws, every other child appears in its own factor. Summing over that child gives one for every root state. Repeating this step leaves a four-entry table, even though the joint lists 2^80 outcomes. The [compiler demonstration](tour.md#verify-a-small-answer-in-a-large-space) checks this reduction against arithmetic and replays a certificate.

This is a form of variable elimination. The cost depends on which variables meet in intermediate factors and what the output must contain. Request all 80 bits as an explicit table and the output alone defeats the shortcut. A dense mechanism can also force large intermediates for a small answer. A budget refusal is a useful result in either case.

Here are three separate reasons to trust or challenge a result. The sampling design determines which population the counts can describe. The fitted structure determines which probabilities follow from the assumptions. The verifier checks the calculation for that frozen structure and query. A successful check at the third level leaves both earlier questions open.

[Continue to the runnable examples](tour.md) · [Explore conditioning and comparison](arrows.md) · [Return to the guide](../README.md)
