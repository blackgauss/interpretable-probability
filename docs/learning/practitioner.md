# Counts, later customers and rare decisions

[Install the CLI and client](README.md) · [Rust walkthrough](../../crates/iprob-tabular/examples/cohort.rs) · [Reproduce the checks](../../benchmarks/foundations/README.md)

## Try the exact rare-event case

Two equal populations have positive rates 2% and 14%. Guessing “no” everywhere gets 92% right. A field separating them is useful if missing a positive costs nine times as much as a false alarm.

```python
import iprob
from fractions import Fraction

rows = [
    {"risk": risk, "copy": risk, "y": label, "count": count}
    for risk, counts in enumerate(((49, 1), (43, 7)))
    for label, count in enumerate(counts)
]
model = iprob.classifier().fit(rows, "y", weight="count")
payoff = {"classes": ["0", "1"], "actions": ["ignore", "act"],
          "values": [[0, -1], [-9, 0]]}
def gain(**options):
    return model.value_of_information(rows, "copy", weight="count", **options)

assert gain() == 0
assert gain(utility=payoff) == Fraction(1, 5)
assert gain(metric="brier") == Fraction(9, 2500)
print(gain(utility=payoff, details=True))
```

Rows in the payoff table follow the named classes, columns follow the named actions. Use negative costs. Integer, decimal and fraction strings preserve exact inputs. The client returns Fraction for a scalar or exact JSON-compatible fields with details enabled. Group action indices refer to the returned actions array. Ties list all optimal actions.

The model splits on risk. Its duplicate copy is absent from the rules, yet observing it reveals the same risks. Read used_in_splits, laws_differ and improves_decision separately. A zero gain can mean the best action stays the same. The gain uses fitted laws on the reference population before observing other fields. It measures neither causation nor the extra benefit after knowing risk. Raw cells define groups, so even distinct spellings of the same number form separate observations. Use meaningful groups and a representative reference population.

## Evaluate new people on later days

Run `python3 benchmarks/foundations/fixture.py /tmp/cohort` from the workspace root. This synthetic example uses numeric days and reverses a segment effect. The first day of validation is 72 and test starts on day 96.

```python
import iprob
rows = iprob.read_csv("/tmp/cohort/cohort.csv")
parts = iprob.split(rows, group="person", time="day", boundaries=(72, 96),
                    weight="count")
print(parts["stats"], parts["exclusion_reason"])

def table(name):
    return [{k: v for k, v in rows[i].items() if k not in ("person", "day")}
            for i in parts[name]]

train, val, test = map(table, ("train", "validation", "test"))
model = iprob.classifier(depth=6).fit(train, "y", weight="count",
    validation=val, validation_weight="count")
print(model.learning_history(details=True))
print(model.describe(test))
print(model.loss(test, weight="count") / 2)
print(model.diagnostics(test)[:1])
evidence = model.explain(test)["evidence"]["components"][0]
source_ids = [parts["train"][i] for i in evidence["rows"]]
```

You should see depth 1 and binary Brier about 0.0591. A warning flags 62 unseen cells. Predict with `model.predict(test, strict=True)` to reject novel categories. By default their category indicators are all zero. Known missingness uses a separate indicator. Unexpected missing cells, invalid numbers and missing columns remain errors. Prediction requires only the fitted features. Evidence includes original fit positions, aligned masses, sum, prediction and the model's prior and mixture weights. Treat those records as sensitive.

Use `shares=(0.6, 0.2)` instead of boundaries to select the same windows here. Shares floor each fraction of distinct time blocks independently, and test gets the remainder. Group alone counts people, shuffle alone counts rows. Integer train and validation arguments still count blocks. Equal times stay together. A group belongs to its first window. Later appearances are excluded, never reassigned to earlier data. Even zero-weight rows establish arrival dates. This design estimates performance on newcomers. Use time alone if forecasting returning people is the intended task. Request `report=True` for detailed single-policy splits. Keep the split and input order for replay.

## Weight and score conventions

- Fit, validation, loss and reference weights are independent. Each defaults to one per row. Name each explicitly. Use nonnegative integer counts or exact rational mass with positive total. Weight columns are excluded from fit features. Drop IDs, time and any leakage fields yourself.
- Minimum leaf size and prior strength use raw mass units. Integer counts behave like copies within fixed splits. Fractional mass need not sum to one. With total mass one, even a minimum of one forbids a split. Normalizing weights can change the result.
- loss averages weighted squared error for regression and sums squared errors across classes before averaging for classification. Divide by two for conventional binary Brier. The optional model-implied Brier reduction already uses one binary coordinate and sums coordinates for multiclass.
- Validation picks the shallowest tested depth within tolerance of the best loss. Tolerance uses the same units as loss. Keep test rows untouched. simplified pools existing statistics without refitting. It can only make a fitted tree shallower.

## Migration

Old fit, split, predict, learning_history and value calls retain their defaults. Default history remains the exact list. Request details for decimals, best and selected markers, current depth, tolerance and manual status. Novel-category predictions now warn on stderr or via Python warnings. Exact JSON stays on stdout. New files use iprob-tabular/2 and iprob-learning/2. Readers accept version 1 and leave unavailable selection metadata null. Older binaries cannot read version 2. Keep old files if you need rollback. Python load followed by save preserves the input bytes until the model changes.
