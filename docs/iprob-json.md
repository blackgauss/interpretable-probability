# The `iprob` program

```sh
cargo run --release --quiet -p iprob -- <file.json>
```

`<file.json>` holds one case or an array of cases. The output has the same shape,
in the same order. The exit code is 0 unless the file cannot be read or parsed; a
case that cannot be answered is still an object, with `"ok": false`.

## Input case

```json
{
  "id": "example",
  "kind": "expectation",
  "engine": "exact",
  "measure": ["1/10", "3/10", "3/50", "9/100", "3/20", "11/50", "1/25", "1/25"],
  "f": ["0", "2", "10", "10", "0", "2", "10", "10"]
}
```

* `id` — string, echoed in the output.
* `kind` — one of the kinds below.
* `engine` — `"exact"` or `"sample"`. Default `"exact"`.
* `seed` — u64, only for `engine: "sample"`. Same seed and same `samples` must
  give the same answer, bit for bit.
* `samples` — u64, only for `engine: "sample"`.
* Everything else is the payload of the kind (below).
* **Rationals** are strings `"a/b"` (numerator over denominator, `b > 0`), or
  bare JSON numbers. In the exact engine they are parsed exactly and never
  rounded. In the sample engine they are used as weights.

## Output

```json
{
  "id": "example",
  "kind": "expectation",
  "engine": "exact",
  "ok": true,
  "value": "167/50",
  "vector": null,
  "matrix": null,
  "stderr": null,
  "note": null
}
```

* `value` — a rational string or a number: the scalar answer.
* `vector` — array of rationals/numbers, when the kind answers with a vector
  (`pushforward`, `cond_expectation`, `stopping_time.distribution`, `moments.mean`).
* `matrix` — array of rows, when the kind answers with a matrix
  (`kernel_compose`, `projection_matrix`, `moments.cov`).
* `stderr` — number, only for `engine: "sample"`: the standard error of
  `value`: the 95% interval is `value ± 1.96 · stderr`.
* `ok` — false if the case is malformed or unanswerable; `note` says why.
* Only the JSON goes to stdout. Diagnostics go to stderr.

## Kinds

| `kind` | payload | answers |
|---|---|---|
| `atoms` | `partition: [[usize]]` | `vector`: one atom per line of the partition |
| `event_mass` | `measure`, `event: [usize]` | `value` |
| `expectation` | `measure`, `f: [Rat]` | `value` |
| `pushforward` | `measure`, `f: [usize]` | `vector` |
| `classification` | `f: [usize]` | `vector`: the fibres of `f`, in order of first appearance |
| `moments` | `measure`, `X: [[Rat]]` | `vector` (means) and `matrix` (covariance) |
| `cond_expectation` | `measure`, `f: [Rat]`, `g: [[usize]]` (atoms of G) | `vector` |
| `projection_matrix` | `measure`, `g: [[usize]]` | `matrix` (n×n) |
| `best_linear_predictor` | `measure`, `y: [Rat]`, `X: [[Rat]]` | `vector` = `[alpha, beta…, error]` |
| `kernel_apply` | `measure`, `K: [[Rat]]` | `vector` |
| `kernel_compose` | `K: [[Rat]]`, `L: [[Rat]]` | `matrix` |
| `kernel_laws` | `K`, `L` | `vector` = `[assoc_err, unit_err, interchange_err, copy_comm_err]`, the first three exact 0 when the law holds; the last is 1 if `K` is a function, so that copying commutes with it, and 0 otherwise |
| `filtration` | `steps: [[[usize]]]` (each a partition) | `vector` = `[increasing, atoms_at_step_0, atoms_at_step_1, …]`, `increasing` = 1 when every step refines the next |
| `martingale_test` | `measure`, `M: [[Rat]]` (T+1 rows, one for each time, of n values), `steps: [[[usize]]]` | `value` = max residual over the outcomes that can occur, `note` = "martingale" or not |
| `stopping_time` | `measure`, `tau: [usize]` | `vector` = law of τ over steps 0..max, `value` = E[τ] |
| `doob` | `measure`, `M` and `steps` as for `martingale_test` | `matrix` = 2T+1 rows: row 0 is M_0, rows 1..T are the predictable part A_1..A_T, rows T+1..2T are the martingale part N_t = M_t - M_0 - A_t |

With `engine: "sample"`, these kinds are estimated, with `stderr`: `expectation`,
`event_mass`, `moments` (mean and covariance), `pushforward`, `kernel_apply` and
`stopping_time` (the mean). All others are still answered exactly, and `note` says so.

An event is a set, so an outcome that is listed twice counts once. Lists that do not fit the
measure are refused by both engines. The sampling engine also refuses a `K` whose rows do not
add to 1, as nothing can be drawn from them; the exact one multiplies them as they are.
