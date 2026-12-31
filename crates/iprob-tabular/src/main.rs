use iprob_data::{number, Dataset};
use iprob_tabular::{Config, Fitted};
use serde_json::{json, Value};
use std::fs;
type Result<T> = std::result::Result<T, String>;
fn csv(file: &str) -> Result<Dataset> {
    Dataset::from_csv(&fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?)
}
fn save(model: &Fitted, path: &str) -> Result<Value> {
    let bytes = serde_json::to_vec(&model.to_value()).map_err(|e| e.to_string())?;
    let mut out = fs::File::create_new(path).map_err(|e| format!("{path}: {e}"))?;
    std::io::Write::write_all(&mut out, &bytes).map_err(|e| e.to_string())?;
    Ok(model.summary())
}
fn read(file: &str) -> Result<Fitted> {
    let v = serde_json::from_slice(&fs::read(file).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    Fitted::from_value(&v)
}
type UtilityTable = (Vec<String>, Vec<Vec<iprob::Rational>>);
fn utility_table(path: &str, classes: &[String]) -> Result<UtilityTable> {
    let v: Value = serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let actions: Vec<String> =
        serde_json::from_value(v["actions"].clone()).map_err(|_| "expected action labels")?;
    let labels: Vec<String> =
        serde_json::from_value(v["classes"].clone()).map_err(|_| "expected class labels")?;
    let rows = v["values"].as_array().ok_or("expected utility values")?;
    let valid = |names: &[String]| {
        !names.is_empty()
            && names.iter().all(|s| !s.is_empty())
            && names
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                == names.len()
    };
    if !valid(&actions)
        || !valid(&labels)
        || labels.len() != classes.len()
        || rows.len() != labels.len()
        || labels.len().saturating_mul(actions.len()) > 1_000_000
    {
        return Err("expected distinct class and action labels and one utility row per class within cell budget".into());
    }
    let matrix = classes
        .iter()
        .map(|name| {
            let i = labels
                .iter()
                .position(|s| s == name)
                .ok_or("class labels do not match model")?;
            let row = rows[i]
                .as_array()
                .filter(|r| r.len() == actions.len())
                .ok_or("expected one utility per action")?;
            row.iter()
                .map(|q| match q {
                    Value::String(s) => number(s),
                    Value::Number(n) if n.is_i64() || n.is_u64() => number(&n.to_string()),
                    _ => Err("use integers or exact decimal/rational strings for utilities".into()),
                })
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((actions, matrix))
}
const HELP:&str="iprob-tabular evaluate TABLE TARGET OPTIONS.json MODEL.json\niprob-tabular replay-evaluation TABLE REPORT.json MODEL.json\niprob-tabular fit TRAIN.csv TARGET MODEL.json [--weight COLUMN] [--validation VAL.csv] [--validation-weight COLUMN] [--regression] [--depth N] [--trees N] [--min-leaf N] [--prior N] [--max-cells N] [--tolerance DECIMAL] [--seed N]\niprob-tabular predict MODEL.json DATA.csv [--exact] [--strict] [--diagnostics]\niprob-tabular explain MODEL.json DATA.csv ROW_INDEX\niprob-tabular describe MODEL.json DATA.csv ROW_INDEX\niprob-tabular inspect MODEL.json\niprob-tabular event MODEL.json DATA.csv ROW_INDEX CLASS\niprob-tabular simplify MODEL.json DEPTH OUTPUT.json\niprob-tabular value MODEL.json REFERENCE.csv FIELD [--weight COLUMN] [--utility FILE.json] [--details]\niprob-tabular loss MODEL.json DATA.csv [--weight COLUMN]\niprob-tabular split-report DATA.csv counts|shares|boundaries FIRST SECOND [--group FIELD] [--time FIELD] [--weight COLUMN] [--seed N]\niprob-tabular split DATA.csv group|time|shuffle FIELD TRAIN_BLOCKS VALIDATION_BLOCKS SEED";
fn run(args: &[String]) -> Result<Value> {
    let a: Vec<_> = args.iter().map(String::as_str).collect();
    match a.as_slice() {
        ["evaluate", file, target, config, model] => {
            let options = serde_json::from_slice(&fs::read(config).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
            let result = iprob_tabular::selection::evaluate(&csv(file)?, target, &options)?;
            save(&result.model, model)?;
            Ok(result.report)
        }
        ["replay-evaluation", file, report, model] => {
            let v: Value = serde_json::from_slice(&fs::read(report).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
            let target = v["question"].as_str().ok_or("missing question")?;
            let options = serde_json::from_value(v["config"].clone()).map_err(|e| e.to_string())?;
            let original = read(model)?;
            let result = iprob_tabular::selection::evaluate(&csv(file)?, target, &options)?;
            if result.report != v || result.model.to_value() != original.to_value() {
                return Err("evaluation or fitted model disagrees with replay".into());
            }
            Ok(result.report)
        }
        ["split-report", file, kind, first, second, flags @ ..] => {
            use iprob_data::SplitSize;
            let size = match *kind {
                "counts" => SplitSize::Counts(
                    first.parse().map_err(|_| "invalid train count")?,
                    second.parse().map_err(|_| "invalid validation count")?,
                ),
                "shares" => SplitSize::Shares(number(first)?, number(second)?),
                "boundaries" => SplitSize::Boundaries(
                    number(first)?,
                    (*second != "-").then(|| number(second)).transpose()?,
                ),
                _ => return Err("expected counts, shares or boundaries".into()),
            };
            let (mut group, mut time, mut weight, mut seed) = (None, None, None, 71);
            let mut opts = flags.iter().copied();
            while let Some(k) = opts.next() {
                let v = opts.next().ok_or("missing split option value")?;
                match k {
                    "--group" => group = Some(v),
                    "--time" => time = Some(v),
                    "--weight" => weight = Some(v),
                    "--seed" => seed = v.parse().map_err(|_| "invalid seed")?,
                    _ => return Err(format!("unknown split option {k}")),
                }
            }
            Ok(json!(
                csv(file)?.split_report(group, time, seed, size, weight)?
            ))
        }

        ["split", file, kind, field, train, val, seed] => {
            use iprob_data::Order;
            let seed = seed.parse().map_err(|_| "invalid seed")?;
            let order = match *kind {
                "group" => Order::Group {
                    column: field,
                    seed,
                },
                "time" => Order::Time(field),
                "shuffle" => Order::Shuffle(seed),
                _ => return Err("split mode must be group, time or shuffle".into()),
            };
            let s = csv(file)?.split(
                order,
                train.parse().map_err(|_| "invalid training size")?,
                val.parse().map_err(|_| "invalid validation size")?,
            )?;
            Ok(json!({"train":s.train,"validation":s.validation,"test":s.test}))
        }
        ["fit", train, target, path, flags @ ..] => {
            let mut cfg = Config::default();
            let mut validation = None;
            let mut reg = false;
            let mut weights = iprob_tabular::Weights::default();
            let mut cells = 10_000_000;
            let mut opts = flags.iter().copied();
            while let Some(k) = opts.next() {
                if k == "--regression" {
                    reg = true;
                    continue;
                }
                let v = opts
                    .next()
                    .ok_or_else(|| format!("missing value for {k}"))?;
                let n = || v.parse::<usize>().map_err(|_| format!("invalid {k}"));
                match k {
                    "--validation" => validation = Some(csv(v)?),
                    "--weight" => weights.train = Some(v),
                    "--validation-weight" => weights.validation = Some(v),
                    "--depth" => cfg.max_depth = n()?,
                    "--trees" => cfg.trees = n()?,
                    "--min-leaf" => cfg.min_leaf = n()?,
                    "--max-cells" => cells = n()?,
                    "--prior" => cfg.prior_weight = n()?,
                    "--tolerance" => cfg.tolerance = number(v)?,
                    "--seed" => cfg.seed = v.parse().map_err(|_| "invalid seed")?,
                    _ => return Err(format!("unknown option {k}")),
                }
            }
            let model = Fitted::fit_weighted(
                &csv(train)?,
                target,
                reg,
                validation.as_ref(),
                cfg,
                cells,
                weights,
            )?;
            save(&model, path)
        }
        ["simplify", path, depth, out] => save(
            &read(path)?.simplified(depth.parse().map_err(|_| "invalid depth")?)?,
            out,
        ),
        ["loss", path, data, flags @ ..] => {
            let weight = match flags {
                [] => None,
                ["--weight", v] => Some(*v),
                _ => return Err("expected optional --weight COLUMN".into()),
            };
            let m = read(path)?;
            Ok(
                json!({"metric":if m.classes().is_empty(){"mse"}else{"sum_brier"},"loss":m.loss(&csv(data)?,weight)?.to_string()}),
            )
        }
        ["value", path, data, field, flags @ ..] => {
            let m = read(path)?;
            let k = m.classes().len();
            if k == 0 || k.saturating_mul(k) > 1_000_000 {
                return Err("expected classification with at most 1000 classes".into());
            }
            let mut weight = None;
            let mut custom = None;
            let mut details = false;
            let mut opts = flags.iter().copied();
            while let Some(k) = opts.next() {
                match k {
                    "--weight" => {
                        weight = Some(opts.next().ok_or("expected reference weight column")?)
                    }
                    "--utility" => custom = Some(opts.next().ok_or("expected utility file")?),
                    "--details" => details = true,
                    _ => return Err(format!("unknown value option {k}")),
                }
            }
            let (actions, utility) = if let Some(file) = custom {
                utility_table(file, m.classes())?
            } else {
                (
                    m.classes().to_vec(),
                    (0..k)
                        .map(|i| (0..k).map(|j| iprob::rat_int((i == j) as i64)).collect())
                        .collect(),
                )
            };
            let decision = m.decision(&csv(data)?, field, &utility, weight)?;
            let mut v = if details {
                decision.explanation()
            } else {
                json!({"gain":decision.gain.to_string(),"brier_reduction":decision.brier_reduction.to_string(),"used_in_splits":decision.used})
            };
            v["utility"] = json!(if custom.is_some() {
                "custom"
            } else {
                "correct classification"
            });
            v["classes"] = json!(m.classes());
            v["actions"] = json!(actions);
            if details {
                v["utilities"] = json!(utility
                    .iter()
                    .map(|row| iprob_train::rationals_value(row))
                    .collect::<Vec<_>>());
                v["field"] = json!(field);
            }
            Ok(v)
        }
        ["event", path, data, i, label] => {
            read(path)?.event_program(&csv(data)?, i.parse().map_err(|_| "invalid row")?, label)
        }
        ["describe", path, data, i] => Ok(Value::String(
            read(path)?.describe(&csv(data)?, i.parse().map_err(|_| "invalid row")?)?,
        )),
        ["inspect", path] => Ok(read(path)?.summary()),
        ["predict", path, data, opts @ ..]
            if opts
                .iter()
                .all(|o| matches!(*o, "--exact" | "--strict" | "--diagnostics")) =>
        {
            let m = read(path)?;
            let d = csv(data)?;
            let diagnostics = m.diagnostics(&d, opts.contains(&"--strict"))?;
            let unseen = diagnostics.iter().filter(|v| v.kind == "unseen").count();
            if unseen > 0 {
                eprintln!("Warning: {unseen} unseen categorical cells used all-zero level indicators. Request diagnostics for row details.")
            }
            let rows = m
                .predict(&d)?
                .iter()
                .map(|row| {
                    if opts.contains(&"--exact") {
                        return Ok(iprob_train::rationals_value(row));
                    }
                    let p = row.iter().map(iprob::rat_f64).collect::<Vec<_>>();
                    if p.iter().any(|v| !v.is_finite()) {
                        return Err("nonfinite output, request --exact".into());
                    }
                    Ok(json!(p))
                })
                .collect::<Result<Vec<_>>>()?;
            let mut out = json!({"classes":m.classes(),"predictions":rows});
            if opts.contains(&"--diagnostics") {
                out["diagnostics"] = json!(diagnostics)
            }
            Ok(out)
        }
        ["explain", path, data, i] => {
            read(path)?.explain(&csv(data)?, i.parse().map_err(|_| "invalid row")?)
        }
        ["--help"] => Ok(json!({"usage":HELP})),
        _ => Err(HELP.into()),
    }
}
fn main() {
    match run(&std::env::args().skip(1).collect::<Vec<_>>()) {
        Ok(Value::String(text)) => println!("{text}"),
        Ok(v) => println!("{v}"),
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2)
        }
    }
}
