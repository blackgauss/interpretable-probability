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
const HELP:&str="iprob-tabular fit TRAIN.csv TARGET MODEL.json [--validation VAL.csv] [--regression] [--depth N] [--trees N] [--min-leaf N] [--prior N] [--max-cells N] [--tolerance DECIMAL] [--seed N]\niprob-tabular predict MODEL.json DATA.csv [--exact]\niprob-tabular explain MODEL.json DATA.csv ROW_INDEX\niprob-tabular describe MODEL.json DATA.csv ROW_INDEX\niprob-tabular inspect MODEL.json\niprob-tabular event MODEL.json DATA.csv ROW_INDEX CLASS\niprob-tabular simplify MODEL.json DEPTH OUTPUT.json\niprob-tabular value MODEL.json REFERENCE.csv FIELD\niprob-tabular split DATA.csv group|time|shuffle FIELD TRAIN_BLOCKS VALIDATION_BLOCKS SEED";
fn run(args: &[String]) -> Result<Value> {
    let a: Vec<_> = args.iter().map(String::as_str).collect();
    match a.as_slice() {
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
            let model =
                Fitted::fit_bounded(&csv(train)?, target, reg, validation.as_ref(), cfg, cells)?;
            save(&model, path)
        }
        ["simplify", path, depth, out] => save(
            &read(path)?.simplified(depth.parse().map_err(|_| "invalid depth")?)?,
            out,
        ),
        ["value", path, data, field] => {
            let m = read(path)?;
            let k = m.classes().len();
            let utility: Vec<_> = (0..k)
                .map(|i| (0..k).map(|j| iprob::rat_int((i == j) as i64)).collect())
                .collect();
            let gain = m.value_of_information(&csv(data)?, field, &utility)?;
            Ok(json!({"utility":"correct classification","gain":gain.to_string()}))
        }
        ["event", path, data, i, label] => {
            read(path)?.event_program(&csv(data)?, i.parse().map_err(|_| "invalid row")?, label)
        }
        ["describe", path, data, i] => Ok(Value::String(
            read(path)?.describe(&csv(data)?, i.parse().map_err(|_| "invalid row")?)?,
        )),
        ["inspect", path] => Ok(read(path)?.summary()),
        ["predict", path, data, opts @ ..] if opts.is_empty() || opts == ["--exact"] => {
            let m = read(path)?;
            let rows = m
                .predict(&csv(data)?)?
                .iter()
                .map(|row| {
                    if !opts.is_empty() {
                        return Ok(iprob_train::rationals_value(row));
                    }
                    let p = row.iter().map(iprob::rat_f64).collect::<Vec<_>>();
                    if p.iter().any(|v| !v.is_finite()) {
                        return Err("nonfinite output, request --exact".into());
                    }
                    Ok(json!(p))
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(json!({"classes":m.classes(),"predictions":rows}))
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
