use iprob_clustering::{Cluster, Config, Evaluation};
use iprob_data::{number, Dataset};
use serde_json::{json, Value};
use std::{fs, io::Write};
type Result<T> = std::result::Result<T, String>;
const HELP:&str="iprob-clustering fit TABLE.csv [--evaluate POLICY [--raw] [--pilot] [--budget N] [--folds IDS.json]] [--weight NAME] [--k N] [--scales N] [--max-checks N] [--no-ridge] [--save MODEL] [--test TABLE.csv] [--details]
iprob-clustering inspect MODEL [--details] [--test TABLE.csv] [--row I] [--pair I J]
iprob-clustering inspect MODEL [--select NAME | --simplify NAME | --observe I J same|different RELIABILITY] [--save NEW_MODEL]";
fn csv(path: &str) -> Result<Dataset> {
    Dataset::from_csv(&fs::read_to_string(path).map_err(|e| e.to_string())?)
}
fn values(d: &Dataset, names: &[String]) -> Result<Vec<Vec<f64>>> {
    let cols = names
        .iter()
        .map(|n| d.column(n))
        .collect::<Result<Vec<_>>>()?;
    if cols.is_empty() || cols.len().saturating_mul(d.len()) > 20_000_000 {
        return Err("expected 1 to 20 million input cells".into());
    }
    (0..d.len())
        .map(|i| {
            cols.iter()
                .map(|&j| {
                    d.row(i)[j]
                        .parse()
                        .map_err(|_| format!("expected numeric {} at row {i}", d.names()[j]))
                })
                .collect()
        })
        .collect()
}
fn run() -> Result<Value> {
    let mut a = std::env::args().skip(1);
    let cmd = a.next().ok_or(HELP)?;
    if cmd == "--help" {
        return Ok(json!({"usage":HELP}));
    }
    let input = a.next().ok_or(HELP)?;
    let mut config = Config::default();
    let (mut save, mut weight, mut test, mut pair, mut row, mut select, mut observation) =
        (None, None, None, None, None, None, None);
    let mut opt = Evaluation::default();
    let mut evaluate = false;
    let mut extra = false;
    let mut details = false;
    let mut configuring = false;
    while let Some(k) = a.next() {
        let mut next = || {
            a.next()
                .ok_or_else(|| format!("expected argument after {k}"))
        };
        let parse = |s: String| {
            s.parse::<usize>()
                .map_err(|_| format!("expected index or size after {k}"))
        };
        configuring |= matches!(
            k.as_str(),
            "--weight" | "--k" | "--scales" | "--no-ridge" | "--max-checks"
        );
        extra |= matches!(k.as_str(), "--pilot" | "--raw" | "--folds" | "--budget");
        match k.as_str() {
            "--evaluate" => {
                evaluate = true;
                opt.policy = next()?
            }
            "--pilot" => opt.pilot = true,
            "--raw" => opt.raw = true,
            "--budget" => opt.budget = parse(next()?)?,
            "--folds" => {
                opt.folds = serde_json::from_slice(&fs::read(next()?).map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?
            }
            "--details" => details = true,
            "--test" => test = Some(next()?),
            "--save" => save = Some(next()?),
            "--weight" => weight = Some(next()?),
            "--no-ridge" => config.ridge = false,
            "--k" => config.k = parse(next()?)?,
            "--scales" => config.scales = parse(next()?)?,
            "--max-checks" => config.max_checks = parse(next()?)?,
            "--row" => row = Some(parse(next()?)?),
            "--pair" => pair = Some((parse(next()?)?, parse(next()?)?)),
            "--select" | "--simplify" => select = Some((k == "--simplify", next()?)),
            "--observe" => {
                observation = Some((
                    parse(next()?)?,
                    parse(next()?)?,
                    match next()?.as_str() {
                        "same" => true,
                        "different" => false,
                        _ => return Err("expected same or different".into()),
                    },
                    number(&next()?)?,
                ))
            }
            _ => return Err(format!("unexpected option {k}")),
        }
    }
    if extra && !evaluate || evaluate && cmd != "fit" {
        return Err("use evaluation options with fit --evaluate POLICY".into());
    }
    let (mut m, names) = match cmd.as_str() {
        "fit" => {
            let d = csv(&input)?;
            let names = d
                .names()
                .iter()
                .filter(|n| Some(*n) != weight.as_ref())
                .cloned()
                .collect::<Vec<_>>();
            let w = weight
                .map(|name| {
                    d.view(&(0..d.len()).collect::<Vec<_>>())?
                        .weights(Some(&name))
                })
                .transpose()?;
            let x = values(&d, &names)?;
            (
                if evaluate {
                    Cluster::fit_evaluated(x, w, config, opt)?
                } else {
                    Cluster::fit(x, w, config)?
                },
                names,
            )
        }
        "inspect" if !configuring => {
            let v: Value = serde_json::from_slice(&fs::read(input).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
            let names: Vec<String> =
                serde_json::from_value(v["features"].clone()).map_err(|e| e.to_string())?;
            if names.is_empty()
                || names.iter().any(String::is_empty)
                || names
                    .iter()
                    .collect::<std::collections::BTreeSet<_>>()
                    .len()
                    != names.len()
                || v["model"]["points"][0].as_array().map(Vec::len) != Some(names.len())
            {
                return Err("invalid saved feature names".into());
            }
            (Cluster::load(v["model"].to_string().as_bytes())?, names)
        }
        _ => return Err(HELP.into()),
    };
    if let Some((i, j, s, p)) = observation {
        m.observe_pair(i, j, s, p)?
    }
    if let Some((simple, name)) = select {
        if simple {
            m.simplify(&name)?
        } else {
            m.select(&name)?
        }
    }
    let query = test
        .map(|path| values(&csv(&path)?, &names))
        .transpose()?
        .unwrap_or_default();
    let idx = if query.is_empty() {
        vec![]
    } else {
        m.route(&query)?
    };
    let pred: Vec<_> = idx.iter().map(|(i, _)| m.assignments()[*i]).collect();
    let mut out = m.summary();
    if let Some(report) = m.report() {
        out["evaluation"] = report.clone();
        if !query.is_empty() {
            for c in m.candidates() {
                out["candidate_predictions"][&c.name] =
                    json!(idx.iter().map(|(i, _)| c.labels[*i]).collect::<Vec<_>>());
            }
        }
    }
    out["features"] = json!(names);
    out["assignments"] = json!(m.assignments());
    out["candidates"] = json!(m.candidates());
    out["predictions"] = json!(pred);
    out["edges"] = json!(m.geometry().edges.len());
    out["checks"] = json!(m.geometry().checks);
    if let Some(i) = row {
        out["observation"] = m.explain(i)?
    }
    if let Some((i, j)) = pair {
        out["pair"] = m.explain_pair(i, j)?
    }
    if details {
        out["geometry"] = json!(m.geometry());
        out["families"] = json!(m.families());
        out["minimum"] = json!(m.minimum());
    }
    if let Some(file) = save {
        let model: Value = serde_json::from_slice(&m.save()?).map_err(|e| e.to_string())?;
        let bytes = serde_json::to_vec(&json!({"features":names,"model":model}))
            .map_err(|e| e.to_string())?;
        fs::File::create_new(file)
            .and_then(|mut f| f.write_all(&bytes))
            .map_err(|e| e.to_string())?;
    }
    Ok(out)
}
fn main() {
    match run() {
        Ok(v) => println!("{v}"),
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2)
        }
    }
}
