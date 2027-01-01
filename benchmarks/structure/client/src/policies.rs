use super::*;
use iprob_compiler::{compile, verify_query};
use iprob_structure::{proposals, refs, xname, Rows};
pub fn run(root: &str) -> R<()> {
    for case in ["har", "overlap", "tree", "parity", "noise"] {
        for seed in 1..=3 {
            let dir = format!("{root}/{case}{seed}");
            let tr = read(Path::new(&dir), "train")?;
            let val = read(Path::new(&dir), "val")?;
            let bank = proposals(tr.rows(), seed);
            let mut choices = vec![];
            let mut session = search::Session::new(&tr, &val, seed)?;
            for (name, q, cap) in [
                ("open", vec![0, 1], None),
                ("local4", vec![0, 1], None),
                ("pair", vec![0, 1], Some(40)),
                ("broad", vec![0, 1, 2, 3], Some(40)),
                ("broad128", vec![0, 1, 2, 3], Some(128)),
            ] {
                let models: Vec<_> = bank
                    .iter()
                    .filter(|s| {
                        name != "local4" || (s.k == 2 && s.parents.iter().all(|p| p.len() <= 1))
                    })
                    .cloned()
                    .collect();
                let budget = cap.map(|operations| Budget {
                    entries: 16,
                    operations,
                });
                let now = std::time::Instant::now();
                let (fit, mut trace) =
                    search::discover_for(&tr, &val, models.clone(), seed, &q, budget)?;
                let cold = now.elapsed().as_micros();
                let now = std::time::Instant::now();
                let (slot, cached) = session.compare(models, &q, budget)?;
                trace["reuse_us"] = json!(now.elapsed().as_micros());
                trace["cold_us"] = json!(cold);
                trace["hits"] = json!(cached["trials"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter(|v| v["reused"] == true)
                    .count());
                assert_eq!(cached["decision"], trace["decision"]);
                assert_eq!(session.fitted(slot).unwrap().packet(), fit.packet());
                let labels: Vec<_> = q.iter().copied().map(xname).collect();
                let names = refs(&labels);
                let m = fit.packet();
                let checked = (|| -> R<()> {
                    let b = budget.unwrap_or_default();
                    let p = compile(&m, &names, b)?.proof()?;
                    verify_query(&m, &names, b, &p)?;
                    Ok(())
                })();
                choices.push((name, fit, trace, checked.err().map(|x| x.to_string())));
            }
            let te = read(Path::new(&dir), "test")?;
            tr.disjoint(&te)?;
            val.disjoint(&te)?;
            for (method, fit, trace, refused) in choices {
                println!(
                    "{}",
                    json!({"case":case,"seed":seed,"policy":method,"winner":fit.spec.label,"nll":-mean(&fit.predict_logs(&te)?)/te.rows()[0].len() as f64,"trace":trace,"execution_refusal":refused})
                );
            }
        }
    }
    for patterns in [2, 32, 1024] {
        let rows: Rows = (0..patterns)
            .map(|i| (0..16).map(|b| (i >> (b % 10)) & 1).collect())
            .collect();
        let weights = (0..patterns)
            .map(|i| 1000000 / patterns + usize::from(i < 1000000 % patterns))
            .map(|w| w as u64)
            .collect();
        let t = std::time::Instant::now();
        let mut e = Evidence::new(rows, (0..patterns).collect(), weights, 32)?;
        let (bank, _) = search::screen(&e);
        let fit = bank[2]
            .clone()
            .fit_weighted(e.rows(), e.weights(), 17, None)?;
        let w = e.witness(&[0, 1, 2])?;
        assert_eq!(w.mass, 1000000);
        println!(
            "{}",
            json!({"patterns":patterns,"mass":w.mass,"rounds":fit.rounds,"ms":t.elapsed().as_secs_f64()*1000.})
        );
    }
    Ok(())
}
