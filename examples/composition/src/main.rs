use iprob::{rat_int as r, Arrow, Counts, Space};
use iprob_models::{Budget, Model, Query, Res};
use std::{env, fs, io::Read, path::PathBuf};
fn sensor_pair() -> Res<Model> {
    let h = Space::new("source", &["off", "on"])?;
    let lamp = Space::new("lamp", &["dark", "lit"])?;
    let counts = Counts::new(&h, &lamp, &[vec![8, 2], vec![2, 8]])?;
    let mut sensor = Model::new();
    sensor.input(&h)?;
    sensor.add(
        "lamp",
        &["source"],
        &counts.frequencies()?,
        "counts [8,2] [2,8], row frequencies",
    )?;
    sensor.expose("reading", "lamp")?;
    let mut stage = Model::new();
    stage.input(&h)?;
    stage.include("sensor", &sensor, &[("source", "source")])?;
    let reading = stage.output("sensor.reading")?.to_owned();
    stage.add(
        "report",
        &[&reading],
        &Arrow::function(&lamp, &Space::numbered("signal", 2)?, |i| i)?,
        "light becomes 1",
    )?;
    stage.expose("message", "report")?;
    let mut m = Model::new();
    m.add("truth", &[], &Arrow::uniform(&h)?, "supplied fair prior")?;
    for side in ["left", "right"] {
        m.include(side, &stage, &[("source", "truth")])?
    }
    m.add("spare", &[], &Arrow::uniform(&lamp)?, "unused control")?;
    Ok(m)
}
fn read(path: &std::path::Path, cap: u64) -> Res<Vec<u8>> {
    let mut bytes = vec![];
    fs::File::open(path)?
        .take(cap + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > cap {
        return Err("oversized record".into());
    }
    Ok(bytes)
}
fn main() -> Res<()> {
    let args = env::args().collect::<Vec<_>>();
    if args.len() != 3 {
        return Err("expected write|verify DIRECTORY".into());
    }
    let dir = PathBuf::from(&args[2]);
    let model = dir.join("model.json");
    let proof = dir.join("proof.json");
    let m = sensor_pair()?;
    let b = Budget::default();
    let q = Query::new(
        &["truth"],
        &[
            (m.output("left.message")?, "1"),
            (m.output("right.message")?, "1"),
        ],
    );
    match args[1].as_str() {
        "write" => {
            fs::create_dir_all(&dir)?;
            fs::write(&model, m.save()?)?;
            let frozen = Model::load(&read(&model, 4 << 20)?)?;
            let scope = frozen.inspect(&q, b)?;
            for part in &scope {
                let status = if part.relevant { "active" } else { "pruned" };
                println!(
                    "{status} {} {:?} <- {:?} ({})",
                    part.name, part.labels, part.parents, part.provenance
                );
            }
            assert_eq!(
                scope
                    .iter()
                    .filter(|x| !x.relevant)
                    .map(|x| x.name)
                    .collect::<Vec<_>>(),
                ["spare"]
            );
            let prior = frozen.direct(&Query::new(&["truth"], &[]), b)?;
            let mut odds = &prior[1] / &prior[0];
            println!(
                "truth on/off prior odds {odds}. Two independent lamp errors conditional on truth."
            );
            let mut prefix = vec![];
            for node in ["left.report", "right.report"] {
                let mut likelihood = vec![];
                for state in ["off", "on"] {
                    let mut evidence = prefix.clone();
                    evidence.push(("truth", state));
                    likelihood.push(frozen.direct(&Query::new(&[node], &evidence), b)?[1].clone());
                }
                if likelihood[0] == r(0) {
                    return Err("zero alternative likelihood, odds undefined".into());
                }
                let factor = &likelihood[1] / &likelihood[0];
                odds *= &factor;
                println!(
                    "sensor.lamp -> {node} given earlier reports. on {} off {} factor {factor}",
                    likelihood[1], likelihood[0]
                );
                prefix.push((node, "1"));
            }
            let selected = frozen.compile(&q, b)?;
            let answer = selected.run()?.0;
            assert_eq!(answer[1], &odds / (r(1) + &odds));
            assert_eq!(answer, frozen.direct(&q, b)?);
            println!(
                "on {} vs off {}. {} active mechanisms.",
                answer[1],
                answer[0],
                frozen.estimate(&q, b)?.live
            );
            fs::write(proof, serde_json::to_vec(&selected.proof()?)?)?;
            let refusal = frozen
                .compile(&q, Budget { entries: 4, ..b })
                .err()
                .ok_or("accepted oversized result")?;
            println!("Four-entry limit refused {refusal}");
        }
        "verify" => {
            assert_eq!(read(&model, 4 << 20)?, m.save()?);
            let law = m.verify(&q, b, &serde_json::from_slice(&read(&proof, 128 << 20)?)?)?;
            assert_eq!(law[1], r(16) / r(17));
            println!("Independent replay gave {}", law[1]);
        }
        _ => return Err("expected write or verify".into()),
    }
    Ok(())
}
