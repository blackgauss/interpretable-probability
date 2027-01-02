//! Structural regression and release measurements. See docs/composition/scale-protocol.md.
use iprob::{rat_int, Arrow, Rational, Space};
use iprob_models::{Budget, Model, Query, Res};
use serde_json::json;
use std::{fs, hint::black_box, path::Path, time::Instant};

fn frac(n: usize, d: usize) -> Rational {
    Rational::new(n.into(), d.into())
}
fn vm_kib() -> Option<usize> {
    fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find_map(|l| {
            l.strip_prefix("VmHWM:")?
                .split_whitespace()
                .next()?
                .parse()
                .ok()
        })
}

fn channel(w: usize) -> Res<Arrow> {
    let x = Space::numbered("x", w)?;
    let y = Space::numbered("y", w)?;
    let rows = (0..w)
        .map(|i| {
            (0..w)
                .map(|j| frac(1 + if i == j { w } else { 0 }, 2 * w))
                .collect()
        })
        .collect::<Vec<_>>();
    Ok(Arrow::new(&x, &y, &rows)?)
}
fn point(w: usize) -> Res<Arrow> {
    let mut row = vec![rat_int(0); w];
    row[0] = rat_int(1);
    Ok(Arrow::state(&Space::numbered("x", w)?, &row)?)
}
fn manual(n: usize, w: usize) -> Res<Vec<Rational>> {
    let mut law = point(w)?;
    let ch = channel(w)?;
    let rename = Arrow::function(ch.target(), ch.source(), |i| i)?;
    for _ in 1..n {
        law = law.then(&ch)?.then(&rename)?;
    }
    Ok(law.at(0).to_vec())
}
fn recurrence(n: usize, w: usize) -> Vec<Rational> {
    let mut p = vec![rat_int(0); w];
    p[0] = rat_int(1);
    for _ in 1..n {
        for x in &mut p {
            *x = (&*x + frac(1, w)) / rat_int(2);
        }
    }
    p
}
fn chain(n: usize, w: usize, q: usize, unused: usize) -> Res<(Model, Query)> {
    let mut m = Model::new();
    m.add("source", &[], &point(w)?, "known input")?;
    let c = channel(w)?;
    let mut child = Model::new();
    child.input(c.source())?;
    child.add("y", &["x"], &c, "lazy refresh")?;
    child.expose("out", "y")?;
    let mut names = vec!["source".to_string()];
    for i in 1..n {
        let prefix = format!("s{i}");
        m.include(&prefix, &child, &[("x", &names[i - 1])])?;
        names.push(format!("{prefix}.y"));
    }
    for i in 0..unused {
        m.add(&format!("dead{i}"), &["source"], &c, "unused")?;
    }
    let query = Query::new(
        &names[n - q..]
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        &[],
    );
    Ok((m, query))
}
fn diamond(n: usize) -> Res<(Model, Query, Vec<Rational>)> {
    let mut m = Model::new();
    let c = channel(2)?;
    m.add("source", &[], &Arrow::uniform(c.source())?, "shared bit")?;
    let both = Arrow::function(&c.source().times(c.target()), c.target(), |i| {
        usize::from(i == 3)
    })?;
    let mut prev = "child0".to_string();
    let mut p = rat_int(1);
    let mut r = rat_int(1);
    for i in 0..n {
        let a = format!("child{i}");
        m.add(&a, &["source"], &c, "independent noise")?;
        p *= frac(1, 4);
        r *= frac(3, 4);
        if i > 0 {
            let b = format!("and{i}");
            m.add(&b, &[&prev, &a], &both, "conjunction")?;
            prev = b;
        }
    }
    let yes = (p + r) / rat_int(2);
    Ok((m, Query::new(&[&prev], &[]), vec![rat_int(1) - &yes, yes]))
}
fn experts(n: usize) -> Res<(Model, Query, Vec<Rational>)> {
    let choice = Space::numbered("choice", n)?;
    let mut m = Model::new();
    m.add(
        "choice",
        &[],
        &Arrow::uniform(&choice)?,
        "uniform alternatives",
    )?;
    let rows = (0..n)
        .map(|i| vec![frac(n - i, n + 1), frac(i + 1, n + 1)])
        .collect::<Vec<_>>();
    let ch = Arrow::new(&choice, &Space::numbered("y", 2)?, &rows)?;
    m.add("y", &["choice"], &ch, "expert laws")?;
    Ok((m, Query::new(&["y"], &[]), vec![frac(1, 2); 2]))
}
fn bounded_file(path: &Path, limit: u64) -> Res<Vec<u8>> {
    use std::io::Read;
    let mut data = vec![];
    fs::File::open(path)?
        .take(limit + 1)
        .read_to_end(&mut data)?;
    if data.len() as u64 > limit {
        return Err("oversized artifact".into());
    }
    Ok(data)
}

fn run(kind: &str, size: usize, dir: &Path) -> Res<()> {
    match (kind, size) {
        ("depth", 2..=129)
        | ("replay", 64)
        | ("width" | "alternatives", 2..=8)
        | ("outputs", 1..=16)
        | ("fan", 2..=16)
        | ("irrelevant", 0..=512)
        | ("wide", 16) => (),
        _ => return Err("unsupported scale argument".into()),
    }
    let b = Budget::default();
    let start = Instant::now();
    let (n, w, q, dead) = match kind {
        "depth" | "replay" => (size, 2, 1, 0),
        "width" => (16, size, 1, 0),
        "outputs" => (16, 2, size, 0),
        "irrelevant" => (16, 2, 1, size),
        "wide" => (16, 8, 16, 0),
        "fan" | "alternatives" => (0, 0, 1, 0),
        _ => return Err("unknown scale case".into()),
    };
    if kind == "replay" {
        let (expected, query) = chain(n, w, q, dead)?;
        let m = Model::load(&bounded_file(&dir.join("model.json"), 4 << 20)?)?;
        assert_eq!(expected.save()?, m.save()?);
        let proof = serde_json::from_slice(&bounded_file(&dir.join("proof.json"), 128 << 20)?)?;
        assert_eq!(m.verify(&query, b, &proof)?, recurrence(n, w));
        println!(
            "{}",
            json!({"case":kind,"size":size,"fresh_us":start.elapsed().as_micros(),"rss_kib":vm_kib()})
        );
        return Ok(());
    }
    let (model, query, reference) = match kind {
        "fan" => diamond(size)?,
        "alternatives" => experts(size)?,
        _ => {
            let (m, q) = chain(n, w, q, dead)?;
            (m, q, vec![])
        }
    };
    let build = start.elapsed().as_micros();
    let start = Instant::now();
    let bytes = model.save()?;
    let frozen = Model::load(&bytes)?;
    let freeze = start.elapsed().as_micros();
    let packet = frozen.packet()?;
    let nodes = packet["nodes"].as_array().unwrap();
    let local = nodes
        .iter()
        .map(|x| {
            x["rows"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| r.as_array().unwrap().len())
                .sum::<usize>()
        })
        .max()
        .unwrap();
    let start = Instant::now();
    let shape = frozen.estimate(&query, b);
    let pre = start.elapsed().as_micros();
    if kind == "wide" || n == 129 {
        let reason = frozen
            .compile(&query, b)
            .err()
            .ok_or("expected refusal")?
            .to_string();
        let forecast = shape.err().map(|e| e.to_string());
        if kind == "wide" {
            assert!(forecast
                .as_deref()
                .unwrap_or_default()
                .contains("output table limit"));
            assert!(reason.contains("output table limit"));
        }
        println!(
            "{}",
            json!({"case":kind,"size":size,"preflight":forecast,"refusal":reason,"rss_kib":vm_kib()})
        );
        return Ok(());
    }
    let shape = shape?;
    let start = Instant::now();
    let bound = frozen.compile(&query, b)?;
    let compile = start.elapsed().as_micros();
    let start = Instant::now();
    let (law, counts) = bound.run()?;
    let run = start.elapsed().as_micros();
    let start = Instant::now();
    for _ in 0..10 {
        assert_eq!(black_box(bound.run()?.0), law);
    }
    let ten = start.elapsed().as_micros();
    let start = Instant::now();
    assert_eq!(frozen.direct(&query, b)?, law);
    let direct = start.elapsed().as_micros();
    let mut arrow = None;
    if n > 0 && q == 1 {
        let start = Instant::now();
        let tmp = manual(n, w)?;
        arrow = Some(start.elapsed().as_micros());
        assert_eq!(tmp, law);
        assert_eq!(recurrence(n, w), law);
        assert_eq!(shape.live, n);
        assert_eq!(nodes.len(), n + dead);
        assert!(counts.largest_table <= (w * w) as u64);
    } else if n == 0 {
        assert_eq!(reference, law);
        if kind == "fan" {
            assert_eq!(shape.live, size * 2);
        }
    } else {
        assert_eq!(law.len(), 1 << q);
    }
    let start = Instant::now();
    let proof = bound.proof()?;
    let prove = start.elapsed().as_micros();
    let start = Instant::now();
    assert_eq!(frozen.verify(&query, b, &proof)?, law);
    let verify = start.elapsed().as_micros();
    let encoded = serde_json::to_vec(&proof)?;
    if kind == "depth" && size == 64 {
        fs::write(dir.join("model.json"), &bytes)?;
        fs::write(dir.join("proof.json"), &encoded)?;
    }
    println!(
        "{}",
        json!({"case":kind,"size":size,"us":{"build":build,"freeze":freeze,"estimate":pre,"compile":compile,"run":run,"ten":ten,"direct":direct,"arrow":arrow,"proof":prove,"verify":verify},"rss_kib":vm_kib(),"nodes":nodes.len(),"local":local,"shape":shape,"counts":counts,"bytes":[bytes.len(),serde_json::to_vec(&packet)?.len(),encoded.len()]})
    );
    Ok(())
}
fn main() -> Res<()> {
    let args = std::env::args().collect::<Vec<_>>();
    if args.len() != 4 {
        return Err("scale CASE SIZE OUTPUT_DIRECTORY".into());
    }
    run(&args[1], args[2].parse()?, Path::new(&args[3]))
}

#[test]
fn long_chain_and_shared_fan_out() -> Res<()> {
    let budget = Budget::default();
    let (m, query) = chain(64, 2, 1, 128)?;
    let shape = m.estimate(&query, budget)?;
    assert_eq!(shape.live, 64);
    let (law, counts) = m.compile(&query, budget)?.run()?;
    assert_eq!(law, recurrence(64, 2));
    assert!(counts.largest_table <= 4);
    let (m, q, reference) = diamond(8)?;
    assert_eq!(m.estimate(&q, budget)?.live, 16);
    assert_eq!(m.compile(&q, budget)?.run()?.0, reference);
    let (m, q) = chain(16, 8, 16, 0)?;
    assert!(m.estimate(&q, budget).is_err());
    Ok(())
}
