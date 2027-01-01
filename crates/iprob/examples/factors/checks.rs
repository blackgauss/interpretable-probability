// Evaluation only, after freezing the selected graph.
use super::*;
pub(super) fn oracle(dir: &str, seed: u64) {
    let load = |file: &str| {
        serde_json::from_slice::<Value>(&fs::read(format!("{dir}/{file}.json")).unwrap()).unwrap()
    };
    let selected = load("model");
    let truth = load("truth");
    let tr = read(&format!("{dir}/train.txt")).unwrap().rows;
    let te = read(&format!("{dir}/test.txt")).unwrap().rows;
    let d = tr[0].len();
    let eval = |m: Spec| {
        [seed, seed + 100, seed + 200]
            .map(|z| -mean(&m.clone().fit(&tr, z).unwrap().logs(&te)) / d as f64)
    };
    let fixed = eval(
        proposals(&tr, seed)
            .into_iter()
            .find(|m| m.label == selected["selected"])
            .unwrap(),
    );
    let o = if truth.get("original_fields").is_some() {
        None
    } else {
        let mut s = plain("oracle", d);
        s.groups = serde_json::from_value(truth["groups"].clone()).unwrap();
        s.edges = serde_json::from_value(truth["edges"].clone()).unwrap();
        s.k = truth["k"][0].as_u64().unwrap_or(2) as usize;
        assert!(
            s.groups.len() <= 64
                && (2..=4).contains(&s.k)
                && s.edges.iter().all(|&(a, b)| a < b && b < s.groups.len())
                && s.edges.iter().map(|e| e.1).collect::<BTreeSet<_>>().len() == s.edges.len()
        );
        for (h, g) in s.groups.iter().enumerate() {
            for &i in g {
                s.parents[i] = vec![h];
            }
        }
        for i in truth["shared"].as_array().unwrap() {
            s.parents[i.as_u64().unwrap() as usize] = vec![0, 1];
        }
        let mut xor: Vec<usize> = serde_json::from_value(truth["xor"].clone()).unwrap();
        if !xor.is_empty() {
            assert_eq!(xor.len(), 3);
            xor.sort();
            s.parents[xor[2]] = xor[..2].to_vec();
        }
        Some(eval(s))
    };
    output(
        dir,
        "diagnostic",
        &json!({"oracle":o,"fixed_structure":fixed}),
    );
}
#[cfg(test)]
mod tests {
    use super::*;
    use iprob::{rat_int, HiddenClass, Space};
    #[test]
    fn counted() {
        let x = Space::numbered("x0", 2).unwrap();
        let y = Space::numbered("x1", 2).unwrap();
        let h = Space::numbered("h", 2).unwrap();
        let c = HiddenClass::mixture(&h, &[x.clone(), y.clone()]).unwrap();
        let rows = vec![vec![0, 0], vec![1, 1], vec![0, 0], vec![1, 0], vec![0, 1]];
        let counts = iprob::Counts::drawn(&x.times(&y), &[2, 1, 1, 1]).unwrap();
        let a = c
            .learn_counts(&counts, &(rat_int(1) / rat_int(2)), 2, 77)
            .unwrap();
        let (b, _, _, drift) = c.learn_smoothed(&rows, 2, 77, 2000).unwrap();
        assert!(a == b && drift < 0.000002);
        assert!(c.learn_smoothed(&rows, 2, 77, 0).is_err());
        assert!(c.learn_smoothed(&[vec![2, 0]], 1, 77, 2).is_err());
    }
    #[test]
    fn flips() {
        let rows: Rows = (0..4)
            .map(|i| vec![i % 2, i % 2, i % 2, i / 2, i / 2, i / 2])
            .collect();
        let mut other = rows.clone();
        for row in &mut other {
            row[0] ^= 1;
        }
        assert_eq!(
            group(&moments(&rows).0, true),
            group(&moments(&other).0, true)
        );
    }
    #[test]
    fn refuses() {
        let path = format!("/tmp/factors-test-{}", std::process::id());
        for s in ["1 0 1 ?".to_owned(), format!("1 {}", "0 ".repeat(129))] {
            fs::write(&path, s).unwrap();
            assert!(read(&path).is_err());
        }
        fs::remove_file(path).unwrap();
    }
}
