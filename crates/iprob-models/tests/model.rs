use iprob::{Arrow, Space};
use iprob_models::{Budget, Model, Query, Res};
use serde_json::{json, Value};

fn pass() -> Res<Model> {
    let s = Space::numbered("in", 2)?;
    let mut m = Model::new();
    m.input(&s)?;
    m.add("copy", &["in"], &Arrow::identity(&s)?, "identity")?;
    m.expose("start", "in")?;
    m.expose("end", "copy")?;
    Ok(m)
}

#[test]
fn nested_alias_binding_is_transactional() -> Res<()> {
    let mut m = Model::new();
    m.input(&Space::numbered("x", 2)?)?;
    m.input(&Space::new("reversed", &["1", "0"])?)?;
    let child = pass()?;
    m.expose("occupied.start", "x")?;
    let before = m.save()?;
    for (prefix, bind) in [
        ("occupied", vec![("in", "x")]),
        ("valid", vec![("in", "reversed")]),
        ("valid", vec![("in", "x"), ("in", "x")]),
        ("valid", vec![]),
        ("valid", vec![("copy", "x")]),
        ("bad..name", vec![("in", "x")]),
    ] {
        assert!(m.include(prefix, &child, &bind).is_err());
        assert_eq!(before, m.save()?);
    }
    m.include("valid", &child, &[("in", "x")])?;
    let m = Model::load(&m.save()?)?;
    assert_eq!(m.output("valid.start")?, "x");
    assert_eq!(m.output("valid.end")?, "valid.copy");
    assert!(m.packet().is_err());
    assert!(m.bind(&[("x", "2")]).is_err());
    assert!(m.bind(&[("x", "1"), ("x", "0")]).is_err());
    Ok(())
}

#[test]
fn strict_loading_and_proof_identity() -> Res<()> {
    let m = pass()?.bind(&[("in", "1")])?;
    let bytes = m.save()?;
    assert_eq!(bytes, Model::load(&bytes)?.save()?);
    for (ptr, bad) in [
        ("/format", json!("v2")),
        ("/nodes/0/labels", json!(["1", "0"])),
        ("/nodes/0/labels", json!(["0", "0"])),
        ("/nodes/1/labels", json!(["", "1"])),
        ("/nodes/1/parents/0", json!("copy")),
        ("/nodes/1/rows/0/0", json!("2/2")),
        ("/nodes/1/rows/0/0", json!("1/0")),
        ("/nodes/1/rows/0/0", json!("2")),
        ("/nodes/1/rows/0/0", json!("9".repeat(321))),
        ("/outputs/0/1", json!("missing")),
    ] {
        let mut d: Value = serde_json::from_slice(&bytes)?;
        *d.pointer_mut(ptr).unwrap() = bad;
        assert!(Model::load(&serde_json::to_vec(&d)?).is_err(), "{ptr}");
    }
    let q = Query::new(&["copy"], &[]);
    let b = Budget::default();
    let proof = m.compile(&q, b)?.proof()?;
    for ptr in ["/nodes/1/labels/0", "/nodes/1/provenance", "/outputs/0/0"] {
        let mut d: Value = serde_json::from_slice(&bytes)?;
        *d.pointer_mut(ptr).unwrap() = json!("changed");
        let changed = Model::load(&serde_json::to_vec(&d)?)?;
        assert!(changed.verify(&q, b, &proof).is_err(), "{ptr}");
    }
    Ok(())
}

#[test]
fn cumulative_budget_and_checked_factor() -> Res<()> {
    let mut m = Model::new();
    let s = Space::numbered("x", 2)?;
    assert_eq!(s.component(0)?, s);
    assert!(s.component(1).is_err());
    let a = Arrow::state(&s, &[iprob::rat_int(1), iprob::rat_int(0)])?;
    let long = "q".repeat(4096);
    for i in 0..1536 {
        if m.add(&format!("n{i}"), &[], &a, &long).is_err() {
            assert!((900..1100).contains(&i));
            assert!(m.space(&format!("n{i}")).is_err());
            assert!(serde_json::to_vec(&m.packet()?)?.len() <= 4 << 20);
            return Ok(());
        }
    }
    panic!("expected 4 MiB cap")
}
