use iprob::{rat_int as r, Arrow, Space};
use iprob_compiler::Cache;
use iprob_models::{Budget, Model, Query, Res};
use serde_json::{json, Value};

fn alternatives() -> Res<Model> {
    let s = Space::numbered("choice", 2)?;
    let mut m = Model::new();
    for n in ["gate", "fresh"] {
        m.add(
            n,
            &[],
            &Arrow::state(&s, &[r(2) / r(3), r(1) / r(3)])?,
            "fixed mixture",
        )?;
    }
    for (n, k) in [("a", 1), ("b", 4)] {
        m.add(
            n,
            &[],
            &Arrow::state(&s, &[r(5 - k) / r(5), r(k) / r(5)])?,
            "expert",
        )?;
    }
    m.switch("y", "gate", "a", "b")?;
    m.expose("prediction", "y")?;
    Ok(m)
}
#[test]
fn proof_and_cache_keys() -> Res<()> {
    let m = alternatives()?;
    let b = Budget::default();
    let q = Query::new(&["gate"], &[("y", "1")]);
    let other = Query::new(&["gate"], &[("y", "0")]);
    let mut c = Cache::default();
    let (a, _) = m.run_cached(&q, b, &mut c)?;
    assert_eq!(a[1], r(2) / r(3));
    assert_ne!(a, m.run_cached(&other, b, &mut c)?.0);
    assert_eq!((c.shape_hits, c.plan_hits), (1, 1));
    let proof = m.compile(&q, b)?.proof()?;
    assert_eq!(m.verify(&q, b, &proof)?, a);
    assert!(m.verify(&other, b, &proof).is_err());
    let policy = Budget {
        operations: 499999,
        ..b
    };
    assert!(m.verify(&q, policy, &proof).is_err());
    m.run_cached(&q, policy, &mut c)?;
    assert_eq!((c.shape_hits, c.plan_hits), (1, 1));
    for (ptr, value) in [
        ("/nodes/1/provenance", json!("changed inactive source")),
        ("/nodes/0/rows/0", json!(["1/2", "1/2"])),
        ("/nodes/2/rows/0", json!(["1", "0"])),
        ("/nodes/4/parents/0", json!("fresh")),
        ("/nodes/4/labels", json!(["1", "0"])),
        ("/outputs/0/1", json!("a")),
    ] {
        let mut file: Value = serde_json::from_slice(&m.save()?)?;
        *file.pointer_mut(ptr).unwrap() = value;
        let changed = Model::load(&serde_json::to_vec(&file)?)?;
        assert!(changed.verify(&q, b, &proof).is_err(), "{ptr}");
        let mut cache = Cache::default();
        m.run_cached(&q, b, &mut cache)?;
        changed.run_cached(&q, b, &mut cache)?;
        assert_eq!(cache.plan_hits, 0);
        assert_eq!(cache.shape_hits, usize::from(!ptr.contains("parents")));
    }
    for ptr in [
        "/selection/exact/0",
        "/selection/query/evidence/0/1",
        "/answers/0",
        "/proof/plan/body",
        "/proof/answer",
    ] {
        let mut fake = proof.clone();
        *fake.pointer_mut(ptr).unwrap() = Value::Null;
        assert!(m.verify(&q, b, &fake).is_err(), "{ptr}");
    }
    let changed = Query::new(&["fresh"], &[("y", "1")]);
    assert!(m.verify(&changed, b, &proof).is_err());
    m.run_cached(&changed, policy, &mut c)?;
    assert_eq!(c.plan_hits, 1);
    Ok(())
}

#[test]
fn rebinding_an_argument_changes_the_program() -> Res<()> {
    let x = Space::numbered("x", 2)?;
    let mut m = Model::new();
    m.input(&x)?;
    m.add("read", &["x"], &Arrow::identity(&x)?, "copy")?;
    let q = Query::new(&["read"], &[]);
    let b = Budget::default();
    let mut cache = Cache::default();
    let off = m.bind(&[("x", "0")])?;
    let on = m.bind(&[("x", "1")])?;
    assert_ne!(
        off.run_cached(&q, b, &mut cache)?.0,
        on.run_cached(&q, b, &mut cache)?.0
    );
    assert_eq!((cache.shape_hits, cache.plan_hits), (1, 0));
    assert!(on.verify(&q, b, &off.compile(&q, b)?.proof()?).is_err());
    let scope = on.inspect(&q, b)?;
    assert_eq!(scope[1].parents, ["x"]);
    assert!(scope.iter().all(|x| x.relevant));
    Ok(())
}
