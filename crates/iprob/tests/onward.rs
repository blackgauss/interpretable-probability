use iprob::{rat_f64, rat_int as r, rat_rounded, Gauss};
#[test]
fn append_is_exact_wiring() {
    let law = Gauss::state(
        &["a", "b"],
        &[r(3), r(5)],
        &[vec![r(2), r(1)], vec![r(1), r(4)]],
    )
    .unwrap();
    let f = Gauss::new(
        &["b", "a", "b"],
        &["sum"],
        &[vec![r(1), r(2), r(1)]],
        &[r(7)],
        &[vec![r(3)]],
    )
    .unwrap();
    let wires = Gauss::wires(&["a", "b"], &[0, 1, 1, 0, 1]).unwrap();
    let pair = Gauss::identity(&["a", "b"]).unwrap().beside(&f).unwrap();
    assert_eq!(
        law.onward(&f).unwrap(),
        law.then(&wires).unwrap().then(&pair).unwrap()
    );
    assert!(law.renamed(&[], &["x"]).is_err());
    assert!(law.renamed(&[], &["b", "b"]).unwrap().onward(&f).is_err());
    assert!(law.renamed(&[], &["x", "y"]).unwrap().onward(&f).is_err());
    assert_eq!(
        law.onward(&Gauss::identity(&["a", "b"]).unwrap()).unwrap(),
        law.then(&Gauss::copy(&["a", "b"]).unwrap()).unwrap()
    );
}
#[test]
fn rounding() {
    assert_eq!(rat_rounded(0.1, 9), Some(r(1) / r(10)));
    assert_eq!(rat_f64(&rat_rounded(-0.125, 2).unwrap()), -0.13);
    assert!(rat_rounded(f64::NAN, 2).is_none());
    assert!(rat_rounded(1., 4097).is_none());
}
