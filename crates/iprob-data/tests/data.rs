use iprob::rat_int as r;
use iprob_data::{number, Dataset, Encoder, Order};
#[test]
fn schema_is_trained_then_replayed() {
    let d = Dataset::from_csv("x,z,y\r\n1,\"a,b\",1\r\n,b,0\r\n-3.9e-05,heldout,1").unwrap();
    let enc = Encoder::fit(&d, &[0, 1], &d.names()[..2]).unwrap();
    assert!(enc.uses("z") && !enc.uses("y"));
    assert_eq!(enc.names(), &["x", "x [missing]", "z=a,b", "z=b"]);
    let values = enc.transform(&d, &[2, 1]).unwrap();
    assert_eq!(values[0], vec![r(-39) / r(1000000), r(0), r(0), r(0)]);
    assert_eq!(values[1], vec![r(0), r(1), r(0), r(1)]);
    assert!(Encoder::fit(&d, &[0], &d.names()[..1])
        .unwrap()
        .transform(&d, &[1])
        .is_err());
    let mut wire = serde_json::to_value(enc).unwrap();
    wire["names"][0] = "wrong".into();
    assert!(serde_json::from_value::<Encoder>(wire)
        .unwrap()
        .validate()
        .is_err());
}
#[test]
fn splits_and_weighted_views() {
    let d = Dataset::from_csv("group,t,x,w\na,3,1/3,3\nb,2,1,1\na,1,2,2\nc,3.0,1,1").unwrap();
    let time = d.split(Order::Time("t"), 1, 1).unwrap();
    assert_eq!(time.train, [2]);
    assert_eq!(time.validation, [1]);
    assert_eq!(time.test, [0, 3]);
    let groups = d
        .split(
            Order::Group {
                column: "group",
                seed: 6,
            },
            1,
            1,
        )
        .unwrap();
    for ids in [&groups.train, &groups.validation, &groups.test] {
        assert_eq!(ids.contains(&0), ids.contains(&2))
    }
    let rows = d.view(&time.test).unwrap();
    let x = rows.quantity("x").unwrap();
    let mu = rows.measure(Some("w")).unwrap();
    assert_eq!(mu.expectation(x.values()), r(1) / r(2));
    assert_eq!(
        rows.counts("group", "x", 4).unwrap().rows(),
        [vec![1, 0], vec![0, 1]]
    );
    assert!(rows.counts("group", "x", 3).is_err());
}
#[test]
fn malformed() {
    for bad in ["", "1/0", "NaN", "e10", "1.2.3", "1e999999"] {
        assert!(number(bad).is_err(), "{bad}")
    }
    assert!(Dataset::from_csv("x,x\n1,2").is_err());
    assert!(Dataset::from_csv("x,y\n1").is_err());
}
