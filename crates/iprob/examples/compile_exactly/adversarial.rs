//! Proofs with something wrong. The checker must not accept any of them, and must say why.
//!
//! Three proofs here were written by hand, with numbers that a short script counted up case by
//! case. So the checker is tried on every kind of plan without any help from the planner. Each
//! attack changes one of them, or one that the planner made, and says what the checker has to
//! object to. A proof that is turned down for another reason is a mistake too.
//!
//! The tests also change every single part of these proofs, and make up plans at random with
//! steps that fit them. Whatever the checker lets through must have the right answer.

use crate::expr::{bit, Expr};
use crate::plan::{prove, refuse, Code, Limits, Model, Outcome, Question, Rules};
use crate::verify::{replay, Verdict};
use iprob::Rational;
use serde::Deserialize;
use serde_json::{json, Value};

/// A proof that is wrong, and what is wrong with it.
pub struct Attack {
    pub name: &'static str,
    pub proof: Value,
    /// Words that must be in the reason of the checker.
    pub because: &'static str,
}

/// One coin `c` with two noisy copies `u` and `v`, and a coin `d` that nobody needs.
const SHARED: &str = r#"{"format":"compile_exactly/1",
"model":{"finite":{"then":[{"beside":[{"table":{"from":[],"to":[{"name":"c","labels":["0","1"]}],"rows":[["1/3","2/3"]]}},{"table":{"from":[],"to":[{"name":"d","labels":["0","1"]}],"rows":[["1/7","6/7"]]}}]},{"pick":{"from":[{"name":"c","labels":["0","1"]},{"name":"d","labels":["0","1"]}],"to":[["l","c"],["r","c"]]}},{"beside":[{"table":{"from":[{"name":"l","labels":["0","1"]}],"to":[{"name":"u","labels":["0","1"]}],"rows":[["3/4","1/4"],["1/5","4/5"]]}},{"table":{"from":[{"name":"r","labels":["0","1"]}],"to":[{"name":"v","labels":["0","1"]}],"rows":[["3/4","1/4"],["1/5","4/5"]]}}]}]}},
"question":{"outputs":["u","v"],"domain":"all"},
"plan":{"question":{"outputs":["u","v"],"domain":"all"},"rules":["drop_unused","sum_early","square","slice_outputs","drop_dead","keep_linear","fuse"],"declined":[],"observed":null,
"steps":[{"rule":"drop_unused","within":[],"nodes":[1],"wires":[1],"units":[],"premises":[{"normalized":{"node":1}},{"unused":{"wire":1}}],"saves":null},
{"rule":"sum_early","within":[],"nodes":[],"wires":[0],"units":[],"premises":[{"last_use":{"wire":0,"tables":[0,1,2]}}],"saves":null}],
"body":{"finite":{"make":[{"node":{"node":0,"over":[0]}},{"node":{"node":2,"over":[0,2]}},{"node":{"node":3,"over":[0,3]}},{"combine":{"tables":[0,1,2],"sum":[0],"over":[2,3]}},{"combine":{"tables":[3],"sum":[],"over":[2,3]}}],"inputs":[],"outputs":[["u",2],["v",3]]}},
"estimate":{"model_entries":"12","nodes":"3","largest_table":"4","peak_entries":"8","additions":"4","multiplications":"16","compositions":"0","bits":"13"},
"no_rules":{"model_entries":"12","nodes":"4","largest_table":"4","peak_entries":"4","additions":"12","multiplications":"48","compositions":"0","bits":"17"}},
"answer":{"table":{"inputs":[],"outputs":[{"name":"u","labels":["0","1"]},{"name":"v","labels":["0","1"]}],"rows":[["257/1200","203/1200","203/1200","179/400"]]}}}"#;

/// A coin, and then 16 equal steps by squaring.
const STEPS: &str = r#"{"format":"compile_exactly/1",
"model":{"finite":{"then":[{"table":{"from":[],"to":[{"name":"s","labels":["0","1"]}],"rows":[["1/3","2/3"]]}},{"repeat":{"times":16,"body":{"table":{"from":[{"name":"s","labels":["0","1"]}],"to":[{"name":"s","labels":["0","1"]}],"rows":[["3/4","1/4"],["1/7","6/7"]]}}}}]}},
"question":{"outputs":["s"],"domain":"all"},
"plan":{"question":{"outputs":["s"],"domain":"all"},"rules":["drop_unused","sum_early","square","slice_outputs","drop_dead","keep_linear","fuse"],"declined":[],"observed":null,
"steps":[{"rule":"sum_early","within":[],"nodes":[],"wires":[0],"units":[],"premises":[{"last_use":{"wire":0,"tables":[0]}}],"saves":null},
{"rule":"square","within":[],"nodes":[1],"wires":[],"units":[],"premises":[{"same_every_time":{"node":1,"times":16}}],"saves":"28"}],
"body":{"finite":{"make":[{"node":{"node":0,"over":[0]}},{"repeat":{"node":1,"method":"square","body":{"make":[{"node":{"node":0,"over":[0,1]}},{"combine":{"tables":[0],"sum":[],"over":[0,1]}}],"inputs":[0],"outputs":[["s",1]]},"onto":0,"sum":[0],"over":[1]}},{"combine":{"tables":[1],"sum":[],"over":[1]}}],"inputs":[],"outputs":[["s",1]]}},
"estimate":{"model_entries":"6","nodes":"2","largest_table":"4","peak_entries":"14","additions":"18","multiplications":"36","compositions":"5","bits":"83"},
"no_rules":{"model_entries":"6","nodes":"2","largest_table":"4","peak_entries":"12","additions":"62","multiplications":"124","compositions":"15","bits":"83"}},
"answer":{"table":{"inputs":[],"outputs":[{"name":"s","labels":["0","1"]}],"rows":[["155705776197111244941661/428203049840024840306688","272497273642913595365027/428203049840024840306688"]]}}}"#;

/// Two outputs. For `z`, unit 0.0 is never below 0 and 0.1 never above, 0.2 can be both, and
/// 0.3 is only for `w`. Layers 1 and 2 are joined.
const NET: &str = r#"{"format":"compile_exactly/1",
"model":{"network":{"from":["x","y"],"to":["z","w"],"layers":[{"weights":[["1","0"],["-1","1"],["1","-1"],["1","0"]],"plus":["2","-3","0","1"]},{"weights":[["1","5","2","0"],["0","0","0","1"]],"plus":["1","-1/2"]},{"weights":[["3","0"],["0","1"]],"plus":["-1","0"]}]}},
"question":{"outputs":["z"],"domain":{"box":[["-1","1"],["0","1"]]}},
"plan":{"question":{"outputs":["z"],"domain":{"box":[["-1","1"],["0","1"]]}},"rules":["drop_unused","sum_early","square","slice_outputs","drop_dead","keep_linear","fuse"],"declined":[],"observed":null,
"steps":[{"rule":"slice_outputs","within":[],"nodes":[],"wires":[],"units":[[2,1]],"premises":[{"no_path":{"layer":2,"unit":1}}],"saves":"1"},
{"rule":"slice_outputs","within":[],"nodes":[],"wires":[],"units":[[1,1]],"premises":[{"no_path":{"layer":1,"unit":1}}],"saves":"1"},
{"rule":"keep_linear","within":[],"nodes":[],"wires":[],"units":[[1,0]],"premises":[{"at_least_zero":{"layer":1,"unit":0,"lower":"2"}}],"saves":null},
{"rule":"slice_outputs","within":[],"nodes":[],"wires":[],"units":[[0,3]],"premises":[{"no_path":{"layer":0,"unit":3}}],"saves":"1"},
{"rule":"drop_dead","within":[],"nodes":[],"wires":[],"units":[[0,1]],"premises":[{"at_most_zero":{"layer":0,"unit":1,"upper":"-1"}}],"saves":"2"},
{"rule":"keep_linear","within":[],"nodes":[],"wires":[],"units":[[0,0]],"premises":[{"at_least_zero":{"layer":0,"unit":0,"lower":"1"}}],"saves":null},
{"rule":"fuse","within":[],"nodes":[],"wires":[],"units":[[1,0]],"premises":[{"no_bend":{"layer":1}}],"saves":null}],
"body":{"network":{"bounds":[[["1","3"],["-4","-1"],["-2","1"],["0","2"]],[["2","6"],["-1/2","3/2"]],[["5","17"],["0","3/2"]]],"layers":[{"covers":[0,0],"units":[0,2],"weights":[["1","0"],["1","-1"]],"plus":["2","0"],"bend":[false,true]},{"covers":[1,2],"units":[0],"weights":[["3","6"]],"plus":["2"],"bend":[false]}],"outputs":[["z",0]]}},
"estimate":{"model_entries":"28","nodes":"3","largest_table":"2","peak_entries":"3","additions":"4","multiplications":"5","compositions":"0","bits":"5"},
"no_rules":{"model_entries":"28","nodes":"8","largest_table":"4","peak_entries":"6","additions":"10","multiplications":"12","compositions":"0","bits":"5"}},
"answer":{"points":{"outputs":["z"],"points":[["-1","0"],["1","0"],["1/3","2/5"],["0","1"],["-1","1"],["1","1"]],"values":[["5"],["17"],["9"],["8"],["5"],["11"]]}}}"#;

/// The three proofs that were written by hand.
pub fn by_hand() -> [Value; 3] {
    [SHARED, STEPS, NET].map(|text| serde_json::from_str(text).expect("it was written by hand"))
}

fn r(a: i64, b: i64) -> Rational {
    Rational::new(a.into(), b.into())
}

fn coin(name: &str, p: Rational) -> Outcome<Expr> {
    Expr::state(&bit(name), &[r(1, 1) - &p, p])
}

fn planned(expr: Expr, outputs: &[&str]) -> Outcome<Value> {
    prove(&Model::Finite(expr), &Question::about(outputs), &Rules::all(), &Limits::default(), &[])
}

/// The part of `proof` at this place. The numbers and names between the `/` lead to it.
fn at<'a>(proof: &'a mut Value, place: &str) -> &'a mut Value {
    proof.pointer_mut(place).unwrap_or_else(|| panic!("there is nothing at {place}"))
}

const MAKE: &str = "/plan/body/finite/make";
const NODES: &str = "/model/finite/then";

/// Wrong proofs, made by changing good ones.
pub fn attacks() -> Outcome<Vec<Attack>> {
    let mut out = vec![];
    let mut change = |name, good: &Value, because, f: &dyn Fn(&mut Value)| {
        let mut proof = good.clone();
        f(&mut proof);
        assert!(proof != *good, "{name} changes nothing");
        out.push(Attack { name, proof, because });
    };
    let set = |place: &'static str, to: Value| move |p: &mut Value| *at(p, place) = to.clone();

    // ---- two coins, planned
    let first = planned(Expr::beside(vec![coin("a", r(3, 5))?, coin("b", r(3, 7))?])?, &["a"])?;
    let apart = planned(Expr::beside(vec![coin("a", r(1, 2))?, coin("b", r(1, 2))?])?, &["a", "b"])?;
    // Two fair coins look alike, so that one could seem enough. Then both would always agree.
    change("one draw in place of two", &apart, "output `b` is wire 1", &|p| {
        *at(p, "/plan/body/finite") = json!({
            "make": [{ "node": { "node": 0, "over": [0] } }, { "combine": { "tables": [0], "sum": [], "over": [0] } }],
            "inputs": [], "outputs": [["a", 0], ["b", 0]],
        });
        *at(p, "/plan/steps") = json!([{ "rule": "drop_unused", "within": [], "nodes": [1], "wires": [1], "units": [], "saves": null,
            "premises": [{ "normalized": { "node": 1 } }, { "unused": { "wire": 1 } }] }]);
        *at(p, "/answer/table/rows") = json!([["1/2", "0", "0", "1/2"]]);
    });
    change("the other coin", &first, "output `a` is wire 0", &set("/plan/body/finite/outputs/0/1", json!(1)));
    change("a wrong number", &first, "it should be", &set("/answer/table/rows/0", json!(["3/5", "2/5"])));
    change("a coin left out without a word", &first, "no step says so", &set("/plan/steps", json!([])));
    change("a reason about another wire", &first, "should say `unused`", &set("/plan/steps/0/premises/1/unused/wire", json!(0)));
    change("a reason that is missing", &first, "should say `normalized`", &|p| {
        drop(at(p, "/plan/steps/0/premises").as_array_mut().map(|l| l.remove(0)))
    });
    change("a field that nobody knows", &first, "the fields should be", &|p| p["plan"]["fixture"] = json!("coins"));
    change("costs that are not there", &first, "the fields should be", &|p| drop(at(p, "/plan").as_object_mut().map(|o| o.remove("no_rules"))));
    change("a rule that was switched off", &first, "was switched off", &set("/plan/rules", json!([])));
    change("a step about nothing", &first, "about nothing", &|p| {
        let nothing = json!({ "rule": "drop_unused", "within": [], "nodes": [], "wires": [], "units": [], "saves": null, "premises": [{ "normalized": { "node": 1 } }] });
        at(p, "/plan/steps").as_array_mut().expect("a list").push(nothing);
    });
    change("another question", &first, "another question", &set("/question/outputs/0", json!("b")));
    change("an output that is not there", &first, "there is no output `z`", &|p| {
        ["/question/outputs/0", "/plan/question/outputs/0"].iter().for_each(|q| *at(p, q) = json!("z"));
    });
    change("a finite question on a box", &first, "for all inputs", &|p| {
        ["/question/domain", "/plan/question/domain"].iter().for_each(|q| *at(p, q) = json!({ "box": [["0", "1"]] }));
    });
    change("labels in another order", &first, "other outputs", &set("/answer/table/outputs/0/labels", json!(["1", "0"])));
    change("outputs in another order", &apart, "in another order", &|p| at(p, "/answer/table/outputs").as_array_mut().expect("a list").reverse());

    // ---- a part of the model that is wrong, although no answer needs it
    let dead = "/model/finite/beside/1/table";
    for (name, place, to, because) in [
        ("a dead table that does not add to 1", "/rows/0/0", json!("1/2"), "does not add to 1"),
        ("a dead table below 0", "/rows/0", json!(["-1", "2"]), "below 0"),
        ("a dead table that is too short", "/rows/0", json!(["1"]), "wrong size"),
        ("a dead wire with a label twice", "/to/0/labels", json!(["0", "0"]), "twice"),
        ("a dead wire with the name of another", "/to/0/name", json!("a"), "two wires `a`"),
    ] {
        change(name, &first, because, &|p| *at(p, &format!("{dead}{place}")) = to.clone());
    }

    let [shared, steps, net] = by_hand();
    // ---- one parent of two children
    let node = |k: usize, over: &[usize]| json!({ "node": { "node": k, "over": over } });
    let put = |tables: &[usize], sum: &[usize], over: &[usize]| json!({ "combine": { "tables": tables, "sum": sum, "over": over } });
    let early = |p: &mut Value, tables: &[usize]| *at(p, "/plan/steps/1/premises/0/last_use/tables") = json!(tables);
    // 23/60 and 37/60 for each child, multiplied
    let product = json!([["529/3600", "851/3600", "851/3600", "1369/3600"]]);
    change("children as if they were independent", &shared, "node 0 is used twice", &|p| {
        *at(p, MAKE) = json!([
            node(0, &[0]),
            node(2, &[0, 2]),
            put(&[0, 1], &[0], &[2]),
            node(0, &[0]),
            node(3, &[0, 3]),
            put(&[3, 4], &[0], &[3]),
            put(&[2, 5], &[], &[2, 3])
        ]);
        early(p, &[0, 1]);
        *at(p, "/answer/table/rows") = product.clone();
    });
    change("a parent added up before its second child", &shared, "still has it", &|p| {
        *at(p, MAKE) = json!([node(0, &[0]), node(2, &[0, 2]), put(&[0, 1], &[0], &[2]), node(3, &[0, 3]), put(&[2, 3], &[0], &[2, 3])]);
        early(p, &[0, 1]);
    });
    change("a parent that is lost", &shared, "loses a wire", &set("/plan/body/finite/make/3/combine/sum", json!([])));
    change("a parent that is not added up", &shared, "still has wire 0", &|p| {
        *at(p, "/plan/body/finite/make/3") = put(&[0, 1, 2], &[], &[0, 2, 3]);
        *at(p, "/plan/body/finite/make/4") = put(&[3], &[], &[0, 2, 3]);
        at(p, "/plan/steps").as_array_mut().expect("a list").pop();
    });
    change("an answer that is added up", &shared, "is asked for", &|p| {
        *at(p, "/plan/body/finite/make/3") = put(&[0, 1, 2], &[0, 3], &[2]);
        *at(p, "/plan/body/finite/make/4") = put(&[3], &[], &[2]);
    });
    change("a parent that is left out", &shared, "is asked for or read", &|p| {
        *at(p, MAKE) = json!([node(2, &[0, 2]), node(3, &[0, 3]), put(&[0, 1], &[0], &[2, 3]), put(&[2], &[], &[2, 3])]);
    });
    change("a table that is used twice", &shared, "is used twice", &set("/plan/body/finite/make/3/combine/tables", json!([0, 1, 2, 2])));
    change("a table that is never used", &shared, "never used", &set("/plan/body/finite/make/4", put(&[], &[], &[])));
    change("a table that is not made yet", &shared, "not made yet", &set("/plan/body/finite/make/3/combine/tables", json!([0, 1, 4])));
    change("the last use of a wire without one table", &shared, "is in the tables", &|p| early(p, &[0, 1]));
    change("a node with the wires of another", &shared, "has the wires", &set("/plan/body/finite/make/1/node/over", json!([0, 3])));
    change("a copy that is a draw of its own", &shared, "has the wires [1, 3]", &|p| {
        // two coins with the same chances, in place of one with two names
        let c = p.pointer(&format!("{NODES}/0/beside/0")).expect("a coin").clone();
        let (mut l, mut r) = (c.clone(), c);
        (l["table"]["to"][0]["name"], r["table"]["to"][0]["name"]) = (json!("l"), json!("r"));
        let rest = at(p, NODES)[2].clone();
        *at(p, NODES) = json!([{ "beside": [l, r] }, rest]);
    });
    change("a projection of the other wire", &shared, "has the wires [1, 3]", &set("/model/finite/then/1/pick/to/1/1", json!("d")));
    change("a projection of a wire that is not there", &shared, "to pick", &set("/model/finite/then/1/pick/to/1/1", json!("e")));

    // ---- what it costs
    change("no costs at all", &shared, "`multiplications` in `estimate`", &set("/plan/estimate/multiplications", json!("0")));
    change("large costs without rules", &shared, "`multiplications` in `no_rules`", &set("/plan/no_rules/multiplications", json!("1000000")));
    change("a smaller peak", &shared, "`peak_entries` in `estimate`", &set("/plan/estimate/peak_entries", json!("4")));
    change(
        "more counted than there can be",
        &shared,
        "it can be at most 16",
        &set(
            "/plan/observed",
            json!({
                "nodes": 3, "largest_table": 4, "peak_entries": 8, "additions": 4, "multiplications": 17, "compositions": 0, "numerator_bits": 9, "denominator_bits": 9, "held": 0,
            }),
        ),
    );
    change("a saving that cannot be told", &shared, "cannot be told", &set("/plan/steps/0/saves", json!("5")));
    change(
        "a rule said not to be used where it was",
        &shared,
        "which is not so",
        &set(
            "/plan/declined",
            json!([
                { "rule": "drop_unused", "within": [], "nodes": [1], "units": [], "why": "it is needed" },
            ]),
        ),
    );

    // ---- many equal steps
    let body = "/plan/body/finite/make/1/repeat";
    change("one step more in the model", &steps, "should say `same_every_time`", &set("/model/finite/then/1/repeat/times", json!(17)));
    change("one step more in the reason", &steps, "should say `same_every_time`", &set("/plan/steps/1/premises/0/same_every_time/times", json!(17)));
    change("squaring without a word", &steps, "no step says so", &|p| drop(at(p, "/plan/steps").as_array_mut().map(|l| l.pop())));
    change("squaring that was not done", &steps, "is not squared", &|p| *at(p, &format!("{body}/method")) = json!("one_by_one"));
    change("another saving by squaring", &steps, "saves 28", &set("/plan/steps/1/saves", json!("29")));
    change("one step, squared", &steps, "cannot be squared", &set("/model/finite/then/1/repeat/times", json!(1)));
    change("steps from the wrong side", &steps, "output `s` is wire 1", &|p| *at(p, &format!("{body}/body/outputs/0/1")) = json!(0));
    change("steps that forget where they are", &steps, "loses a wire", &|p| *at(p, &format!("{body}/body/make/1/combine/over")) = json!([1]));
    change("a start that is not carried along", &steps, "adds up wire 0, which is not both", &|p| *at(p, &format!("{body}/onto")) = Value::Null);
    change("a step inside of another node", &steps, "is not squared", &set("/plan/steps/1/within", json!([1])));
    change("a step inside of nothing", &steps, "is no kept `repeat`", &|p| {
        let mut other = at(p, "/plan/steps/1").clone();
        other["within"] = json!([0]);
        at(p, "/plan/steps").as_array_mut().expect("a list").push(other);
    });
    change("steps that are not equal", &steps, "a node for another kind", &|p| {
        // a flip in one of two steps: what was planned for the `repeat` is not for this
        let one = at(p, "/model/finite/then/1/repeat/body").clone();
        let mut two = one.clone();
        two["table"]["rows"] = json!([["0", "1"], ["1", "0"]]);
        *at(p, "/model/finite/then/1") = json!({ "then": [one, two] });
        *at(p, "/plan/steps/1/premises/0/same_every_time/times") = json!(2);
        *at(p, "/plan/body/finite/outputs/0/1") = json!(2);
    });
    change("steps that do not meet", &steps, "does not start where", &set("/model/finite/then/0/table/to/0/name", json!("t")));
    change(
        "a step that ends on another wire",
        &steps,
        "does not end where it starts",
        &set("/model/finite/then/1/repeat/body/table/to/0/name", json!("t")),
    );
    change(
        "a step whose labels turn around",
        &steps,
        "does not end where it starts",
        &set("/model/finite/then/1/repeat/body/table/to/0/labels", json!(["1", "0"])),
    );
    change("no steps, answered as if there was one", &steps, "it should be", &|p| {
        // 0 steps leave the coin as it is: 1/3 and 2/3. One step gives 29/84.
        *at(p, "/model/finite/then/1/repeat/times") = json!(0);
        *at(p, &format!("{body}/method")) = json!("one_by_one");
        at(p, "/plan/steps").as_array_mut().expect("a list").pop();
        *at(p, "/answer/table/rows") = json!([["29/84", "55/84"]]);
        for (name, n) in
            [("additions", 0), ("multiplications", 0), ("compositions", 0), ("largest_table", 2), ("peak_entries", 4), ("nodes", 1), ("bits", 2)]
        {
            p["plan"]["estimate"][name] = json!(n.to_string());
        }
        for (name, n) in [("additions", 2), ("multiplications", 4), ("compositions", 0), ("peak_entries", 6), ("nodes", 1), ("bits", 4)] {
            p["plan"]["no_rules"][name] = json!(n.to_string());
        }
    });
    change("a bad step that is never done", &first, "does not add to 1", &|p| {
        let mut state = at(p, "/model/finite/beside/1").clone();
        state["table"]["rows"][0] = json!(["1/2", "1/2"]);
        let step = json!({ "table": { "from": state["table"]["to"], "to": state["table"]["to"], "rows": [["1/2", "1/4"], ["0", "1"]] } });
        *at(p, "/model/finite/beside/1") = json!({ "then": [state, { "repeat": { "times": 0, "body": step } }] });
    });

    // ---- a network on a box
    let (unit, layers) = ("/plan/body/network/bounds", "/plan/body/network/layers");
    // With x up to 1 and 1/1000 in place of 1, unit 0.1 is at most -1. This one ends just above 0.
    let nearly = |p: &mut Value| *at(p, "/model/network/layers/0/plus/1") = json!("-1999/1000");
    change("a unit that gets above 0 just inside the box", &net, "goes from -2999/1000 to 1/1000", &|p| {
        nearly(p);
        *at(p, &format!("{unit}/0/1")) = json!(["-2999/1000", "0"]);
        *at(p, "/plan/steps/4/premises/0/at_most_zero/upper") = json!("0");
    });
    change("the same, with the right bound", &net, "can go to 1/1000", &|p| {
        nearly(p);
        *at(p, &format!("{unit}/0/1")) = json!(["-2999/1000", "1/1000"]);
        *at(p, &format!("{unit}/1/0/1")) = json!("1201/200");
        *at(p, &format!("{unit}/2/0/1")) = json!("3403/200");
        *at(p, "/plan/steps/4/premises/0/at_most_zero/upper") = json!("1/1000");
    });
    change("a unit that gets below 0 just inside the box", &net, "can go to -1/1000", &|p| {
        *at(p, "/model/network/layers/0/plus/0") = json!("999/1000");
        *at(p, &format!("{unit}/0/0")) = json!(["-1/1000", "1999/1000"]);
        *at(p, &format!("{unit}/1/0")) = json!(["1", "4999/1000"]);
        *at(p, &format!("{unit}/2/0")) = json!(["2", "13997/1000"]);
        *at(p, "/plan/steps/5/premises/0/at_least_zero/lower") = json!("-1/1000");
        *at(p, "/plan/steps/2/premises/0/at_least_zero/lower") = json!("1");
    });
    change("ends that are not turned around", &net, "unit 0.2 goes from -2 to 1", &|p| *at(p, &format!("{unit}/0/2")) = json!(["-1", "0"]));
    change("a bound of a unit that is left out", &net, "unit 0.3 goes from 0 to 2", &|p| *at(p, &format!("{unit}/0/3/0")) = json!("-1"));
    change("a bound of an output", &net, "unit 2.0 goes from 5 to 17", &|p| *at(p, &format!("{unit}/2/0/1")) = json!("16"));
    change("a larger box", &net, "goes from", &|p| {
        ["/question", "/plan/question"].iter().for_each(|q| *at(p, &format!("{q}/domain/box/0/1")) = json!("1001/1000"));
    });
    change("a box that is upside down", &net, "ends before it starts", &|p| {
        ["/question", "/plan/question"].iter().for_each(|q| *at(p, &format!("{q}/domain/box/0")) = json!(["1", "-1"]));
    });
    change("a box without one input", &net, "does not fit", &|p| {
        ["/question", "/plan/question"].iter().for_each(|q| *at(p, &format!("{q}/domain/box")) = json!([["-1", "1"]]));
    });
    change("a point outside of the box", &net, "outside the box", &set("/answer/points/points/0/0", json!("-1001/1000")));
    change("a wrong value at a point", &net, "not what the given network gives", &set("/answer/points/values/2/0", json!("10")));
    change("a bias in the model", &net, "goes from", &set("/model/network/layers/0/plus/0", json!("3")));
    change("a bias in the plan", &net, "another `plus`", &|p| *at(p, &format!("{layers}/0/plus/0")) = json!("3"));
    // 3 (u + 1) - 1 is 3 u + 2, and not 3 u - 1
    change("joined without the first bias", &net, "another `plus`", &|p| *at(p, &format!("{layers}/1/plus/0")) = json!("-1"));
    change("a weight in the plan", &net, "another weight", &|p| *at(p, &format!("{layers}/1/weights/0/1")) = json!("5"));
    change("a unit that loses its max(0, x) without a word", &net, "another choice of units", &|p| {
        *at(p, &format!("{layers}/0/bend/1")) = json!(false)
    });
    change("a unit with the number of another", &net, "other units", &|p| *at(p, &format!("{layers}/0/units/1")) = json!(3));
    change("the other output", &net, "output `z` is unit 0", &set("/plan/body/network/outputs/0/1", json!(1)));
    change("a layer that is missing", &net, "stands for", &|p| *at(p, &format!("{layers}/1/covers/0")) = json!(2));
    change("a unit left out that is used a little", &net, "but unit 1.0 uses it", &|p| {
        *at(p, "/model/network/layers/1/weights/0/3") = json!("1/1000");
        *at(p, &format!("{unit}/1/0/1")) = json!("3001/500");
        *at(p, &format!("{unit}/2/0/1")) = json!("8503/500");
    });
    change("an output left out that is asked for", &net, "but it is asked for", &|p| {
        *at(p, "/plan/steps/0/units") = json!([[2, 0]]);
        *at(p, "/plan/steps/0/premises/0/no_path/unit") = json!(0);
    });
    change("an output left out as it is never above 0", &net, "is about the last layer", &|p| {
        *at(p, "/plan/steps/0/rule") = json!("drop_dead");
        *at(p, "/plan/steps/0/premises/0") = json!({ "at_most_zero": { "layer": 2, "unit": 1, "upper": "3/2" } });
    });
    change("joined over a max(0, x)", &net, "still has its max(0, x)", &|p| {
        let two = json!({ "rule": "fuse", "within": [], "nodes": [], "wires": [], "units": [[0, 0], [0, 2]], "saves": null, "premises": [{ "no_bend": { "layer": 0 } }] });
        at(p, "/plan/steps").as_array_mut().expect("a list").push(two);
    });
    change("a dead unit that is kept without max(0, x)", &net, "can go to -4", &|p| {
        *at(p, "/plan/steps/4/rule") = json!("keep_linear");
        *at(p, "/plan/steps/4/saves") = Value::Null;
        *at(p, "/plan/steps/4/premises/0") = json!({ "at_least_zero": { "layer": 0, "unit": 1, "lower": "-4" } });
        // a layer has only one step for a rule
        let mut both = at(p, "/plan/steps/4").clone();
        both["units"].as_array_mut().expect("a list").push(json!([0, 0]));
        let more = at(p, "/plan/steps/5/premises/0").clone();
        both["premises"].as_array_mut().expect("a list").push(more);
        *at(p, "/plan/steps/4") = both;
        at(p, "/plan/steps").as_array_mut().expect("a list").remove(5);
    });
    change("two things about one unit", &net, "two steps are about unit 0.1", &|p| {
        *at(p, "/plan/steps/3/units") = json!([[0, 1], [0, 3]]);
        *at(p, "/plan/steps/3/premises") = json!([{ "no_path": { "layer": 0, "unit": 1 } }, { "no_path": { "layer": 0, "unit": 3 } }]);
        *at(p, "/plan/steps/3/saves") = json!("3");
    });
    change("another saving", &net, "weights that are not 0", &set("/plan/steps/3/saves", json!("2")));
    change(
        "a rule said not to be used on a unit where it was",
        &net,
        "which is not so",
        &set(
            "/plan/declined",
            json!([
                { "rule": "keep_linear", "within": [], "nodes": [], "units": [[0, 0]], "why": "the bounds leave room below 0" },
            ]),
        ),
    );
    change("a dead row that is too short", &net, "does not fit the one before", &set("/model/network/layers/2/weights/1", json!(["0"])));
    change("fewer multiplications", &net, "`multiplications` in `estimate`", &set("/plan/estimate/multiplications", json!("4")));
    change("a finite plan for a network", &net, "another kind of model", &|p| *at(p, "/plan/body") = shared["plan"]["body"].clone());
    Ok(out)
}

/// Models and questions that make no sense, although the answer might not need the bad part.
/// The planner has to refuse them, with this code.
pub fn hostile() -> Vec<(&'static str, Value, Value, Code)> {
    use Code::{Malformed, UnknownOutput};
    let bits = |name: &str| json!({ "name": name, "labels": ["0", "1"] });
    let state = |name: &str, rows: Value| json!({ "table": { "from": [], "to": [bits(name)], "rows": rows } });
    let good = || state("a", json!([["1/2", "1/2"]]));
    let dead = |part: Value| json!({ "finite": { "beside": [good(), part] } });
    let steps = |times: u64, to: &str, rows: Value| {
        let body = json!({ "table": { "from": [bits("d")], "to": [bits(to)], "rows": rows } });
        json!({ "then": [state("d", json!([["1/3", "2/3"]])), { "repeat": { "times": times, "body": body } }] })
    };
    let from = |name: &str, to: &str| json!({ "table": { "from": [bits(name)], "to": [bits(to)], "rows": [["1", "0"], ["0", "1"]] } });
    let ask = |outputs: Value| json!({ "outputs": outputs, "domain": "all" });
    let within = |ranges: Value| json!({ "outputs": ["z"], "domain": { "box": ranges } });
    let net = |last: Value| {
        json!({ "network": { "from": ["x"], "to": ["z", "w"], "layers": [
        { "weights": [["1"], ["2"]], "plus": ["0", "0"] }, { "weights": [["1", "0"], last], "plus": ["0", "0"] },
    ] } })
    };
    let (a, one) = (ask(json!(["a"])), within(json!([["0", "1"]])));
    vec![
        ("a dead row that adds to 3/4", dead(state("d", json!([["1/2", "1/4"]]))), a.clone(), Malformed),
        ("a dead row below 0", dead(state("d", json!([["-1", "2"]]))), a.clone(), Malformed),
        ("a dead row that divides by 0", dead(state("d", json!([["1/0", "1"]]))), a.clone(), Malformed),
        ("a dead row that is too long", dead(state("d", json!([["1/2", "1/2", "0"]]))), a.clone(), Malformed),
        ("a dead wire with the name of another", dead(state("a", json!([["1/2", "1/2"]]))), a.clone(), Malformed),
        ("a dead step that is never done", dead(steps(0, "d", json!([["1/2", "1/4"], ["0", "1"]]))), a.clone(), Malformed),
        ("a dead step that ends elsewhere", dead(steps(3, "e", json!([["1/2", "1/2"], ["0", "1"]]))), a.clone(), Malformed),
        ("two inputs with one name", json!({ "finite": { "beside": [from("i", "a"), from("i", "b")] } }), a.clone(), Malformed),
        (
            "two labels that are the same",
            dead(json!({ "table": { "from": [], "to": [{ "name": "d", "labels": ["0", "0"] }], "rows": [["1/2", "1/2"]] } })),
            a.clone(),
            Malformed,
        ),
        ("steps that do not meet", json!({ "finite": { "then": [good(), from("b", "a")] } }), a.clone(), Malformed),
        ("no step at all", json!({ "finite": { "then": [] } }), a.clone(), Malformed),
        ("an output twice", dead(state("d", json!([["1/2", "1/2"]]))), ask(json!(["a", "a"])), Malformed),
        ("no output", dead(state("d", json!([["1/2", "1/2"]]))), ask(json!([])), Malformed),
        ("an output that is not there", dead(state("d", json!([["1/2", "1/2"]]))), ask(json!(["q"])), UnknownOutput),
        ("a finite model on a box", dead(state("d", json!([["1/2", "1/2"]]))), json!({ "outputs": ["a"], "domain": { "box": [] } }), Malformed),
        ("a dead unit with a short row", net(json!(["0"])), one.clone(), Malformed),
        ("a network without a box", net(json!(["0", "1"])), ask(json!(["z"])), Malformed),
        ("a box that is upside down", net(json!(["0", "1"])), within(json!([["1", "0"]])), Malformed),
        ("a box with too many ranges", net(json!(["0", "1"])), within(json!([["0", "1"], ["0", "1"]])), Malformed),
    ]
}

fn planner_says(model: &Value, question: &Value, points: &[Vec<Rational>]) -> Outcome<Value> {
    prove(&Model::from_json(model)?, &Question::deserialize(question)?, &Rules::all(), &Limits::default(), points)
}

/// Try all of them. Gives how many were turned down.
pub fn check() -> Outcome<usize> {
    let fail = |name: &str, what: String| refuse(Code::Malformed, format!("{name}: {what}"));
    for (name, proof) in ["one parent", "equal steps", "a network"].into_iter().zip(by_hand()) {
        if let Verdict::Rejected(why) | Verdict::Unsupported(why) = replay(&proof) {
            return fail(name, format!("this proof is right, and the checker says: {why}"));
        }
    }
    let all = attacks()?;
    for attack in &all {
        match replay(&attack.proof) {
            Verdict::Rejected(why) if why.contains(attack.because) => {}
            Verdict::Rejected(why) => return fail(attack.name, format!("it was rejected as `{why}`, and not as `{}`", attack.because)),
            other => return fail(attack.name, format!("the checker says {other:?}")),
        }
    }
    let hostile = hostile();
    for (name, model, question, code) in &hostile {
        match planner_says(model, question, &[]) {
            Err(why) if why.code == *code => {}
            Err(why) => return fail(name, format!("it was refused for another reason: {why}")),
            Ok(_) => return fail(name, "the planner took it".into()),
        }
    }
    Ok(all.len() + hostile.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{wire, Flat, What, Wire};
    use crate::finite;
    use crate::plan::{Answer, Named, Net, Plan, Rule, Size, Q};
    use crate::verify::what_follows;
    use iprob::{rat_int, rat_zero, Layer};
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;
    use std::collections::BTreeSet;

    #[test]
    fn wrong_proofs_are_turned_down() {
        assert!(check().unwrap() > 90);
    }

    // ------------------------------------------------------------ one change at a time

    /// Every way to change one thing in `v`: the place, what was done, and the result.
    fn changes(v: &Value, place: String, whole: &Value, out: &mut Vec<(String, &'static str, Value)>) {
        let mut put = |what: &'static str, to: Value| {
            if to != *v {
                let mut other = whole.clone();
                *other.pointer_mut(&place).expect("it is there") = to;
                out.push((place.clone(), what, other));
            }
        };
        match v {
            Value::Null => put("a number for nothing", json!("1")),
            Value::Bool(b) => put("turned", json!(!b)),
            Value::Number(n) => {
                let n = n.as_u64().expect("all are counts");
                put("one more", json!(n + 1));
                put("one less", json!(n.saturating_sub(1)));
                put("nothing", Value::Null);
            }
            Value::String(text) => {
                put("another text", json!(format!("{text}0")));
                if let Ok(x) = text.parse::<Rational>() {
                    put("a little more", json!((&x + r(1, 1_000)).to_string()));
                    put("one more", json!((&x + rat_int(1)).to_string()));
                    put("the other sign", json!((-x).to_string()));
                }
            }
            Value::Array(all) => {
                let edit = |f: &dyn Fn(&mut Vec<Value>)| {
                    let mut all = all.clone();
                    f(&mut all);
                    Value::Array(all)
                };
                for k in 0..all.len() {
                    put("one left out", edit(&|l| drop(l.remove(k))));
                    put("one twice", edit(&|l| l.push(l[k].clone())));
                    put("two swapped", edit(&|l| l.swap(0, k)));
                }
            }
            Value::Object(all) => {
                for key in all.keys() {
                    let mut less = all.clone();
                    less.remove(key);
                    put("a field left out", Value::Object(less));
                }
                let mut more = all.clone();
                more.insert("more".into(), json!(0));
                put("a field more", Value::Object(more));
            }
        }
        match v {
            Value::Array(all) => all.iter().enumerate().for_each(|(k, v)| changes(v, format!("{place}/{k}"), whole, out)),
            Value::Object(all) => all.iter().for_each(|(k, v)| changes(v, format!("{place}/{k}"), whole, out)),
            _ => {}
        }
    }

    /// What the model says, worked out by the library as it is written.
    fn truth(proof: &Value) -> Outcome<Vec<Vec<Rational>>> {
        let question = Question::deserialize(&proof["question"])?;
        let limits = Limits::default();
        match Model::from_json(&proof["model"])? {
            Model::Finite(expr) => {
                let all = expr.eager_answer(&expr.eager(&limits)?, &question)?;
                let Answer::Table { inputs, outputs, rows } = all else { unreachable!() };
                // the same with only the inputs that the proof lists, if the others do not matter
                let few = Vec::<Named>::deserialize(&proof["answer"]["table"]["inputs"])?;
                let Answer::Table { rows: said, .. } = Answer::deserialize(&proof["answer"])? else { unreachable!() };
                let own = Answer::Table { inputs: few, outputs: outputs.clone(), rows: said.clone() };
                let all = Answer::Table { inputs, outputs, rows };
                match all.differs(&own) {
                    None => Ok(crate::plan::plain(&said)),
                    Some(why) => refuse(Code::Malformed, why),
                }
            }
            Model::Network(net) => {
                let (places, _) = net.places(&question)?;
                let points = Vec::<Vec<Q>>::deserialize(&proof["answer"]["points"]["points"])?;
                let at = |x: &Vec<Rational>| Ok(net.network.at(x).map(|all| places.iter().map(|&k| all[k].clone()).collect())?);
                crate::plan::plain(&points).iter().map(at).collect()
            }
        }
    }

    /// Changes that the checker may let through: what it does not check, the order of things
    /// whose order means nothing, and a rule that was allowed and is of no use here.
    fn harmless(place: &str, what: &str) -> bool {
        let last = place.rsplit('/').next().unwrap_or_default();
        place.starts_with("/plan/declined")
            || place.starts_with("/plan/observed")
            || (place, what) == ("/plan/rules", "one left out")
            || (what == "two swapped" && (["steps", "rules", "make", "tables", "sum"].contains(&last) || place.ends_with("/combine/over")))
    }

    /// The proof that the planner gives for the same model, question and points.
    fn again(proof: &Value, rules: &Rules) -> Outcome<Value> {
        let points = Vec::<Vec<Q>>::deserialize(proof.pointer("/answer/points/points").unwrap_or(&json!([])))?;
        prove(
            &Model::from_json(&proof["model"])?,
            &Question::deserialize(&proof["question"])?,
            rules,
            &Limits::default(),
            &crate::plan::plain(&points),
        )
    }

    /// The planner must find what was found by hand: the same costs and the same answer.
    #[test]
    fn the_planner_does_as_well_as_a_hand() {
        for good in by_hand() {
            let own = again(&good, &Rules::all()).unwrap();
            assert_eq!(own["answer"], good["answer"]);
            assert_eq!(own["plan"]["estimate"], good["plan"]["estimate"]);
            assert_eq!(own["plan"]["no_rules"], good["plan"]["no_rules"]);
        }
    }

    /// Said no to before anything is made, or done without looking at the size of what is dead.
    #[test]
    fn sizes_that_no_machine_can_hold() {
        let long = |times: u64| {
            let step = Expr::table(&[bit("s")], &[bit("s")], &[vec![r(2, 3), r(1, 3)], vec![r(1, 7), r(6, 7)]]).unwrap();
            Expr::then(vec![coin("s", r(1, 3)).unwrap(), Expr::repeat(step, times).unwrap()]).unwrap()
        };
        assert_eq!(planned(long(u64::MAX), &["s"]).unwrap_err().code, Code::TooLong);
        let beside = Expr::beside(vec![coin("a", r(2, 5)).unwrap(), long(u64::MAX)]).unwrap();
        let proof = planned(beside, &["a"]).unwrap();
        assert!(matches!(replay(&proof), Verdict::Accepted(_)), "{:?}", replay(&proof));
        let coins: Vec<Expr> = (0..21).map(|k| coin(&format!("c{k}"), r(1, 2)).unwrap()).collect();
        let names: Vec<String> = (0..21).map(|k| format!("c{k}")).collect();
        let all = planned(Expr::beside(coins).unwrap(), &names.iter().map(String::as_str).collect::<Vec<_>>());
        assert_eq!(all.unwrap_err().code, Code::TooLarge);
    }

    /// So many steps that the checker does not do them one after the other. It goes through the
    /// bits of their number from the other end than the planner.
    #[test]
    fn very_many_steps_are_done_in_two_ways() {
        let step = Expr::table(&[bit("s")], &[bit("s")], &[vec![r(1, 2), r(1, 2)], vec![r(1, 1), r(0, 1)]]).unwrap();
        let expr = Expr::then(vec![coin("s", r(1, 3)).unwrap(), Expr::repeat(step, 30_001).unwrap()]).unwrap();
        let mut proof = planned(expr, &["s"]).unwrap();
        assert!(matches!(replay(&proof), Verdict::Accepted(_)), "{:?}", replay(&proof));
        // s is 0 with chance 2/3 in the end, and before that it is off by (-1/2)^n times what it
        // was off at the start, which is nothing here
        assert_eq!(proof["answer"]["table"]["rows"], json!([["2/3", "1/3"]]));
        *at(&mut proof, "/model/finite/then/0/table/rows/0") = json!(["1", "0"]);
        let off = Rational::new(1.into(), 3.into()) / rat_int(2).pow(30_001);
        let want = [r(2, 3) - &off, r(1, 3) + &off].map(|x| x.to_string());
        let own = again(&proof, &Rules::all()).unwrap();
        assert_eq!(own["answer"]["table"]["rows"], json!([want]));
        assert!(matches!(replay(&own), Verdict::Accepted(_)));
    }

    /// Nothing in a plan may depend on what things are called.
    #[test]
    fn other_names_give_the_same_plan() {
        fn call(v: &mut Value, names: &[&str]) {
            match v {
                Value::String(text) => {
                    if let Some(k) = names.iter().position(|n| n == text) {
                        *text = format!("{} and more", names.len() - k);
                    }
                }
                Value::Array(all) => all.iter_mut().for_each(|v| call(v, names)),
                Value::Object(all) => all.values_mut().for_each(|v| call(v, names)),
                _ => {}
            }
        }
        for good in by_hand() {
            let mut own = again(&good, &Rules::all()).unwrap();
            let mut other = good;
            let names = ["a", "b", "c", "d", "l", "r", "s", "u", "v", "w", "x", "y", "z"];
            call(&mut other, &names);
            let other = again(&other, &Rules::all()).unwrap();
            assert_ne!(own, other);
            call(&mut own, &names);
            assert_eq!(own, other);
        }
    }

    fn good_proofs() -> Vec<Value> {
        let mut all = by_hand().to_vec();
        let coins = |a: Rational, b: Rational| Expr::beside(vec![coin("a", a).unwrap(), coin("b", b).unwrap()]).unwrap();
        all.push(planned(coins(r(3, 5), r(3, 7)), &["a"]).unwrap());
        all.push(planned(coins(r(3, 5), r(3, 7)), &["b", "a"]).unwrap());
        // a gate that reads an input and a hidden coin, and an output that is the input itself
        let (i, h, y) = (wire("i", &["low", "mid", "high"]).unwrap(), bit("h"), bit("y"));
        let rows: Vec<Vec<Rational>> = (1..=6).map(|k| vec![r(k, 7), r(7 - k, 7)]).collect();
        let gate = Expr::then(vec![
            Expr::beside(vec![
                Expr::pick(std::slice::from_ref(&i), &[("same", "i"), ("i", "i")]).unwrap(),
                Expr::state(&h, &[r(1, 4), r(3, 4)]).unwrap(),
            ])
            .unwrap(),
            Expr::beside(vec![
                Expr::identity(&[wire("same", &["low", "mid", "high"]).unwrap()]).unwrap(),
                Expr::table(&[i, h], &[y], &rows).unwrap(),
            ])
            .unwrap(),
        ]);
        let gate = gate.unwrap();
        all.push(planned(gate.clone(), &["y"]).unwrap());
        all.push(planned(gate, &["y", "same"]).unwrap());
        // the two larger proofs that were written by hand, as the planner does them
        for (k, rules) in [(1, Rules::all()), (1, Rules::all().without(Rule::SumEarly)), (2, Rules::all()), (2, Rules::all().without(Rule::Fuse))] {
            all.push(again(&all[k], &rules).unwrap());
        }
        all
    }

    #[test]
    fn every_single_change_is_noticed_or_does_no_harm() {
        let (mut tried, mut right, mut missed) = (0, 0, BTreeSet::new());
        for good in good_proofs() {
            assert!(matches!(replay(&good), Verdict::Accepted(_)), "{:?}", replay(&good));
            let mut all = vec![];
            changes(&good, String::new(), &good, &mut all);
            for (place, what, proof) in all {
                tried += 1;
                match replay(&proof) {
                    Verdict::Rejected(_) => {}
                    Verdict::Unsupported(why) => panic!("{place}, {what}: not checked: {why}"),
                    Verdict::Accepted(_) => {
                        // a proof about another model or other points can be right too, if the
                        // change is in a part that nobody needs: `verify DIR` looks at the sums
                        let other = place.starts_with("/model") || place.starts_with("/answer/points/points");
                        if !harmless(&place, what) && !other {
                            missed.insert((place.clone(), what));
                        }
                        let truth = truth(&proof).unwrap_or_else(|why| panic!("{place}, {what}: accepted, but {why}"));
                        assert_eq!(what_follows(&proof).unwrap(), truth, "{place}, {what}");
                        right += 1;
                    }
                }
            }
        }
        println!("{tried} changes, {right} of them do no harm and were accepted");
        assert!(missed.is_empty(), "{missed:#?}");
        assert!(tried > 5_000 && right > 0);
    }

    // ------------------------------------------------------------ plans made up at random

    fn chances(rng: &mut ChaCha8Rng, n: usize) -> Vec<Rational> {
        let parts: Vec<i64> = (0..n).map(|_| rng.random_range(0..5)).collect();
        match parts.iter().sum::<i64>() {
            0 => (0..n).map(|k| rat_int(i64::from(k == 0))).collect(),
            all => parts.iter().map(|&p| r(p, all)).collect(),
        }
    }

    fn some_table(rng: &mut ChaCha8Rng, from: &[Wire], to: &[Wire]) -> Expr {
        let points = |wires: &[Wire]| wires.iter().map(|w| w.size()).product::<usize>();
        let rows: Vec<_> = (0..points(from)).map(|_| chances(rng, points(to))).collect();
        Expr::table(from, to, &rows).unwrap()
    }

    /// A small model with copies, hidden wires, dead parts and steps that are repeated.
    fn some_model(rng: &mut ChaCha8Rng) -> Expr {
        let mut count = 0;
        let mut new = |rng: &mut ChaCha8Rng| {
            count += 1;
            wire(&format!("w{count}"), if rng.random_bool(0.2) { &["0", "1", "2"] } else { &["0", "1"] }).unwrap()
        };
        let mut now: Vec<Wire> = (0..rng.random_range(0..=1)).map(|_| new(rng)).collect();
        let mut steps = vec![Expr::identity(&now).unwrap()];
        for turn in 0..rng.random_range(3..=6) {
            let k = rng.random_range(0..now.len().max(1));
            let wide = rng.random_range(1..=2).min(now.len().saturating_sub(k));
            let kind = if now.is_empty() || turn == 0 { 0 } else { rng.random_range(0..5) };
            let (from, to): (Vec<Wire>, Expr) = match kind {
                0 | 1 if now.len() < 4 => {
                    let to = new(rng);
                    (vec![], some_table(rng, &[], &[to]))
                }
                0..=2 => {
                    let from = now[k..k + wide].to_vec();
                    let to: Vec<Wire> = (0..rng.random_range(1..=wide)).map(|_| new(rng)).collect();
                    (from.clone(), some_table(rng, &from, &to))
                }
                3 => {
                    let picks: Vec<(String, String)> =
                        (0..rng.random_range(1..=3)).map(|_| (new(rng).name(), now[rng.random_range(0..now.len())].name())).collect();
                    let picks: Vec<(&str, &str)> = picks.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
                    let expr = Expr::pick(&now, &picks).unwrap();
                    now = expr.to().to_vec();
                    steps.push(expr);
                    continue;
                }
                _ => {
                    let from = now[k..k + wide].to_vec();
                    let mut body = vec![some_table(rng, &from, &from)];
                    if wide == 2 && rng.random_bool(0.5) {
                        // one wire of the state changes, and the other stays as it is
                        let (a, b) = (some_table(rng, &from[..1], &from[..1]), Expr::identity(&from[1..]).unwrap());
                        body = vec![Expr::beside(vec![a, b]).unwrap()];
                    }
                    (from, Expr::repeat(Expr::then(body).unwrap(), rng.random_range(0..=6)).unwrap())
                }
            };
            let after = now.split_off(k + from.len());
            now.truncate(k);
            let sides = [Expr::identity(&now).unwrap(), to.clone(), Expr::identity(&after).unwrap()];
            now = [&now[..], to.to(), &after].concat();
            steps.push(Expr::beside(sides.to_vec()).unwrap());
        }
        Expr::then(steps).unwrap()
    }

    /// A plan that is put together with little care, and steps that say what it does. With
    /// `slips`, it now and then leaves out what is needed or adds a wire up too early.
    fn some_plan(rng: &mut ChaCha8Rng, flat: &Flat, outputs: &[(String, usize)], within: &[usize], slips: f64, steps: &mut Vec<Value>) -> Value {
        let mut needed: BTreeSet<usize> = outputs.iter().map(|o| o.1).collect();
        let mut kept = vec![];
        for (k, node) in flat.nodes.iter().enumerate().rev() {
            let wanted = node.to.iter().any(|w| needed.contains(w));
            if wanted != rng.random_bool(slips / 3.0) || (!wanted && rng.random_bool(0.2)) {
                needed.extend(&node.from);
                kept.push(k);
            }
        }
        let stays = |w: usize| w < flat.inputs || outputs.iter().any(|o| o.1 == w);
        let (mut make, mut early): (Vec<Value>, Vec<(usize, Vec<usize>)>) = (vec![], vec![]);
        // the tables that are not used yet, and the steps that are not done yet
        let mut open: Vec<(usize, Vec<usize>)> = vec![];
        let mut waiting: Vec<usize> = vec![];
        let first = |wires: &mut dyn Iterator<Item = usize>| {
            wires.fold(vec![], |mut all: Vec<usize>, w| {
                if all.contains(&w) {
                    all
                } else {
                    all.push(w);
                    all
                }
            })
        };
        for &k in &kept {
            if let What::Repeat(..) = flat.nodes[k].what {
                waiting.push(k);
            } else {
                let over = first(&mut flat.nodes[k].from.iter().chain(&flat.nodes[k].to).copied());
                make.push(json!({ "node": { "node": k, "over": over } }));
                open.push((make.len() - 1, over));
            }
        }
        let mut squared = vec![];
        loop {
            let done = waiting.is_empty() && (open.len() <= 1 || rng.random_bool(0.3));
            let repeat = !waiting.is_empty() && rng.random_bool(0.6);
            let mut used: Vec<(usize, Vec<usize>)> = vec![];
            let take = if done {
                open.len()
            } else if repeat {
                rng.random_range(0..=open.len().min(1))
            } else {
                rng.random_range(0..=open.len().min(3))
            };
            for _ in 0..take {
                let k = rng.random_range(0..open.len());
                used.push(open.remove(k));
            }
            let node = waiting.last().copied().filter(|_| repeat);
            // steps cannot start from a table that has where they end
            if used.iter().any(|u| node.is_some_and(|k| flat.nodes[k].to.iter().any(|w| u.1.contains(w)))) {
                open.append(&mut used);
            }
            let have: BTreeSet<usize> = used.iter().flat_map(|u| u.1.clone()).collect();
            let reads = |w: usize| node.is_none_or(|k| flat.nodes[k].from.contains(&w));
            let left = |w: usize| {
                open.iter().any(|t| t.1.contains(&w))
                    || waiting.iter().any(|&k| Some(k) != node && flat.nodes[k].from.iter().chain(&flat.nodes[k].to).any(|&v| v == w))
            };
            let mut sum = vec![];
            for &w in have.iter().filter(|&&w| reads(w)) {
                let may = !stays(w) && !left(w);
                if if may { done || rng.random_bool(0.8) } else { rng.random_bool(slips / 4.0) } {
                    sum.push(w);
                }
            }
            for &w in &sum {
                early.push((w, used.iter().filter(|u| u.1.contains(&w)).map(|u| u.0).collect()));
            }
            let tables: Vec<usize> = used.iter().map(|u| u.0).collect();
            let over: Vec<usize>;
            if let Some(k) = node {
                waiting.pop();
                let What::Repeat(body, times) = &flat.nodes[k].what else { unreachable!() };
                let inner = body.flat();
                let ends: Vec<(String, usize)> = body.to().iter().map(|w| w.name()).zip(inner.outputs.iter().copied()).collect();
                let plan = some_plan(rng, &inner, &ends, &[within, &[k]].concat(), slips / 2.0, steps);
                let from = used.first().map(|u| u.1.clone()).unwrap_or_default();
                over = first(&mut from.iter().chain(&flat.nodes[k].from).chain(&flat.nodes[k].to).copied())
                    .into_iter()
                    .filter(|w| !sum.contains(w))
                    .collect();
                let points = |wires: &mut dyn Iterator<Item = usize>| wires.map(|w| flat.wires[w].size() as u64).product::<u64>();
                let s = points(&mut flat.nodes[k].to.iter().copied());
                let rows = points(&mut over.iter().copied().filter(|w| !flat.nodes[k].to.contains(w)));
                let carried = u64::from(!tables.is_empty());
                let (slow, fast) = (
                    rows * s * s * (times + carried).saturating_sub(1),
                    (*times > 1).then(|| s * s * s * u64::from(times.ilog2() + times.count_ones() - 1) + carried * rows * s * s),
                );
                let square = fast.is_some_and(|fast| fast <= slow) && rng.random_bool(0.5);
                if square {
                    squared.push((k, *times, slow - fast.unwrap_or(0)));
                }
                make.push(json!({ "repeat": { "node": k, "method": if square { "square" } else { "one_by_one" }, "body": plan, "onto": tables.first(), "sum": sum, "over": over } }));
            } else {
                over = have.into_iter().filter(|w| !sum.contains(w)).collect();
                make.push(json!({ "combine": { "tables": tables, "sum": sum, "over": over } }));
            }
            open.push((make.len() - 1, over));
            if done {
                early.retain(|(w, _)| !sum.contains(w));
                break;
            }
        }
        let mut say = |rule: &str, nodes: Vec<usize>, wires: Vec<usize>, premises: Vec<Value>, saves: Value| {
            steps.push(json!({ "rule": rule, "within": within, "nodes": nodes, "wires": wires, "units": [], "premises": premises, "saves": saves }));
        };
        let dropped: Vec<usize> = (0..flat.nodes.len()).filter(|k| !kept.contains(k)).collect();
        if !dropped.is_empty() {
            let wires: Vec<usize> = dropped.iter().flat_map(|&k| flat.nodes[k].to.clone()).collect();
            let why = dropped
                .iter()
                .map(|k| json!({ "normalized": { "node": k } }))
                .chain(wires.iter().map(|w| json!({ "unused": { "wire": w } })))
                .collect();
            say("drop_unused", dropped, wires, why, Value::Null);
        }
        for (w, tables) in early {
            say("sum_early", vec![], vec![w], vec![json!({ "last_use": { "wire": w, "tables": tables } })], Value::Null);
        }
        for (k, times, saves) in squared {
            say("square", vec![k], vec![], vec![json!({ "same_every_time": { "node": k, "times": times } })], json!(saves.to_string()));
        }
        let last = &open[0].1;
        let inputs: Vec<usize> = (0..flat.inputs).filter(|w| last.contains(w) || outputs.iter().any(|o| o.1 == *w)).collect();
        json!({ "make": make, "inputs": inputs, "outputs": outputs })
    }

    fn proof(model: Value, question: Value, steps: Vec<Value>, body: Value, answer: Value) -> Value {
        let nothing = json!(crate::plan::Estimate::default());
        let plan = json!({ "question": question, "rules": Rules::all(), "steps": steps, "declined": [], "body": body, "estimate": nothing, "no_rules": nothing, "observed": null });
        json!({ "format": "compile_exactly/1", "model": model, "question": question, "plan": plan, "answer": answer })
    }

    /// The planner's own proof for this, with some rules off, is accepted and says the truth.
    fn planner_is_right(rng: &mut ChaCha8Rng, model: &Model, question: &Question, points: &[Vec<Rational>]) {
        let rules = Rule::ALL.into_iter().fold(Rules::all(), |rules, r| if rng.random_bool(0.2) { rules.without(r) } else { rules });
        let proof = prove(model, question, &rules, &Limits::default(), points).unwrap();
        assert!(matches!(replay(&proof), Verdict::Accepted(_)), "{:?}: {proof}", replay(&proof));
        let truth = truth(&proof).unwrap_or_else(|why| panic!("{why}: {proof}"));
        assert_eq!(what_follows(&proof).unwrap(), truth, "{proof}");
    }

    /// The costs and the answer are not looked at here, as they could be made to fit.
    #[test]
    fn finite_plans_made_up_at_random_are_right_if_they_are_accepted() {
        let rng = &mut ChaCha8Rng::seed_from_u64(7);
        let limits = Limits::default();
        let (mut accepted, mut rejected, mut wrong, mut long) = (0, 0, 0, 0);
        for turn in 0..3_000 {
            let expr = some_model(rng);
            let mut names: Vec<String> = expr.to().iter().map(|w| w.name()).collect();
            while names.len() > 1 && rng.random_bool(0.5) {
                names.remove(rng.random_range(0..names.len()));
            }
            names.reverse();
            let question = Question::about(&names.iter().map(String::as_str).collect::<Vec<_>>());
            let flat = expr.flat();
            let outputs: Vec<(String, usize)> = names.iter().cloned().zip(expr.places(&question).unwrap().iter().map(|&k| flat.outputs[k])).collect();
            planner_is_right(rng, &Model::Finite(expr.clone()), &question, &[]);
            let mut steps = vec![];
            let body = some_plan(rng, &flat, &outputs, &[], if turn % 2 == 0 { 0.0 } else { 0.4 }, &mut steps);
            let inputs: Vec<Named> = body["inputs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|w| w.as_u64().unwrap() as usize)
                .map(|w| Named { name: flat.wires[w].name(), labels: (0..flat.wires[w].size()).map(|i| flat.wires[w].label(i)).collect() })
                .collect();
            let want = expr.eager_answer(&expr.eager(&limits).unwrap(), &question).unwrap();
            let Answer::Table { outputs: named, .. } = &want else { unreachable!() };
            let proof = proof(Model::Finite(expr.clone()).to_json(), json!(question), steps, json!({ "finite": body }), json!(null));
            // what the plan gives if it is run without a check
            let plan = Plan::deserialize(&proof["plan"]).unwrap();
            let run = || finite::ready(&expr, &plan, &limits).and_then(|ready| ready.run(&mut ()));
            match what_follows(&proof) {
                Ok(rows) => {
                    accepted += 1;
                    let got = Answer::Table { inputs, outputs: named.clone(), rows: crate::plan::q(&rows) };
                    assert_eq!(want.differs(&got), None, "turn {turn}: {proof}");
                    match run() {
                        Ok(ran) => assert_eq!(want.differs(&ran), None, "turn {turn}: {proof}"),
                        Err(why) => assert_eq!(why.code, Code::Unsupported, "turn {turn}: {why}"),
                    }
                    long += usize::from(proof.to_string().contains("\"repeat\":{\"body\":{\"inputs\""));
                }
                Err(Verdict::Rejected(why)) => {
                    assert!(turn % 2 == 1, "turn {turn}: a careful plan was rejected: {why}: {proof}");
                    rejected += 1;
                    // a wire that is there and should not be makes this break, so only look at some
                    let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run));
                    wrong += usize::from(!matches!(ran, Ok(Ok(ran)) if want.differs(&ran).is_none()));
                }
                Err(other) => panic!("turn {turn}: {other:?}"),
            }
        }
        println!("{accepted} accepted, {long} of them with a `repeat`; {rejected} rejected, {wrong} of them give no or a wrong answer");
        assert!(accepted > 1_500 && long > 200 && rejected > 200 && wrong > 100);
    }

    #[test]
    fn network_plans_made_up_at_random_are_right_if_they_are_accepted() {
        let rng = &mut ChaCha8Rng::seed_from_u64(8);
        let (mut accepted, mut rejected, mut wrong, mut joined) = (0, 0, 0, 0);
        for turn in 0..3_000 {
            let widths: Vec<usize> = (0..rng.random_range(2..=5)).map(|_| rng.random_range(1..=4)).collect();
            let number = |rng: &mut ChaCha8Rng| if rng.random_bool(0.3) { rat_zero() } else { r(rng.random_range(-4..=4), rng.random_range(1..=3)) };
            let layers: Vec<Layer> = widths
                .windows(2)
                .map(|w| {
                    (
                        (0..w[1]).map(|_| (0..w[0]).map(|_| number(rng)).collect()).collect(),
                        (0..w[1]).map(|_| number(rng) * rat_int(rng.random_range(1..=4))).collect(),
                    )
                })
                .collect();
            let names = |letter: &str, n: usize| (0..n).map(|k| format!("{letter}{k}")).collect::<Vec<_>>();
            let (from, to) = (names("x", widths[0]), names("y", widths[widths.len() - 1]));
            let short = |names: &[String]| names.iter().map(String::clone).collect::<Vec<_>>();
            let net = Net::new(
                &short(&from).iter().map(String::as_str).collect::<Vec<_>>(),
                &short(&to).iter().map(String::as_str).collect::<Vec<_>>(),
                &layers,
            )
            .unwrap();
            let ranges: Vec<(Rational, Rational)> = (0..widths[0])
                .map(|_| {
                    let low = number(rng);
                    (low.clone(), low + r(rng.random_range(0..=6), 2))
                })
                .collect();
            let wanted = rng.random_range(0..to.len());
            let question = Question::within(&[&to[wanted]], &ranges);

            // the bounds, by trying both ends of each input of a unit
            let mut before = ranges.clone();
            let mut bounds = vec![];
            for (weights, plus) in &layers {
                let end = |row: &Vec<Rational>, plus: &Rational, high: bool| {
                    let ends = row.iter().zip(&before).map(|(w, (a, b))| if high { (w * a).max(w * b) } else { (w * a).min(w * b) });
                    ends.sum::<Rational>() + plus
                };
                let here: Vec<(Rational, Rational)> = weights.iter().zip(plus).map(|(row, b)| (end(row, b, false), end(row, b, true))).collect();
                before = here.iter().map(|(a, b)| (a.clone().max(rat_zero()), b.clone().max(rat_zero()))).collect();
                bounds.push(here);
            }

            // 0 bent, 1 without max(0, x), 2 dead, 3 without a path
            let (last, slips) = (layers.len() - 1, if turn % 2 == 0 { 0.0 } else { 0.15 });
            let mut kinds: Vec<Vec<u8>> = vec![vec![]; layers.len()];
            let mut steps = vec![];
            for l in (0..=last).rev() {
                let mut premises: Vec<Vec<Value>> = vec![vec![]; 4];
                let mut units: Vec<Vec<(usize, usize)>> = vec![vec![]; 4];
                for u in 0..widths[l + 1] {
                    let path =
                        if l == last { u == wanted } else { (0..widths[l + 2]).any(|v| kinds[l + 1][v] < 2 && layers[l + 1].0[v][u] != rat_zero()) };
                    let (low, high) = &bounds[l][u];
                    let mut fit = vec![u8::from(l == last)];
                    fit.extend((!path).then_some(3));
                    fit.extend((l < last && *high <= rat_zero()).then_some(2));
                    fit.extend((l < last && *low >= rat_zero()).then_some(1));
                    let mut kind = fit[if rng.random_bool(0.8) { fit.len() - 1 } else { rng.random_range(0..fit.len()) }];
                    if rng.random_bool(slips) {
                        kind = if l == last { 3 } else { rng.random_range(1..=3) };
                    }
                    kinds[l].push(kind);
                    if l < last || kind == 3 {
                        units[kind as usize].push((l, u));
                        premises[kind as usize].push(match kind {
                            1 => json!({ "at_least_zero": { "layer": l, "unit": u, "lower": low.to_string() } }),
                            2 => json!({ "at_most_zero": { "layer": l, "unit": u, "upper": high.to_string() } }),
                            _ => json!({ "no_path": { "layer": l, "unit": u } }),
                        });
                    }
                }
                for (kind, rule) in [(3, "slice_outputs"), (2, "drop_dead"), (1, "keep_linear")] {
                    if units[kind].is_empty() {
                        continue;
                    }
                    let into: usize = units[kind].iter().map(|&(l, u)| layers[l].0[u].iter().filter(|w| **w != rat_zero()).count()).sum();
                    let saves = if kind == 1 { Value::Null } else { json!(Size::of(into)) };
                    steps.push(json!({ "rule": rule, "within": [], "nodes": [], "wires": [], "units": units[kind], "premises": premises[kind], "saves": saves }));
                }
                if l < last && rng.random_bool(if kinds[l].contains(&0) { slips } else { 0.7 }) {
                    let units: Vec<(usize, usize)> = (0..widths[l + 1]).filter(|&u| kinds[l][u] < 2).map(|u| (l, u)).collect();
                    steps.push(json!({ "rule": "fuse", "within": [], "nodes": [], "wires": [], "units": units, "premises": [{ "no_bend": { "layer": l } }], "saves": null }));
                }
            }
            let mut points: Vec<Vec<Rational>> = (0..1usize << widths[0])
                .map(|c| ranges.iter().enumerate().map(|(k, (a, b))| if c >> k & 1 == 1 { b.clone() } else { a.clone() }).collect())
                .collect();
            points.extend((0..8).map(|_| ranges.iter().map(|(a, b)| a + (b - a) * r(rng.random_range(0..=12), 12)).collect()));
            planner_is_right(rng, &Model::Network(net.clone()), &question, &points);
            let truth: Vec<Vec<Rational>> = points.iter().map(|x| vec![net.network.at(x).unwrap()[wanted].clone()]).collect();
            // what the kinds of the units make of the network, before anything is joined
            let made = |x: &Vec<Rational>| {
                let mut x = x.clone();
                for (l, (weights, plus)) in layers.iter().enumerate() {
                    let sums: Vec<Rational> =
                        weights.iter().zip(plus).map(|(row, b)| row.iter().zip(&x).map(|(w, x)| w * x).sum::<Rational>() + b).collect();
                    x = sums
                        .into_iter()
                        .zip(&kinds[l])
                        .map(|(v, kind)| match kind {
                            0 => v.max(rat_zero()),
                            1 => v,
                            _ => rat_zero(),
                        })
                        .collect();
                }
                vec![x[wanted].clone()]
            };
            let bounds: Vec<Vec<(Q, Q)>> = bounds.into_iter().map(|l| l.into_iter().map(|(a, b)| (Q(a), Q(b))).collect()).collect();
            let body = json!({ "network": { "bounds": bounds, "layers": [], "outputs": [] } });
            let any_joined = steps.iter().any(|s| s["rule"] == "fuse");
            let proof = proof(
                Model::Network(net.clone()).to_json(),
                json!(question),
                steps,
                body,
                json!({ "points": { "outputs": [], "points": crate::plan::q(&points), "values": [] } }),
            );
            match what_follows(&proof) {
                Ok(values) => {
                    accepted += 1;
                    joined += usize::from(any_joined);
                    assert_eq!(values, truth, "turn {turn}: {proof}");
                }
                Err(Verdict::Rejected(why)) => {
                    assert!(turn % 2 == 1, "turn {turn}: a careful plan was rejected: {why}: {proof}");
                    rejected += 1;
                    wrong += usize::from(points.iter().map(made).collect::<Vec<_>>() != truth);
                }
                Err(other) => panic!("turn {turn}: {other:?}"),
            }
        }
        println!(
            "{accepted} accepted, {joined} of them with layers that were joined; {rejected} rejected, {wrong} of them give a wrong number at a point"
        );
        assert!(accepted > 1_500 && joined > 500 && rejected > 300 && wrong > 100);
    }
}
