//! Train small neural networks on examples, prove that they are as good as any model can
//! be, and see what they learned that the examples do not say.
//!
//!     cargo run --release --example train_a_network

use iprob::{Case, Cut, Extreme, Network, Rational, Regions};

fn main() -> iprob::Result<()> {
    let v = |row: &[i64]| row.iter().map(|&x| Rational::from_integer(x.into())).collect::<Vec<_>>();
    let show = |x: &[Rational]| x.iter().map(Rational::to_string).collect::<Vec<_>>().join(", ");
    let light: Vec<Case> =
        [(0, 0), (0, 1), (1, 0), (1, 1)].iter().map(|&(a, b)| (v(&[a, b]), v(&[a ^ b]))).collect();
    let learn = |units: usize, seed: u64| Network::learn(&["a", "b"], &["light"], &[units], &light, 40, seed);

    println!("A light with two switches is on if exactly one of them is.\n");
    println!("1. How many units does it take?\n");
    println!("  units  error  proved best  starts that got there");
    for units in 1..=4 {
        let learned = learn(units, 1)?;
        let there = learned.starts.iter().filter(|e| **e < 1e-12).count();
        println!("  {units:<5}  {:<5}  {:<11}  {there} of {}", learned.error.to_string(), learned.proved_best(), learned.starts.len());
    }
    println!("\n  A straight line has an error of {}.", learn(1, 1)?.line);

    println!("\n2. Train with 2 units from 30 seeds, and compare what comes out between 0 and 1:\n");
    let zero_to_one = Cut::within(&vec![(v(&[0])[0].clone(), v(&[1])[0].clone()); 2]);
    let mut kinds: Vec<(Regions, usize)> = vec![];
    let mut proved = 0;
    for seed in 0..30 {
        let learned = learn(2, seed)?;
        if !learned.proved_best() {
            continue;
        }
        proved += 1;
        let net = learned.network.regions()?;
        let mut new = true;
        for (kind, times) in &mut kinds {
            if kind.differ(&net, &zero_to_one)?.is_none() {
                *times += 1;
                new = false;
                break;
            }
        }
        if new {
            kinds.push((net, 1));
        }
    }
    println!("  {proved} of 30 are proved best, and they are {} different functions.\n", kinds.len());
    kinds.sort_by_key(|k| std::cmp::Reverse(k.1));
    let middle = [Rational::new(1.into(), 2.into()), Rational::new(1.into(), 2.into())];
    println!("  times  at (1/2, 1/2)  lowest  highest");
    for (net, times) in &kinds {
        let end = |e: Extreme| if let Extreme::Is { value, .. } = e { value.to_string() } else { "none".into() };
        let (low, high) = (end(net.lowest("light", &zero_to_one)?), end(net.highest("light", &zero_to_one)?));
        println!("  {times:<5}  {:<13}  {low:<6}  {high}", show(&net.at(0, &middle)?.1));
    }
    println!("\n3. All that the most common one does:\n\n{}", kinds[0].0.describe());
    Ok(())
}
