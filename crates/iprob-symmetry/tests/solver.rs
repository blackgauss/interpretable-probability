//! The search for symmetries against slow and simple methods that share no code with it.

use iprob_symmetry::{Axis, Limit, Limits, Moves, Permutation, Partition, PermutationGroup, Relation, SearchResult, Status, automorphisms, solver::refine};
use std::collections::BTreeSet;
use std::time::{Duration, Instant};

type Edges = Vec<(usize, usize, u64)>;

/// A small generator of numbers, so that this needs no other crate.
struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((x ^ (x >> 31)) % n as u64) as usize
    }

    fn shuffled(&mut self, n: usize) -> Vec<usize> {
        let mut out: Vec<usize> = (0..n).collect();
        (1..n).rev().for_each(|i| out.swap(i, self.below(i + 1)));
        out
    }
}

/// Every symmetry, by choosing the image of one point after the other and comparing all pairs so
/// far. It knows nothing of cells.
fn every(relation: &Relation) -> BTreeSet<Vec<usize>> {
    fn go(relation: &Relation, images: &mut Vec<usize>, out: &mut BTreeSet<Vec<usize>>) {
        let i = images.len();
        if i == relation.degree() {
            out.insert(images.clone());
            return;
        }
        for to in 0..relation.degree() {
            let pairs = |(j, &k): (usize, &usize)| relation.color(i, j) == relation.color(to, k) && relation.color(j, i) == relation.color(k, to);
            if !images.contains(&to) && relation.point(i) == relation.point(to) && relation.color(i, i) == relation.color(to, to) && images.iter().enumerate().all(pairs) {
                images.push(to);
                go(relation, images, out);
                images.pop();
            }
        }
    }
    let mut out = BTreeSet::new();
    go(relation, &mut vec![], &mut out);
    out
}

/// Everything that the generators make, by composing until nothing new comes.
fn closure(group: &PermutationGroup) -> BTreeSet<Vec<usize>> {
    let one = Permutation::identity(group.degree());
    let mut out = BTreeSet::from([one.images().to_vec()]);
    let mut open = vec![one];
    while let Some(p) = open.pop() {
        for g in group.generators() {
            let next = g.compose(&p).unwrap();
            if out.insert(next.images().to_vec()) {
                open.push(next);
            }
        }
    }
    out
}

/// The cells as the definition has them: split by all counts at once until nothing changes.
fn cells(relation: &Relation) -> Partition {
    let n = relation.degree();
    let mut now = Partition::by(n, |i| relation.point(i));
    loop {
        let next = Partition::by(n, |i| {
            // Each direction is counted on its own, as in the definition.
            let mut out: Vec<_> = (0..n).map(|j| (now.ids()[j], relation.color(i, j))).collect();
            let mut back: Vec<_> = (0..n).map(|j| (now.ids()[j], relation.color(j, i))).collect();
            out.sort_unstable();
            back.sort_unstable();
            (now.ids()[i], out, back)
        });
        if next == now {
            return now;
        }
        now = next;
    }
}

/// Compare a finished search with the simple methods, and give the number of symmetries.
fn compare(relation: &Relation) -> usize {
    assert_eq!(refine(relation).unwrap(), cells(relation));
    let found = automorphisms(relation, &Limits::default()).unwrap();
    assert_eq!(found.status(), Status::Complete);
    let every = every(relation);
    assert_eq!(closure(found.group()), every);
    let pairs = every.iter().flat_map(|images| images.iter().copied().enumerate());
    assert_eq!(*found.orbits(), Partition::joining(relation.degree(), pairs).unwrap());
    assert!(found.unresolved().is_empty());
    assert!(found.group().generators().len() < relation.degree().max(1), "each generator joins two orbits");
    every.len()
}

fn graph(n: usize, edges: &[(usize, usize)]) -> Relation {
    Relation::new(&vec![0; n], both(edges)).unwrap()
}

fn both(edges: &[(usize, usize)]) -> Edges {
    edges.iter().flat_map(|&(i, j)| [(i, j, 0), (j, i, 0)]).collect()
}

fn ring(start: usize, n: usize) -> Vec<(usize, usize)> {
    (0..n).map(|i| (start + i, start + (i + 1) % n)).collect()
}

fn directed(n: usize, edges: Vec<(usize, usize)>) -> Relation {
    Relation::new(&vec![0; n], edges.into_iter().map(|(i, j)| (i, j, 0))).unwrap()
}

/// Two graphs with 16 points where every point has 6 neighbours and every two points have 2 in
/// common, so that counts tell nothing at first. They are not the same graph.
fn four_by_four(steps: &[(usize, usize)]) -> Vec<(usize, usize)> {
    (0..16).flat_map(|x| steps.iter().map(move |&(a, b)| (x, (x / 4 + a) % 4 * 4 + (x % 4 + b) % 4))).collect()
}
const ROOK: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 0), (2, 0), (3, 0)];
const SHRIKHANDE: [(usize, usize); 6] = [(0, 1), (0, 3), (1, 0), (3, 0), (1, 1), (3, 3)];

#[test]
fn all_relations_on_three_points() {
    // No edge or one of two colors on each of the nine pairs.
    for code in 0..3u64.pow(9) {
        let edges = (0..9).map(|k| (k / 3, k % 3, code / 3u64.pow(k as u32) % 3)).filter(|e| e.2 > 0);
        compare(&Relation::new(&[0; 3], edges).unwrap());
    }
}

#[test]
fn random_relations() {
    let mut random = Random(1);
    let (mut some, mut none) = (0, 0);
    for round in 0..3000 {
        let n = random.below(8);
        // Pairs that some random permutations take to each other get the same value, so there is
        // often something to find. Few colors make more symmetries than were put in.
        let moves: Vec<_> = (0..round % 3).map(|_| random.shuffled(n)).collect();
        let pairs = moves.iter().flat_map(|p| (0..n * n).map(|x| (x, p[x / n.max(1)] * n + p[x % n.max(1)])));
        let blocks = Partition::joining(n * n, pairs).unwrap();
        let kinds = 1 + random.below(3);
        let value: Vec<usize> = (0..blocks.blocks()).map(|_| random.below(kinds + 1)).collect();
        let points: Vec<usize> = if round % 4 == 0 { (0..n).map(|_| random.below(2)).collect() } else { vec![0; n] };
        let edges = (0..n * n).map(|x| (x / n, x % n, value[blocks.ids()[x]])).filter(|e| e.2 > 0);
        if compare(&Relation::new(&points, edges).unwrap()) > 1 { some += 1 } else { none += 1 }
    }
    assert!(some > 500 && none > 500, "{some} with and {none} without");
}

#[test]
fn uniform_relations_have_every_permutation() {
    for (n, count) in [(0, 1), (1, 1), (2, 2), (5, 120), (7, 5040)] {
        let all = |value: u64| (0..n * n).map(move |x| (x / n, x % n, value));
        assert_eq!(compare(&Relation::new(&vec![0; n], Edges::new()).unwrap()), count);
        assert_eq!(compare(&Relation::new(&vec![0; n], all(3)).unwrap()), count);
        assert_eq!(compare(&Relation::new(&vec![0; n], all(3).filter(|e| e.0 != e.1)).unwrap()), count);
    }
    // More than could be listed. Neighbours in the order of the points can all be exchanged.
    let large = Relation::new(&[0; 60], (0..3600).map(|x| (x / 60, x % 60, 1))).unwrap();
    let found = automorphisms(&large, &Limits::default()).unwrap();
    assert_eq!((found.status(), found.orbits().blocks(), found.group().generators().len()), (Status::Complete, 1, 59));
}

#[test]
fn repeated_and_unequal_weights() {
    // One weight on three edges out of four points, and another on the rest.
    let weight = |i: usize, j: usize| u64::from(i.min(j) == 0);
    let star = (0..16).map(|x| (x / 4, x % 4, weight(x / 4, x % 4)));
    assert_eq!(compare(&Relation::new(&[0; 4], star).unwrap()), 6);
    // All weights are different, so nothing can move.
    assert_eq!(compare(&Relation::new(&[0; 4], (0..16).map(|x| (x / 4, x % 4, x))).unwrap()), 1);
    // A ring of six with the weights 1 2 1 2 1 2, and with 1 2 3 1 2 3.
    let weighted = |weights: &[u64]| {
        let edges = ring(0, 6).into_iter().enumerate().flat_map(|(k, (i, j))| [(i, j, weights[k % weights.len()]), (j, i, weights[k % weights.len()])]);
        compare(&Relation::new(&[0; 6], edges).unwrap())
    };
    assert_eq!((weighted(&[1]), weighted(&[1, 2]), weighted(&[1, 2, 3])), (12, 6, 2));
    // Exact fractions are compared as they are. A third is not 0.333.
    let thirds = |other: (i64, i64)| compare(&Relation::new(&[0; 2], [(0, 1, (1, 3)), (1, 0, other)]).unwrap());
    assert_eq!((thirds((1, 3)), thirds((333, 1000))), (2, 1));
}

#[test]
fn a_table_of_weights_moves_rows_and_columns_apart() {
    let rows = [vec![1, 1, 2], vec![1, 1, 2], vec![2, 2, 1]];
    let found = |moves: &Moves| compare(&Relation::table(&rows, moves).unwrap());
    assert_eq!(found(&Moves::Separate { rows: Axis::Free, columns: Axis::Free }), 4);
    assert_eq!(found(&Moves::Separate { rows: Axis::Fixed, columns: Axis::Free }), 2);
    assert_eq!(found(&Moves::Separate { rows: Axis::Fixed, columns: Axis::Within(&[0, 1, 1]) }), 1);
}

#[test]
fn rings_with_and_without_direction() {
    for n in 3..12 {
        assert_eq!(compare(&directed(n, ring(0, n))), n);
        assert_eq!(compare(&graph(n, &ring(0, n))), 2 * n);
        // An edge each way, but of different colors, is still a direction.
        let two = ring(0, n).into_iter().flat_map(|(i, j)| [(i, j, 1), (j, i, 2)]);
        assert_eq!(compare(&Relation::new(&vec![0; n], two).unwrap()), n);
    }
    // One loop, or one point of another color, leaves only the reflection through it.
    let marked = both(&ring(0, 6)).into_iter().chain([(2, 2, 0)]);
    assert_eq!(compare(&Relation::new(&[0; 6], marked).unwrap()), 2);
    assert_eq!(compare(&Relation::new(&[0, 0, 1, 0, 0, 0], both(&ring(0, 6))).unwrap()), 2);
}

#[test]
fn a_stable_cell_is_not_an_orbit() {
    let two = [ring(0, 3), ring(3, 4)].concat();
    for (relation, count) in [(directed(7, two.clone()), 12), (graph(7, &two), 48)] {
        assert_eq!(refine(&relation).unwrap().blocks(), 1);
        assert_eq!(compare(&relation), count);
        assert_eq!(automorphisms(&relation, &Limits::default()).unwrap().orbits().members(), [vec![0, 1, 2], vec![3, 4, 5, 6]]);
    }
    // Two rings of the same length can be exchanged, and the third one cannot.
    let three = graph(10, &[ring(0, 3), ring(3, 4), ring(7, 3)].concat());
    assert_eq!(compare(&three), 6 * 6 * 2 * 8);
    assert_eq!(automorphisms(&three, &Limits::default()).unwrap().orbits().members(), [vec![0, 1, 2, 7, 8, 9], vec![3, 4, 5, 6]]);
}

#[test]
fn graphs_without_symmetry() {
    // The smallest ones have six points.
    assert_eq!(compare(&graph(6, &[(0, 1), (1, 2), (2, 3), (3, 4), (1, 5), (2, 5)])), 1);
    // The Frucht graph: every point has three neighbours, so there is one cell, and still nothing
    // can move. A ring of twelve, and one more edge at each point.
    let jumps = [-5i32, -2, -4, 2, 5, -2, 2, 5, -2, -5, 4, 2];
    let more: Vec<_> = (0..12).map(|i| (i, (i as i32 + jumps[i]).rem_euclid(12) as usize)).filter(|(i, j)| i < j).collect();
    let frucht = graph(12, &[ring(0, 12), more].concat());
    assert!((0..12).all(|i| frucht.from(i).len() == 3));
    assert_eq!(refine(&frucht).unwrap().blocks(), 1);
    assert_eq!(compare(&frucht), 1);
    assert_eq!(automorphisms(&frucht, &Limits::default()).unwrap().orbits().blocks(), 12);
}

#[test]
fn graphs_that_look_alike_from_every_point() {
    let (rook, other) = (four_by_four(&ROOK), four_by_four(&SHRIKHANDE));
    assert_eq!(compare(&directed(16, rook.clone())), 1152);
    assert_eq!(compare(&directed(16, other.clone())), 192);
    // Side by side they are one cell and two orbits. This has 1152 * 192 symmetries.
    for names in [(0..32).collect(), Random(5).shuffled(32)] {
        let edges = rook.iter().copied().chain(other.iter().map(|&(i, j)| (16 + i, 16 + j))).map(|(i, j)| (names[i], names[j]));
        let relation = directed(32, edges.collect());
        assert_eq!(refine(&relation).unwrap().blocks(), 1);
        let found = automorphisms(&relation, &Limits::default()).unwrap();
        assert_eq!((found.status(), found.orbits().blocks()), (Status::Complete, 2));
        assert_eq!(closure(found.group()).len(), 1152 * 192);
    }
}

/// A square of size `n` where each row and each column has every number once, filled at random.
fn latin(random: &mut Random, n: usize) -> Vec<usize> {
    fn fill(random: &mut Random, n: usize, square: &mut Vec<usize>) -> bool {
        let k = square.len();
        if k == n * n {
            return true;
        }
        for number in random.shuffled(n) {
            if (0..k).all(|other| (other / n != k / n && other % n != k % n) || square[other] != number) {
                square.push(number);
                if fill(random, n, square) {
                    return true;
                }
                square.pop();
            }
        }
        false
    }
    let mut square = vec![];
    assert!(fill(random, n, &mut square));
    square
}

#[test]
fn first_choices_that_fail() {
    // Two fields are joined if they share the row, the column or the number. Every field looks the
    // same to the counts. Here the first choice on a lower level often fails although another one
    // works, and leaving points out for a wrong reason would lose symmetries.
    let mut random = Random(11);
    for round in 0..300 {
        let n = 4 + round % 2;
        let square = latin(&mut random, n);
        let joined = |a: usize, b: usize| a != b && (a / n == b / n || a % n == b % n || square[a] == square[b]);
        let edges = (0..n.pow(4)).map(|x| (x / (n * n), x % (n * n))).filter(|&(a, b)| joined(a, b));
        let relation = directed(n * n, edges.collect());
        assert_eq!(refine(&relation).unwrap().blocks(), 1);
        compare(&relation);
    }
}

#[test]
fn names_do_not_matter() {
    let mut random = Random(9);
    for edges in [both(&[ring(0, 3), ring(3, 5)].concat()), ring(0, 8).into_iter().map(|(i, j)| (i, j, 0)).collect(), both(&[(0, 1), (0, 2), (0, 3), (4, 5), (5, 6)])] {
        let before = Relation::new(&[0; 8], edges.clone()).unwrap();
        for _ in 0..20 {
            let names = random.shuffled(8);
            let after = Relation::new(&[0; 8], edges.iter().map(|&(i, j, v)| (names[i], names[j], v))).unwrap();
            assert_eq!(compare(&before), compare(&after));
            let orbits = |r: &Relation| automorphisms(r, &Limits::default()).unwrap().orbits().clone();
            let (one, two) = (orbits(&before), orbits(&after));
            assert_eq!(one, Partition::by(8, |i| two.ids()[names[i]]));
        }
    }
}

#[test]
fn the_states_of_a_chain_move_on_both_axes() {
    // Stay with 1/2, or step to either side on a ring of four with 1/4 each.
    let walk: Vec<Vec<(i64, i64)>> = (0..4usize).map(|i| (0..4).map(|j| [(1, 2), (1, 4), (0, 1), (1, 4)][(j + 4 - i) % 4]).collect()).collect();
    let chain = Relation::table(&walk, &Moves::States(Axis::Free)).unwrap();
    assert_eq!(compare(&chain), 8);
    let found = automorphisms(&chain, &Limits::default()).unwrap();
    for p in found.group().generators() {
        let (rows, columns) = chain.split(p).unwrap();
        assert_eq!(rows, columns);
        assert!((0..16).all(|x| walk[p.image(x / 4)][p.image(x % 4)] == walk[x / 4][x % 4]));
    }
    assert_eq!(compare(&Relation::table(&walk, &Moves::States(Axis::Fixed)).unwrap()), 1);
    assert_eq!(compare(&Relation::table(&walk, &Moves::States(Axis::Within(&[0, 1, 0, 1]))).unwrap()), 4);
    // More to one side than to the other: only turns are left.
    let drift: Vec<Vec<(i64, i64)>> = (0..4usize).map(|i| (0..4).map(|j| [(1, 2), (1, 3), (0, 1), (1, 6)][(j + 4 - i) % 4]).collect()).collect();
    assert_eq!(compare(&Relation::table(&drift, &Moves::States(Axis::Free)).unwrap()), 4);
    // Always go to state 0 or 1, with 1/3 and 2/3. As a plain table all rows can be exchanged. As
    // states of a chain nothing can move.
    let same = vec![vec![(1, 3), (2, 3)]; 2];
    assert_eq!(compare(&Relation::table(&same, &Moves::Separate { rows: Axis::Free, columns: Axis::Free }).unwrap()), 2);
    assert_eq!(compare(&Relation::table(&same, &Moves::States(Axis::Free)).unwrap()), 1);
}

#[test]
fn the_inputs_of_a_function() {
    let count = |f: fn(&[usize]) -> usize| {
        let bits: Vec<Vec<usize>> = (0..16).map(|x| (0..4).map(|k| x >> (3 - k) & 1).collect()).collect();
        let output: Vec<usize> = bits.iter().map(|x| f(x)).collect();
        let table = Relation::table(&bits, &Moves::Separate { rows: Axis::Within(&output), columns: Axis::Free }).unwrap();
        let found = automorphisms(&table, &Limits::default()).unwrap();
        assert_eq!(found.status(), Status::Complete);
        let places: BTreeSet<Vec<usize>> = closure(found.group()).into_iter().map(|images| table.split(&Permutation::new(images).unwrap()).unwrap().1.images().to_vec()).collect();
        // All 24 orders of the inputs, each compared on the full truth table.
        let four = every(&Relation::new(&[0; 4], Edges::new()).unwrap());
        assert_eq!(four.len(), 24);
        let direct = four.into_iter().filter(|p| bits.iter().all(|x| f(x) == f(&Permutation::new(p.clone()).unwrap().apply(x).unwrap())));
        assert_eq!(places, direct.collect());
        places.len()
    };
    assert_eq!(count(|x| x[0] ^ x[1] ^ x[2] ^ x[3]), 24);
    assert_eq!(count(|x| (x[0] & x[1]) | (x[2] & x[3])), 8);
    // The parity of three bits, with a fourth that does nothing: that one cannot change places.
    assert_eq!(count(|x| x[0] ^ x[1] ^ x[2]), 6);
    assert_eq!(count(|x| (x[0] & (1 - x[1])) | (x[2] & x[3])), 2);
}

/// What must hold for any result, finished or not.
fn honest(relation: &Relation, found: &SearchResult, full: &SearchResult) {
    found.group().generators().iter().for_each(|p| relation.check(p).unwrap());
    assert!(found.orbits().refines(full.orbits()).unwrap());
    // Orbits outside the unresolved cells are the true ones.
    let open: BTreeSet<usize> = found.unresolved().iter().flatten().copied().collect();
    for (i, j) in (0..relation.degree()).flat_map(|i| (0..i).map(move |j| (i, j))) {
        if !open.contains(&i) || !open.contains(&j) {
            assert_eq!(found.orbits().ids()[i] == found.orbits().ids()[j], full.orbits().ids()[i] == full.orbits().ids()[j]);
        }
    }
}

#[test]
fn a_stopped_search_says_so() {
    let two = graph(7, &[ring(0, 3), ring(3, 4)].concat());
    let uniform = Relation::new(&[0; 7], Edges::new()).unwrap();
    let alike = directed(16, four_by_four(&SHRIKHANDE));
    let colored = Relation::new(&[0, 0, 1, 1, 1], [(0, 1, 0)]).unwrap();
    for relation in [two, uniform, alike, colored] {
        let full = automorphisms(&relation, &Limits::default()).unwrap();
        assert_eq!(full.status(), Status::Complete);
        for nodes in 0..full.nodes() {
            let part = automorphisms(&relation, &Limits { nodes, ..Limits::default() }).unwrap();
            assert_eq!((part.status(), part.nodes()), (Status::BudgetExhausted(Limit::Nodes), nodes));
            honest(&relation, &part, &full);
        }
        // Exactly as many nodes as are needed are enough.
        assert_eq!(automorphisms(&relation, &Limits { nodes: full.nodes(), ..Limits::default() }).unwrap(), full);
        let part = automorphisms(&relation, &Limits { time: Duration::ZERO, ..Limits::default() }).unwrap();
        assert_eq!(part.status(), Status::BudgetExhausted(Limit::Time));
        honest(&relation, &part, &full);
    }
}

/// Pairs of points, and three pairs at random for each set. A set has one point for each way to
/// take an even number of second points from its pairs. Pairs and sets have colors of their own.
/// A symmetry flips some pairs, an even number in every set, and any such choice is a symmetry.
fn sums(random: &mut Random, pairs: usize, sets: usize) -> (Relation, Vec<Vec<usize>>) {
    let threes: Vec<Vec<usize>> = (0..sets).map(|_| random.shuffled(pairs)[..3].to_vec()).collect();
    let points: Vec<usize> = (0..2 * pairs).map(|i| i / 2).chain((0..4 * sets).map(|i| pairs + i / 4)).collect();
    let edges = threes.iter().enumerate().flat_map(|(k, three)| {
        let ways = [0, 3, 5, 6].into_iter().enumerate();
        ways.flat_map(move |(way, bits)| three.iter().enumerate().map(move |(t, &pair)| (2 * pairs + 4 * k + way, 2 * pair + (bits >> t & 1), ())))
    });
    (Relation::new(&points, edges).unwrap(), threes)
}

#[test]
fn hard_relations_against_linear_equations() {
    // Which choices are even in every set is a question about linear equations over bits. So the
    // number of symmetries is known without any search, on relations with up to 188 points.
    let mut random = Random(3);
    let mut sizes = BTreeSet::new();
    for pairs in [5, 10, 20, 30] {
        for sets in [pairs - 1, pairs, pairs + 2] {
            let (relation, threes) = sums(&mut random, pairs, sets);
            let mut rows: Vec<u64> = threes.iter().map(|three| three.iter().map(|&pair| 1 << pair).sum()).collect();
            let mut rank = 0;
            for bit in 0..pairs {
                let Some(k) = (rank..sets).find(|&k| rows[k] >> bit & 1 == 1) else { continue };
                rows.swap(rank, k);
                let by = rows[rank];
                rows.iter_mut().enumerate().filter(|(k, row)| *k != rank && **row >> bit & 1 == 1).for_each(|(_, row)| *row ^= by);
                rank += 1;
            }
            let found = automorphisms(&relation, &Limits::default()).unwrap();
            assert_eq!(found.status(), Status::Complete);
            assert_eq!(closure(found.group()).len(), 1 << (pairs - rank));
            sizes.insert(pairs - rank);
        }
    }
    assert!(sizes.contains(&0) && sizes.len() > 2, "{sizes:?}");
}

#[test]
fn the_clock_stops_a_long_search() {
    // The number of nodes grows exponentially with the number of pairs. With 80 it was already
    // about eight thousand, and here it is far more than any machine can visit.
    let (relation, _) = sums(&mut Random(4), 250, 252);
    let start = Instant::now();
    let part = automorphisms(&relation, &Limits { nodes: u64::MAX, time: Duration::from_millis(200) }).unwrap();
    assert_eq!(part.status(), Status::BudgetExhausted(Limit::Time));
    assert!(!part.unresolved().is_empty());
    assert!(start.elapsed() < Duration::from_secs(5));
    part.group().generators().iter().for_each(|p| relation.check(p).unwrap());
    let part = automorphisms(&relation, &Limits { nodes: 300, ..Limits::default() }).unwrap();
    assert_eq!((part.status(), part.nodes()), (Status::BudgetExhausted(Limit::Nodes), 300));
}
