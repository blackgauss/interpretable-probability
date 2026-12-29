//! How many causes act together: the order of an arrow.
//!
//! If the chance of every outcome is a sum of terms that each look at one factor of the
//! source, the causes only add up, and the arrow has order 1. If it takes terms that look
//! at two factors, some causes interact, and it has order 2, and so on. An arrow that does
//! not depend on its source has order 0.
//!
//! The order says how much must be known about the causes. For order 1 the chances of each
//! cause on its own are enough, however the causes depend on each other. For order 2 it
//! takes the chances of pairs.
//!
//! Nothing here depends on how common each input is: it is a property of the arrow. It is
//! about chances, not odds, so a [`Logistic`](crate::Logistic) arrow whose inputs do not
//! interact in the odds can still have a high order. For those, see
//! [`interaction`](crate::interaction). To weigh the parts by how common each input is, use
//! [`steps`](crate::steps) with [`Span::patterns`](crate::Span::patterns).
//!
//! ```rust
//! use iprob::{Arrow, Rational, Space};
//! let r = |a: i64| Rational::new(a.into(), 10.into());
//! let device = Space::new("device", &["desktop", "mobile"]).unwrap();
//! let hour = Space::new("hour", &["day", "evening"]).unwrap();
//! let click = Space::new("click", &["yes", "no"]).unwrap();
//! let rows = |both: i64| [1, 4, 3, both].map(|yes| vec![r(yes), r(10 - yes)]);
//!
//! let adds_up = Arrow::new(&device.times(&hour), &click, &rows(6)).unwrap(); // 1 + 2 + 3
//! assert_eq!(adds_up.order().order(), 1);
//! let more = Arrow::new(&device.times(&hour), &click, &rows(8)).unwrap();
//! let order = more.order();
//! assert_eq!(order.order(), 2);
//! assert_eq!(order.groups()[0].extra.as_ref().unwrap().amount, r(2)); // 2 more than adding up
//! ```

use crate::arrow::MAX_ENTRIES;
use crate::{rat_abs, rat_zero, Arrow, Diagram, Rational, Space};
use std::collections::BTreeSet;

/// Which factors of the source act together, as [`Arrow::order`] finds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Order {
    groups: Vec<Group>,
}

/// Factors that act together. The chances cannot be written with smaller groups instead.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Group {
    /// The names of the factors.
    pub causes: Vec<String>,
    /// The largest effect that they have together. `None` if there are more than a million
    /// changes to compare.
    pub extra: Option<Extra>,
}

/// What changing all the causes of a group does, beyond what changing fewer of them does.
///
/// For one cause it is the change in the chance. For two, it is the change from both, less
/// the changes from each on its own. It is the same whatever the other causes are.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Extra {
    /// The outcome whose chance changes.
    pub outcome: String,
    /// The value of each cause before.
    pub from: Vec<String>,
    /// And after.
    pub to: Vec<String>,
    /// By how much. It is negative if the chance goes down, or up by less than adding up says.
    pub amount: Rational,
}

impl Arrow {
    /// How many factors of the source act together, and which. See [`crate::order`].
    ///
    /// It is exact, so the slightest interaction counts. In a table that was filled from
    /// counts there is nearly always one, by luck alone; look at the size of [`Extra`].
    pub fn order(&self) -> Order {
        let from = self.source();
        let sizes: Vec<usize> = (0..from.factors()).map(|k| from.only(k).size()).collect();
        let mut strides = vec![1; sizes.len()];
        for k in (1..sizes.len()).rev() {
            strides[k - 1] = strides[k] * sizes[k];
        }
        // Take away what happens with each factor at its first value. What is left at a
        // point then needs all factors that are not at their first value there.
        let mut found: BTreeSet<Vec<usize>> = BTreeSet::new();
        for y in 0..self.target().size() {
            let mut left: Vec<Rational> = (0..from.size()).map(|x| self.at(x)[y].clone()).collect();
            for (n, by) in sizes.iter().zip(&strides) {
                for x in 0..left.len() {
                    let at = x / by % n;
                    if at > 0 {
                        let first = left[x - at * by].clone();
                        left[x] -= first;
                    }
                }
            }
            for (x, _) in left.iter().enumerate().filter(|(_, v)| **v != rat_zero()) {
                let at = from.split(x);
                found.insert((0..at.len()).filter(|&k| at[k] > 0).collect());
            }
        }
        let groups = largest(found).into_iter().map(|g| self.group(&g, &sizes, &strides)).collect();
        Order { groups }
    }

    fn group(&self, group: &[usize], sizes: &[usize], strides: &[usize]) -> Group {
        let parts: Vec<Space> = group.iter().map(|&k| self.source().only(k)).collect();
        let causes = parts.iter().map(Space::name).collect();
        let pairs: Vec<Vec<(usize, usize)>> =
            group.iter().map(|&k| (0..sizes[k]).flat_map(|b| (0..b).map(move |a| (a, b))).collect()).collect();
        let changes = pairs.iter().fold(self.target().size(), |n, p| n.saturating_mul(p.len()));
        if changes > MAX_ENTRIES {
            return Group { causes, extra: None };
        }
        // the rows at which only these factors move
        let mut rows = vec![0];
        for &k in group {
            rows = rows.iter().flat_map(|r| (0..sizes[k]).map(move |x| r + x * strides[k])).collect();
        }
        let mut best: Option<(Rational, usize, usize)> = None;
        for y in 0..self.target().size() {
            // turn values into changes, one factor at a time; the last factor varies fastest
            let mut table: Vec<Rational> = rows.iter().map(|&r| self.at(r)[y].clone()).collect();
            let mut inner = 1;
            for (pairs, &k) in pairs.iter().zip(group).rev() {
                table = table
                    .chunks(inner * sizes[k])
                    .flat_map(|block| {
                        pairs.iter().flat_map(move |&(a, b)| (0..inner).map(move |i| &block[b * inner + i] - &block[a * inner + i]))
                    })
                    .collect();
                inner *= pairs.len();
            }
            for (at, amount) in table.into_iter().enumerate() {
                // of two equal ones, take the one that goes up
                let bigger = |b: &Rational| (rat_abs(&amount), &amount) > (rat_abs(b), b);
                if best.as_ref().is_none_or(|b| bigger(&b.0)) {
                    best = Some((amount, y, at));
                }
            }
        }
        let extra = best.map(|(amount, y, mut at)| {
            let (mut from, mut to) = (vec![], vec![]);
            for (pairs, part) in pairs.iter().zip(&parts).rev() {
                let (a, b) = pairs[at % pairs.len()];
                at /= pairs.len();
                from.insert(0, part.label(a));
                to.insert(0, part.label(b));
            }
            Extra { outcome: self.target().label(y), from, to, amount }
        });
        Group { causes, extra }
    }
}

/// The sets that are not inside another one, small ones first.
fn largest(mut sets: BTreeSet<Vec<usize>>) -> Vec<Vec<usize>> {
    let mut out: Vec<Vec<usize>> = vec![];
    let mut inside: BTreeSet<Vec<usize>> = BTreeSet::new();
    for size in (1..=sets.iter().map(Vec::len).max().unwrap_or(0)).rev() {
        out.extend(sets.iter().filter(|s| s.len() == size && !inside.contains(*s)).cloned());
        let whole: BTreeSet<Vec<usize>> = sets.iter().filter(|s| s.len() == size).cloned().chain(inside).collect();
        inside = whole
            .iter()
            .flat_map(|s| (0..size).map(move |k| s.iter().enumerate().filter(|(i, _)| *i != k).map(|(_, &v)| v).collect()))
            .collect();
        sets.retain(|s| s.len() < size);
    }
    out.sort_by(|a, b| (a.len(), a).cmp(&(b.len(), b)));
    out
}

impl Order {
    /// The most factors that act together.
    pub fn order(&self) -> usize {
        self.groups.iter().map(|g| g.causes.len()).max().unwrap_or(0)
    }

    /// The groups that act together, small ones first. A smaller group inside one of these is
    /// not listed. A factor that is in none of them does not matter.
    pub fn groups(&self) -> &[Group] {
        &self.groups
    }

    /// The groups as plain text, one to a line.
    pub fn describe(&self) -> String {
        let mut out = format!("Order {}.\n", self.order());
        for group in &self.groups {
            out += &format!("  {}", group.causes.join(" and "));
            if let Some(e) = &group.extra {
                let (verb, word) = if e.amount < rat_zero() { ("takes", "from") } else { ("adds", "to") };
                let beyond = if group.causes.len() > 1 { ", on top of what fewer of them do" } else { "" };
                let (from, to, amount) = (e.from.join(", "), e.to.join(", "), rat_abs(&e.amount));
                out += &format!(": going from {from} to {to} {verb} {amount} {word} the chance of {}{beyond}", e.outcome);
            }
            out += "\n";
        }
        out
    }
}

impl Diagram {
    /// The order of the arrow that makes each variable: which of its direct causes act
    /// together.
    pub fn orders(&self) -> Vec<(String, Order)> {
        self.variables.iter().map(|v| (v.space.name(), v.arrow.order())).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arrow::tests::{r, random, rng};
    use crate::{nearest, rat_int, rat_one, Quantity, Span};
    use rand::Rng;
    use rand_chacha::ChaCha8Rng;

    const NAMES: [&str; 4] = ["a", "b", "c", "d"];

    fn product(sizes: &[usize]) -> Space {
        sizes.iter().zip(NAMES).fold(Space::unit(), |s, (&n, name)| s.times(&Space::numbered(name, n).unwrap()))
    }

    /// Chances that are a sum of random functions, one for each of these sets of factors.
    fn made_of(g: &mut ChaCha8Rng, from: &Space, sets: &[Vec<usize>]) -> Arrow {
        let mut yes = vec![rat_zero(); from.size()];
        for set in sets {
            let part = Arrow::wires(from, set).unwrap();
            let f: Vec<i64> = (0..part.target().size()).map(|_| g.random_range(0..1_000_000_000)).collect();
            for (x, y) in yes.iter_mut().enumerate() {
                let at = part.at(x).iter().position(|p| *p == rat_one()).unwrap();
                *y += r(f[at], 1_000_000_000 * sets.len() as i64);
            }
        }
        let rows: Vec<Vec<Rational>> = yes.into_iter().map(|y| vec![y.clone(), rat_one() - y]).collect();
        Arrow::new(from, &Space::numbered("out", 2).unwrap(), &rows).unwrap()
    }

    #[test]
    fn it_finds_the_groups_that_an_arrow_is_made_of() {
        let g = &mut rng(21);
        let mut seen = BTreeSet::new();
        for _ in 0..80 {
            let sizes: Vec<usize> = (0..4).map(|_| g.random_range(1..4)).collect();
            let from = product(&sizes);
            let many = g.random_range(2..5);
            let sets: Vec<Vec<usize>> =
                (0..g.random_range(0..4)).map(|_| (0..4).filter(|_| g.random_range(0..5) < many).collect()).collect();
            let arrow = made_of(g, &from, &sets);
            // a factor with one value does nothing
            let moves = |s: &Vec<usize>| s.iter().copied().filter(|&k| sizes[k] > 1).collect::<Vec<_>>();
            let sets: BTreeSet<Vec<usize>> = sets.iter().map(moves).filter(|s| !s.is_empty()).collect();
            let want: BTreeSet<Vec<&str>> = sets
                .iter()
                .filter(|s| !sets.iter().any(|t| t != *s && s.iter().all(|k| t.contains(k))))
                .map(|s| s.iter().map(|&k| NAMES[k]).collect())
                .collect();
            let order = arrow.order();
            let found: BTreeSet<Vec<&str>> =
                order.groups().iter().map(|g| g.causes.iter().map(String::as_str).collect()).collect();
            assert_eq!(found, want);
            seen.insert(order.order());
            // the patterns of `nearest` agree on how many factors it takes
            let even = Arrow::uniform(&from).unwrap();
            let yes = Quantity::new(&from, |x| arrow.at(x)[0].clone());
            for most in 0..=4 {
                let near = nearest(&even, &Span::patterns(&from, most).unwrap(), &yes).unwrap();
                assert_eq!(*near.left_over() == rat_zero(), order.order() <= most);
            }
        }
        assert_eq!(seen, (0..=4).collect());
    }

    #[test]
    fn the_largest_effect_is_the_same_wherever_one_looks() {
        let g = &mut rng(22);
        for _ in 0..60 {
            let sizes: Vec<usize> = (0..3).map(|_| g.random_range(2..4)).collect();
            let from = product(&sizes);
            let sets = [vec![0, 1], vec![2]];
            let arrow = made_of(g, &from, &sets);
            for (group, set) in arrow.order().groups().iter().rev().zip(&sets) {
                // every change of these factors, from every place, by its definition
                let mut most = rat_zero();
                for (x, z) in (0..from.size()).flat_map(|x| (0..from.size()).map(move |z| (x, z))) {
                    let (x, z) = (from.split(x), from.split(z));
                    let mut sum = rat_zero();
                    for pick in 0..1usize << set.len() {
                        let mut at = x.clone();
                        (0..set.len()).filter(|i| pick >> i & 1 == 1).for_each(|i| at[set[i]] = z[set[i]]);
                        let row = at.iter().zip(&sizes).fold(0, |n, (a, s)| n * s + a);
                        let sign = if (set.len() - pick.count_ones() as usize) % 2 == 0 { 1 } else { -1 };
                        sum += rat_int(sign) * &arrow.at(row)[0];
                    }
                    most = most.max(rat_abs(&sum));
                }
                assert_eq!(rat_abs(&group.extra.as_ref().unwrap().amount), most);
            }
        }
    }

    #[test]
    fn if_causes_add_up_it_does_not_matter_how_they_depend_on_each_other() {
        let g = &mut rng(23);
        let (mut mattered, mut raised) = (0, 0);
        for _ in 0..60 {
            let (first, middle) = (product(&[2, 2, 3]), product(&[2, 3]));
            let before = random(g, &first, &middle);
            let one_at_a_time = |a: &Arrow| {
                let part = |k: usize| a.then(&Arrow::wires(&middle, &[k]).unwrap()).unwrap();
                Arrow::copy(&first).unwrap().then(&part(0).beside(&part(1)).unwrap()).unwrap()
            };
            let adds_up = made_of(g, &middle, &[vec![0], vec![1]]);
            let joined = before.then(&adds_up).unwrap();
            assert_eq!(joined, one_at_a_time(&before).then(&adds_up).unwrap());
            let part = |k: usize| before.then(&Arrow::wires(&middle, &[k]).unwrap()).unwrap().order().order();
            assert!(joined.order().order() <= part(0).max(part(1)));

            let together = made_of(g, &middle, &[vec![0, 1]]);
            mattered += (before.then(&together).unwrap() != one_at_a_time(&before).then(&together).unwrap()) as usize;
            // two sums that then interact make pairs act together, one from each
            let four = product(&[2, 2, 2, 2]);
            let pair = |g: &mut ChaCha8Rng, a, b| made_of(g, &four, &[vec![a], vec![b]]);
            let both = Arrow::copy(&four).unwrap().then(&pair(g, 0, 1).beside(&pair(g, 2, 3)).unwrap()).unwrap();
            let end = Arrow::new(both.target(), &Space::numbered("e", 2).unwrap(), random(g, &product(&[2, 2]), &product(&[2])).kernel().rows());
            let order = both.then(&end.unwrap()).unwrap().order().order();
            assert!(order <= 2);
            raised += (order == 2) as usize;
        }
        assert!(mattered > 50 && raised > 40, "{mattered} {raised}");
    }

    #[test]
    fn known_rules_have_known_orders() {
        let yes_no = |name| Space::new(name, &["no", "yes"]).unwrap();
        let three = yes_no("a").times(&yes_no("b")).times(&yes_no("c"));
        let rule = |f: fn(u32) -> bool| Arrow::function(&three, &yes_no("out"), |x| f((x as u32).count_ones()) as usize).unwrap();
        let (any, parity, majority) = (rule(|n| n > 0), rule(|n| n % 2 == 1), rule(|n| n > 1));
        assert_eq!([&any, &parity, &majority].map(|a| a.order().order()), [3, 3, 3]);
        assert_eq!(parity.order().groups()[0].extra.as_ref().unwrap().amount, rat_int(4));
        assert_eq!(Arrow::wires(&three, &[1]).unwrap().order().order(), 1);
        assert_eq!(Arrow::identity(&three).unwrap().order().order(), 3); // about all three at once
        let nothing = Arrow::discard(&three).unwrap().order();
        assert_eq!((nothing.order(), nothing.groups().len()), (0, 0));
        assert_eq!(Arrow::uniform(&three).unwrap().order().order(), 0);

        let day = Diagram::new()
            .with(&yes_no("a"), &[], &[vec![r(1, 2), r(1, 2)]]).unwrap()
            .with(&yes_no("b"), &["a"], &[vec![r(1, 3), r(2, 3)], vec![r(1, 2), r(1, 2)]]).unwrap()
            .with(&yes_no("c"), &["a", "b"], &[0, 1, 1, 0].map(|k| vec![rat_int(1 - k), rat_int(k)])).unwrap();
        assert_eq!(day.orders().iter().map(|(_, o)| o.order()).collect::<Vec<_>>(), [0, 1, 2]);
    }
}
