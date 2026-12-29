//! Reading a formula: the diagram of a model, what each arrow means, and what it assumes.
//!
//! [`read`] takes a formula such as `click ~ site` and the variables there are. It knows
//! three shapes so far, and refuses anything else with a reason:
//!
//! | formula | outcome | the model |
//! |---|---|---|
//! | `y ~ x + z` | a number | linear regression, on numbers |
//! | `y ~ x + z` | a choice | logistic regression, on numbers and choices |
//! | `y ~ (1 \| group)` | one of two | partial pooling: a chance for each group |
//!
//! The independences are not a list written down for each shape. The reading has a
//! [`Diagram`] of the model for a few rows of data, and they are found from that. Variables
//! that are there but not in the formula are part of it, since leaving one out is a claim.
//!
//! ```rust
//! use iprob::{read, Input, Space};
//! let choice = |name, labels: &[&str]| Input::Choice(Space::new(name, labels).unwrap());
//! let there = [
//!     choice("click", &["yes", "no"]),
//!     choice("site", &["news", "games"]),
//!     choice("device", &["desktop", "mobile"]),
//! ];
//! let model = read("click ~ site", &there).unwrap();
//! let claims: Vec<String> = model.independences().iter().map(|i| i.to_string()).collect();
//! assert_eq!(claims[0], "click and device are independent given site and weights");
//! ```

use crate::explain::table;
use crate::{
    pool, rat_f64, rat_int, rat_one, Beta, Diagram, Error, Gauss, Independence, Input, Logistic,
    LogisticFit, Pool, Rational, Result, Space,
};

/// One arrow of a model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Step {
    /// What goes in.
    pub from: Vec<String>,
    /// What comes out.
    pub to: String,
    /// What the arrow does, in words.
    pub says: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Shape {
    Line,
    Odds,
    Groups,
}

/// What a formula says. See [`read`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reading {
    formula: String,
    variables: Vec<Input>,
    /// Places in `variables`: the outcome, then what is in the formula.
    outcome: usize,
    inputs: Vec<usize>,
    shape: Shape,
    arrows: Vec<Step>,
    diagram: Diagram,
    independences: Vec<Independence>,
    assumes: Vec<String>,
    category: Vec<String>,
}

/// A model with its numbers, from [`Reading::fit`].
#[derive(Debug, Clone)]
pub enum Fitted {
    /// Linear regression: the arrow from the inputs to the outcome, exactly.
    Line(Gauss),
    /// Logistic regression.
    Odds(LogisticFit),
    /// Partial pooling, and what the groups are called.
    Groups(Pool, Space),
}

fn no<T>(why: String) -> Result<T> {
    Err(Error::Malformed(why))
}

fn name(input: &Input) -> String {
    match input {
        Input::Number(name) => name.clone(),
        Input::Choice(space) => space.name(),
    }
}

/// `a`, `a and b`, `a, b and c`.
fn list(names: &[String]) -> String {
    match names {
        [] => "nothing".into(),
        [one] => one.clone(),
        [most @ .., last] => format!("{} and {last}", most.join(", ")),
    }
}

enum Term {
    Plain(String),
    Grouped(String),
}

/// The outcome and the terms, or why this is no formula that can be read.
fn parse(formula: &str) -> Result<(String, Vec<Term>)> {
    if let Some(bad) = formula.chars().find(|c| "*:^".contains(*c)) {
        return no(format!("`{bad}` lets inputs change each other's effect, which cannot be read yet"));
    }
    let Some((outcome, rest)) = formula.split_once('~') else {
        return no(format!("`{formula}` has no `~` between the outcome and what it is made from"));
    };
    let plain = |text: &str| {
        let text = text.trim();
        if text.is_empty() || text.contains(['~', '(', ')', '|']) {
            return no(format!("there is no single variable in `{text}` of `{}`", formula.trim()));
        }
        Ok(text.to_string())
    };
    let term = |text: &str| {
        let text = text.trim();
        let Some(inside) = text.strip_prefix('(').and_then(|t| t.strip_suffix(')')) else {
            return Ok(Term::Plain(plain(text)?));
        };
        match inside.split_once('|') {
            Some((one, group)) if one.trim() == "1" => Ok(Term::Grouped(plain(group)?)),
            _ => no(format!("`{text}` cannot be read; for groups, write `(1 | group)`")),
        }
    };
    Ok((plain(outcome)?, rest.split('+').map(term).collect::<Result<_>>()?))
}

/// Only the shape matters here, so every variable has a single value.
fn node(diagram: Diagram, name: &str, causes: &[String]) -> Result<Diagram> {
    let causes: Vec<&str> = causes.iter().map(String::as_str).collect();
    diagram.with(&Space::new(name, &["any"])?, &causes, &[vec![rat_one()]])
}

/// What the diagram says about these pairs, each given some others. A pair that it does not
/// separate is left out.
fn found(diagram: &Diagram, asked: Vec<(String, String, Vec<String>)>) -> Result<Vec<Independence>> {
    let mut out = vec![];
    for (a, b, given) in asked {
        if diagram.separated(&a, &b, &given.iter().map(String::as_str).collect::<Vec<_>>())? {
            out.push(Independence { a, b, given });
        }
    }
    Ok(out)
}

/// Read a formula, given the variables that there are. The result does not depend on any
/// data; [`Reading::fit`] takes those.
pub fn read(formula: &str, variables: &[Input]) -> Result<Reading> {
    let names: Vec<String> = variables.iter().map(name).collect();
    if let Some((_, twice)) = names.iter().enumerate().find(|(i, n)| names[..*i].contains(n)) {
        return no(format!("there are two variables called `{twice}`"));
    }
    // these are the names of parts of the models, or of other rows
    if let Some(bad) = names.iter().find(|n| ["weights", "noise", "shared"].contains(&n.as_str()) || n.contains('\'')) {
        return no(format!("`{bad}` cannot be the name of a variable here"));
    }
    let find = |wanted: &str| match names.iter().position(|n| n == wanted) {
        Some(at) => Ok(at),
        None => no(format!("there is no variable `{wanted}`; there are {}", list(&names))),
    };
    let (outcome, terms) = parse(formula)?;
    let outcome = find(&outcome)?;
    let (mut inputs, mut groups) = (vec![], vec![]);
    for term in &terms {
        let (list, at) = match term {
            Term::Plain(n) => (&mut inputs, find(n)?),
            Term::Grouped(n) => (&mut groups, find(n)?),
        };
        list.push(at);
    }
    let used: Vec<usize> = [&[outcome][..], &inputs, &groups].concat();
    if let Some((_, &twice)) = used.iter().enumerate().find(|(i, v)| used[..*i].contains(v)) {
        return no(format!("`{}` is in the formula twice", names[twice]));
    }
    let shape = match (&variables[outcome], &inputs[..], &groups[..]) {
        (_, [_, ..], [_, ..]) => return no("inputs together with groups, `x + (1 | group)`, cannot be read yet".into()),
        (_, [], [_, _, ..]) => return no("more than one kind of group cannot be read yet".into()),
        (Input::Number(y), [], _) => {
            return no(format!(
                "`{y}` is a number, and how hard to pull groups of numbers cannot be learned yet; \
                 for a given strength, compose `Gauss` arrows"
            ))
        }
        (Input::Choice(y), [], [group]) => match &variables[*group] {
            _ if y.size() != 2 => return no(format!("groups need an outcome with two values, and `{}` has {}", y.name(), y.size())),
            Input::Number(g) => return no(format!("`{g}` is a number, so it does not sort anything into groups")),
            Input::Choice(g) if g.size() < 2 => return no(format!("`{}` has one value, so there is nothing to pool", g.name())),
            Input::Choice(_) => Shape::Groups,
        },
        (Input::Number(y), inputs, _) => {
            if let Some(&bad) = inputs.iter().find(|&&i| matches!(variables[i], Input::Choice(_))) {
                return no(format!("`{y}` is a number and `{}` is a choice, which cannot be read yet", names[bad]));
            }
            Shape::Line
        }
        (Input::Choice(y), ..) if y.size() < 2 => return no(format!("`{}` has one value, so there is nothing to explain", y.name())),
        (Input::Choice(_), ..) => Shape::Odds,
    };
    let left_out: Vec<String> = (0..names.len()).filter(|i| !used.contains(i)).map(|i| names[i].clone()).collect();
    let inputs = [inputs, groups].concat();
    let from: Vec<String> = inputs.iter().map(|&i| names[i].clone()).collect();
    let y = names[outcome].clone();
    let (arrows, diagram, asked) = match shape {
        Shape::Groups => groups_of(&y, &variables[inputs[0]], &left_out)?,
        _ => rows_of(shape, &y, &from, &left_out)?,
    };
    let independences = found(&diagram, asked)?;
    let (assumes, category) = in_words(shape, &y, &from, &inputs.iter().map(|&i| &variables[i]).collect::<Vec<_>>());
    Ok(Reading {
        formula: formula.split_whitespace().collect::<Vec<_>>().join(" "),
        variables: variables.to_vec(),
        outcome,
        inputs,
        shape,
        arrows,
        diagram,
        independences,
        assumes,
        category,
    })
}

type Parts = (Vec<Step>, Diagram, Vec<(String, String, Vec<String>)>);

/// Regression, for two rows of data. The second has a dash on its names.
fn rows_of(shape: Shape, y: &str, from: &[String], left_out: &[String]) -> Result<Parts> {
    let dash = |n: &String| format!("{n}'");
    let (other_y, other_from): (String, Vec<String>) = (dash(&y.to_string()), from.iter().map(dash).collect());
    let mut diagram = node(Diagram::new(), "weights", &[])?;
    // How the inputs come about is not said, so each may depend on all before it.
    let mut before: Vec<String> = vec![];
    for n in from.iter().chain(left_out).chain(&other_from) {
        diagram = node(diagram, n, &before)?;
        before.push(n.clone());
    }
    let with = |inputs: &[String]| [inputs, &["weights".to_string()]].concat();
    diagram = node(diagram, y, &with(from))?;
    diagram = node(diagram, &other_y, &with(&other_from))?;
    let mut asked: Vec<_> = left_out.iter().map(|v| (y.to_string(), v.clone(), with(from))).collect();
    asked.push((y.to_string(), other_y.clone(), with(&[from, &other_from].concat())));
    asked.push((y.to_string(), other_y, [from, &other_from].concat()));
    let says = match shape {
        Shape::Line => "multiply each input by its weight, add up, and add normal noise".to_string(),
        _ => "add up the weights of the inputs, turn the sum into chances, and draw".to_string(),
    };
    Ok((vec![Step { from: with(from), to: y.into(), says }], diagram, asked))
}

/// Pooling, for two results of one group and one result of another.
fn groups_of(y: &str, group: &Input, left_out: &[String]) -> Result<Parts> {
    let Input::Choice(space) = group else { return no("groups are a choice".into()) };
    let chance = |k: usize| format!("chance in {}", space.label(k));
    let result = |k: usize| format!("{y} in {}", space.label(k));
    let another = format!("another {}", result(0));
    let shared = "shared".to_string();
    let mut diagram = node(Diagram::new(), &shared, &[])?;
    for v in left_out {
        diagram = node(diagram, v, &[])?;
    }
    for k in 0..2 {
        diagram = node(diagram, &chance(k), std::slice::from_ref(&shared))?;
        diagram = node(diagram, &result(k), &[chance(k)])?;
    }
    diagram = node(diagram, &another, &[chance(0)])?;
    let mut asked: Vec<_> = left_out.iter().map(|v| (result(0), v.clone(), vec![chance(0)])).collect();
    asked.extend([
        (result(0), another.clone(), vec![chance(0)]),
        (result(0), another, vec![shared.clone()]),
        (chance(0), chance(1), vec![shared.clone()]),
        (result(0), result(1), vec![]),
    ]);
    let each = format!("chance in each {}", space.name());
    let arrows = vec![
        Step { from: vec![shared], to: each.clone(), says: "draw a chance for each group".into() },
        Step { from: vec![each], to: y.into(), says: "draw each result with the chance of its group".into() },
    ];
    Ok((arrows, diagram, asked))
}

/// What the shape assumes beyond independence, and how it is put together.
fn in_words(shape: Shape, y: &str, from: &[String], inputs: &[&Input]) -> (Vec<String>, Vec<String>) {
    let (mut assumes, mut category) = (vec![], vec![]);
    let product = from.join(" x ");
    if shape == Shape::Groups {
        assumes.push(format!("Beforehand, nothing sets one {} apart from another.", from[0]));
        assumes.push(format!("Within one {}, the chance stays the same.", from[0]));
        category.push(format!("1 -> shared -> chance -> {y}: three arrows, one after the other."));
        category.push(format!("The second is copied for each {}, and the third for each row.", from[0]));
        category.push("Fitting turns the composite round with Bayes' rule.".into());
        return (assumes, category);
    }
    for input in inputs {
        match (input, shape) {
            (Input::Number(n), Shape::Line) => assumes.push(format!("Along {n}, the mean of {y} is a straight line.")),
            (Input::Number(n), _) => assumes.push(format!("Along {n}, the logarithm of the odds is a straight line.")),
            (Input::Choice(s), _) if from.len() == 1 => {
                assumes.push(format!("Nothing about how the chances depend on {}: each value may have any.", s.name()));
            }
            (Input::Choice(_), _) => {}
        }
    }
    if from.len() > 1 {
        assumes.push(format!("What one of {} adds is the same whatever the others are.", list(from)));
    }
    match shape {
        Shape::Line => {
            assumes.push("The noise is normal, and equally large everywhere.".into());
            category.push(format!("One arrow {product} -> {y}, linear with normal noise (`Gauss`)."));
            category.push("It is copied for each row, and the copies run side by side.".into());
            category.push(format!(
                "Fitting takes the normal distribution 1 -> {product} x {y} that is nearest to the data, and \
                 conditions it on {product}."
            ));
        }
        _ => {
            category.push(format!("One arrow {product} -> {y}, given by weights and not by a table (`Logistic`)."));
            category.push("It is copied for each row, and the copies run side by side.".into());
            category.push("Fitting chooses the weights under which the data are likeliest. Nothing is turned round.".into());
        }
    }
    (assumes, category)
}

/// Shared distributions that suit most data: means from about 1 in 4000 to its opposite,
/// at most a quarter apart in the odds, each with strengths from 2 to 8192. With many data
/// a finer list is better; give one to [`pool()`].
pub fn typical_shared() -> Vec<(Beta, Rational)> {
    let mut out = vec![];
    for twos in -12..12 {
        for quarters in 4..8 {
            let odds = Rational::new(quarters.into(), 4.into()) * rat_int(2).pow(twos);
            for strength in [2, 8, 32, 128, 512, 2048, 8192] {
                let mean = &odds / (rat_one() + &odds);
                out.push((Beta::around(&mean, &rat_int(strength)).expect("between 0 and 1"), rat_one()));
            }
        }
    }
    out
}

impl Reading {
    /// The arrows of the model, for one row of data.
    pub fn arrows(&self) -> &[Step] {
        &self.arrows
    }

    /// The shape of the model for a few rows of data, to ask [`Diagram::separated`] about.
    /// A dash marks the second row. Only the shape is there: every variable has one value.
    pub fn diagram(&self) -> &Diagram {
        &self.diagram
    }

    /// What the model takes to be independent, as its diagram shows.
    pub fn independences(&self) -> &[Independence] {
        &self.independences
    }

    /// What else it assumes.
    pub fn assumes(&self) -> &[String] {
        &self.assumes
    }

    /// How it is put together from arrows, and what fitting it does.
    pub fn category(&self) -> &[String] {
        &self.category
    }

    /// The numbers of the model, from data. A row has a value for every variable, in the
    /// order in which they were given to [`read`]; a choice is given as its number from 0.
    ///
    /// For groups, the first value of the outcome counts as a yes, and the shared
    /// distributions are those of [`typical_shared`].
    pub fn fit(&self, rows: &[Vec<Rational>]) -> Result<Fitted> {
        let choice = |x: &Rational, s: &Space| {
            let whole = (0..s.size()).find(|&i| rat_int(i as i64) == *x);
            whole.ok_or_else(|| Error::Malformed(format!("{x} is not a value of `{}`", s.name())))
        };
        if rows.is_empty() {
            return no("there are no rows".into());
        }
        for row in rows {
            if row.len() != self.variables.len() {
                return Err(Error::SizeMismatch { got: row.len(), want: self.variables.len() });
            }
            for (x, input) in row.iter().zip(&self.variables) {
                if let Input::Choice(s) = input {
                    choice(x, s)?;
                }
            }
        }
        let places: Vec<usize> = self.inputs.iter().copied().chain([self.outcome]).collect();
        match (self.shape, &self.variables[self.outcome], &self.variables[self.inputs[0]]) {
            (Shape::Groups, Input::Choice(y), Input::Choice(group)) => {
                let mut seen = vec![(0, 0); group.size()];
                for row in rows {
                    let at = &mut seen[choice(&row[self.inputs[0]], group)?];
                    *at = (at.0 + (choice(&row[self.outcome], y)? == 0) as u64, at.1 + 1);
                }
                Ok(Fitted::Groups(pool(&typical_shared(), &seen)?, group.clone()))
            }
            (Shape::Odds, Input::Choice(y), _) => {
                let inputs: Vec<Input> = self.inputs.iter().map(|&i| self.variables[i].clone()).collect();
                let case = |row: &Vec<Rational>| {
                    Ok((self.inputs.iter().map(|&i| rat_f64(&row[i])).collect(), choice(&row[self.outcome], y)?))
                };
                let cases = rows.iter().map(case).collect::<Result<Vec<_>>>()?;
                Ok(Fitted::Odds(Logistic::fit(y, &inputs, &cases, 0.0)?))
            }
            _ => {
                let names: Vec<String> = places.iter().map(|&i| name(&self.variables[i])).collect();
                let names: Vec<&str> = names.iter().map(String::as_str).collect();
                let picked: Vec<Vec<Rational>> =
                    rows.iter().map(|row| places.iter().map(|&i| row[i].clone()).collect()).collect();
                let (y, from) = names.split_last().expect("the outcome is there");
                let found = Gauss::of_data(&names, &picked)?.conditional(from, &[y])?;
                if !found.unique {
                    return Err(Error::Singular);
                }
                Ok(Fitted::Line(found.arrow))
            }
        }
    }

    /// The arrows for one row as a drawing in the Mermaid language, which many websites
    /// and editors show as a picture. Round shapes are not seen in the data.
    pub fn mermaid(&self) -> String {
        let mut names: Vec<&String> = vec![];
        for n in self.arrows.iter().flat_map(|a| a.from.iter().chain([&a.to])) {
            if !names.contains(&n) {
                names.push(n);
            }
        }
        let seen = |n: &String| self.variables.iter().any(|v| name(v) == *n);
        let at = |n: &String| names.iter().position(|m| *m == n).expect("it is listed");
        let mut out = String::from("graph LR\n");
        for n in &names {
            // the only sign that ends a quoted text
            let text = n.replace('"', "#quot;");
            out += &if seen(n) { format!("  v{}[\"{text}\"]\n", at(n)) } else { format!("  v{}([\"{text}\"])\n", at(n)) };
        }
        for arrow in &self.arrows {
            for from in &arrow.from {
                out += &format!("  v{} --> v{}\n", at(from), at(&arrow.to));
            }
        }
        out
    }

    /// The arrows for one row, drawn with plain signs.
    fn drawing(&self) -> String {
        let mut out = String::new();
        if self.arrows.iter().all(|a| a.from.len() == 1) {
            let steps = self.arrows.iter().map(|a| a.to.as_str());
            let chain: Vec<&str> = std::iter::once(self.arrows[0].from[0].as_str()).chain(steps).collect();
            return format!("  {}\n", chain.join(" --> "));
        }
        for arrow in &self.arrows {
            let wide = arrow.from.iter().map(|n| n.chars().count()).max().unwrap_or(0);
            let middle = (arrow.from.len() - 1) / 2;
            for (i, from) in arrow.from.iter().enumerate() {
                let end = if i == middle { format!("--> {}", arrow.to) } else { String::new() };
                out += format!("  {from:<wide$} --+{end}").trim_end();
                out.push('\n');
            }
        }
        out
    }

    /// The whole reading as plain text.
    pub fn describe(&self) -> String {
        let lines = |items: Vec<String>| items.iter().map(|i| format!("  - {i}\n")).collect::<String>();
        let arrows = self.arrows.iter().map(|a| format!("{} -> {}: {}.", list(&a.from), a.to, a.says)).collect();
        let independent = self.independences.iter().map(|i| format!("{i}.")).collect();
        let dash = if self.shape == Shape::Groups { "" } else { " (a dash marks another row)" };
        format!(
            "{}\n\n{}\nThe arrows:\n{}\nTaken to be independent{dash}:\n{}\nAlso assumed:\n{}\nAs arrows in a category:\n{}\n\
             The arrows say what {} is worked out from. They do not say what causes it.\n",
            self.formula,
            self.drawing(),
            lines(arrows),
            lines(independent),
            lines(self.assumes.clone()),
            lines(self.category.clone()),
            name(&self.variables[self.outcome]),
        )
    }
}

impl Fitted {
    /// The numbers of the model as plain text.
    pub fn describe(&self) -> String {
        match self {
            Fitted::Line(arrow) => arrow.describe(),
            Fitted::Groups(pool, names) => pool.describe(|k| names.label(k)),
            Fitted::Odds(fit) => {
                let outcome = fit.model.outcome();
                let head = (0..outcome.size() - 1).map(|k| format!("{} = {}", outcome.name(), outcome.label(k)));
                let mut rows = vec![std::iter::once("weights for".to_string()).chain(head).collect::<Vec<_>>()];
                for (j, term) in fit.model.terms().into_iter().enumerate() {
                    let weights = fit.model.weights().iter().map(|w| format!("{:.4}", w[j]));
                    rows.push(std::iter::once(term).chain(weights).collect());
                }
                let mut out = table(&rows);
                if fit.separated {
                    out += "\nThese weights get every case right, so larger ones are always better and these mean little.\n";
                }
                out
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arrow::tests::{r, random, rng};
    use crate::{best_linear_predictor, rat_zero, Measure};
    use rand::Rng;

    fn number(n: &str) -> Input {
        Input::Number(n.into())
    }

    fn choice(n: &str, k: usize) -> Input {
        Input::Choice(Space::numbered(n, k).unwrap())
    }

    fn claims(reading: &Reading) -> Vec<String> {
        reading.independences().iter().map(|i| i.to_string()).collect()
    }

    #[test]
    fn leaving_a_variable_out_is_a_claim() {
        let there = [choice("click", 2), choice("site", 3), choice("device", 2), number("hour")];
        assert_eq!(
            claims(&read("click ~ site", &there).unwrap()),
            [
                "click and device are independent given site and weights",
                "click and hour are independent given site and weights",
                "click and click' are independent given site and site' and weights",
            ]
        );
        // putting it in takes the claim away, and nothing else is claimed instead
        let more = read("click ~ site + device", &there).unwrap();
        assert_eq!(claims(&more).len(), 2);
        assert!(claims(&more).iter().all(|c| !c.contains("and device are")));
        // how site and device go together is left open
        assert!(!more.diagram().separated("site", "device", &[]).unwrap());
        // rows do tell about each other as long as the weights are not known
        assert!(!more.diagram().separated("click", "click'", &["site", "device", "site'", "device'"]).unwrap());
    }

    #[test]
    fn groups_learn_from_each_other_until_the_shared_part_is_known() {
        let there = [choice("sale", 2), choice("shop", 3), choice("day", 7)];
        let reading = read(" sale~( 1|shop ) ", &there).unwrap();
        assert_eq!(
            claims(&reading),
            [
                "sale in 0 and day are independent given chance in 0",
                "sale in 0 and another sale in 0 are independent given chance in 0",
                "chance in 0 and chance in 1 are independent given shared",
            ]
        );
        assert!(!reading.diagram().separated("sale in 0", "sale in 1", &[]).unwrap());
        assert_eq!(reading.arrows()[0].to, reading.arrows()[1].from[0]);
        assert!(reading.describe().contains("shared --> chance in each shop --> sale"));
    }

    /// The claims come from shapes. Here they are checked on models with numbers: the same
    /// shape, with random tables.
    #[test]
    fn the_claims_hold_in_every_model_of_the_shape() {
        let g = &mut rng(101);
        let there = [choice("y", 2), choice("x", 2), choice("left", 2)];
        for formula in ["y ~ x", "y ~ (1 | x)"] {
            let reading = read(formula, &there).unwrap();
            for _ in 0..10 {
                let mut model = Diagram::new();
                for (n, causes) in reading.diagram().causes() {
                    let from = Space::numbered("from", 1 << causes.len()).unwrap();
                    let to = Space::numbered(&n, 2).unwrap();
                    let rows = random(g, &from, &to).kernel().rows().to_vec();
                    model = model.with(&to, &causes.iter().map(String::as_str).collect::<Vec<_>>(), &rows).unwrap();
                }
                for claim in reading.independences() {
                    assert!(claim.holds(&model).unwrap(), "{claim}");
                }
            }
        }
    }

    #[test]
    fn each_shape_fits_as_the_model_it_names() {
        let g = &mut rng(102);
        let there = [number("b"), number("y"), choice("won", 2), number("a"), choice("team", 3)];
        let rows: Vec<Vec<Rational>> = (0..60)
            .map(|_| {
                let mut x = |n: i64| rat_int(g.random_range(0..n));
                vec![x(9), x(9), x(2), x(9), x(3)]
            })
            .collect();
        let column = |k: usize| rows.iter().map(|r| r[k].clone()).collect::<Vec<_>>();
        let Fitted::Line(line) = read("y ~ a + b", &there).unwrap().fit(&rows).unwrap() else { panic!() };
        let even = Measure::normalized(&vec![rat_one(); 60]).unwrap();
        let known = best_linear_predictor(&even, &column(1), &[column(3), column(0)]).unwrap();
        assert_eq!((&line.matrix()[0], &line.shift()[0]), (&known.beta, &known.alpha));
        assert_eq!((line.from(), line.to()), (&["a".to_string(), "b".into()][..], &["y".to_string()][..]));

        let Fitted::Odds(odds) = read("won ~ team + a", &there).unwrap().fit(&rows).unwrap() else { panic!() };
        let cases: Vec<(Vec<f64>, usize)> = rows
            .iter()
            .map(|r| (vec![rat_f64(&r[4]), rat_f64(&r[3])], rat_f64(&r[2]) as usize))
            .collect();
        let Input::Choice(won) = &there[2] else { panic!() };
        let known = Logistic::fit(won, &[there[4].clone(), there[3].clone()], &cases, 0.0).unwrap();
        assert_eq!(odds.model, known.model);

        let Fitted::Groups(pooled, _) = read("won ~ (1 | team)", &there).unwrap().fit(&rows).unwrap() else { panic!() };
        let count = |k: i64, yes: bool| {
            rows.iter().filter(|r| r[4] == rat_int(k) && (!yes || r[2] == rat_zero())).count() as u64
        };
        let seen: Vec<(u64, u64)> = (0..3).map(|k| (count(k, true), count(k, false))).collect();
        assert_eq!(pooled, pool(&typical_shared(), &seen).unwrap());
    }

    #[test]
    fn it_says_what_depends_on_the_kind_of_input() {
        let there = [choice("y", 2), choice("s", 3), number("t"), number("u")];
        let says = |f: &str| read(f, &there).unwrap().assumes().join(" ");
        assert!(says("y ~ s").contains("each value may have any"));
        assert!(says("y ~ t").contains("Along t, the logarithm of the odds"));
        assert!(says("y ~ s + t").contains("whatever the others are") && !says("y ~ s + t").contains("may have any"));
        assert!(says("u ~ t").contains("equally large") && !says("u ~ t").contains("whatever"));
        let drawn = read("y ~ s + t", &there).unwrap().mermaid();
        assert_eq!(drawn.matches("-->").count(), 3);
        assert!(drawn.contains("([\"weights\"])") && drawn.contains("[\"s\"]"));
        // the same every time
        assert_eq!(read("y ~ s + t", &there), read("y  ~ s +  t", &there));
    }

    #[test]
    fn it_refuses_with_a_reason() {
        let there = [choice("y", 2), number("n"), choice("g", 3), choice("one", 1), number("m")];
        for (formula, reason) in [
            ("y", "no `~`"),
            ("y ~", "no single variable"),
            ("~ n", "no single variable"),
            ("y ~ n ~ g", "no single variable"),
            ("y ~ n + ", "no single variable"),
            ("y ~ n * m", "each other's effect"),
            ("y ~ q", "there is no variable `q`"),
            ("y ~ 1", "there is no variable `1`"),
            ("y ~ n + n", "twice"),
            ("y ~ y", "twice"),
            ("y ~ (n | g)", "(1 | group)"),
            ("y ~ n + (1 | g)", "inputs together with groups"),
            ("y ~ (1 | g) + (1 | one)", "more than one kind"),
            ("y ~ (1 | n)", "does not sort"),
            ("y ~ (1 | one)", "nothing to pool"),
            ("g ~ (1 | y)", "two values"),
            ("n ~ (1 | g)", "cannot be learned yet"),
            ("n ~ g", "is a choice"),
            ("one ~ n", "nothing to explain"),
        ] {
            let error = read(formula, &there).expect_err(formula).to_string();
            assert!(error.contains(reason), "{formula}: {error}");
        }
        assert!(read("y ~ n", &[number("y"), number("n"), number("n")]).is_err());
        assert!(read("y ~ noise", &[number("y"), number("noise")]).is_err());
        let line = read("m ~ n", &there).unwrap();
        let row = |n: i64, g: i64| [0, n, g, 0, 1].map(rat_int).to_vec();
        assert!(line.fit(&[]).is_err() && line.fit(&[vec![r(1, 1)]]).is_err());
        assert_eq!(line.fit(&[row(1, 0), row(1, 1)]).unwrap_err(), Error::Singular);
        assert!(line.fit(&[row(1, 0), row(2, 5)]).unwrap_err().to_string().contains("not a value of `g`"));
    }
}
