//! Freeze fitted mechanisms while preserving local scopes and ordered labels.
use crate::{Model, Res};
use iprob::{Arrow, Information, Learned, Network, Rational, Space};
use iprob_learning::{Model as Tree, NodeView, Task};

/// Export a fitted classifier on an ordered support for each feature.
/// Feature names must match the training names in order. Each vector maps
/// labels of its space to the numeric values tested by the fitted tree.
/// The output `prediction` has the learner's numbered classes.
/// Only local split tables are built, never the Cartesian product of features.
pub fn classifier(tree: &Tree, features: &[(Space, Vec<Rational>)]) -> Res<Model> {
    let Task::Classification(n @ 2..=8) = tree.task() else {
        return Err("expected 2 to 8 classes".into());
    };
    if features.len() != tree.names().len() {
        return Err("one input support required per feature".into());
    }
    let mut m = Model::new();
    for (expected, (space, values)) in tree.names().iter().zip(features) {
        if space.name() != *expected
            || space.size() != values.len()
            || expected.starts_with("tree.")
        {
            return Err(format!("invalid support for {expected}, tree.* reserved").into());
        }
        m.input(space)?;
    }
    let binary = Space::numbered("choice", 2)?;
    let target = Space::numbered("class", n)?;
    let mut id = 0;
    let trees = tree.try_fold_trees(|node: NodeView<'_, String>| -> Res<String> {
        let name = format!("tree.node{id}");
        id += 1;
        match node {
            NodeView::Prediction(law) => m.add(
                &name,
                &[],
                &Arrow::state(&target, law)?,
                "iprob-learning fitted class law",
            )?,
            NodeView::Split {
                feature,
                threshold,
                below,
                above,
            } => {
                let test = format!("{name}.test");
                let (space, values) = &features[feature];
                let bit = Arrow::function(space, &binary, |i| usize::from(&values[i] > threshold))?;
                m.add(
                    &test,
                    &[&space.name()],
                    &bit,
                    &format!("column {feature} > {threshold}"),
                )?;
                m.switch(&name, &test, &below, &above)?;
            }
        }
        Ok(name)
    })?;
    // Balanced mixing preserves uniform tree weights even for odd forest sizes.
    fn mix(m: &mut Model, binary: &Space, trees: &[String], offset: usize) -> Res<String> {
        if let [only] = trees {
            return Ok(only.clone());
        }
        let mid = trees.len() / 2;
        let left = mix(m, binary, &trees[..mid], offset)?;
        let right = mix(m, binary, &trees[mid..], offset + mid)?;
        let name = format!("tree.mix{}", offset + mid);
        let gate = format!("{name}.gate");
        let weights = [mid, trees.len() - mid].map(|i| Rational::new(i.into(), trees.len().into()));
        m.add(
            &gate,
            &[],
            &Arrow::state(binary, &weights)?,
            "uniform ensemble selector",
        )?;
        m.switch(&name, &gate, &left, &right)?;
        Ok(name)
    }
    let prediction = mix(&mut m, &binary, &trees, 0)?;
    m.expose("prediction", &prediction)?;
    Ok(m)
}

/// Import the rounded fit, keeping latent nodes queryable. The caller chooses
/// outputs explicitly. The fit does not certify the meaning of any component.
pub fn hidden(fit: &Learned, outputs: &[&str]) -> Res<Model> {
    let mut m = Model::from_diagram(
        &fit.model,
        "HiddenClass numerical fit frozen to rational rows",
    )?;
    for name in outputs {
        m.expose(name, name)?;
    }
    Ok(m)
}

/// A deterministic quotient indexed by the original ordered points.
pub fn quotient(info: &Information<'_>) -> Res<Model> {
    if info.space().size() > 8 || info.groups() > 8 {
        return Err("quotient exceeds finite label budget".into());
    }
    unary(&info.arrow()?, "Information quotient")
}

/// Explicitly assert that the final coordinates of a frozen network are
/// probabilities, in target order, on the listed input dictionary only.
/// Reject scores, negative values or non-unit sums. No softmax or clipping.
/// The compiled proof checks the exported table, not the network evaluation.
pub fn network_law(
    net: &Network,
    input: &Space,
    rows: &[Vec<Rational>],
    target: &Space,
) -> Res<Model> {
    if input.size() != rows.len()
        || input.size() > 8
        || target.size() > 8
        || input.factors() != 1
        || target.factors() != 1
    {
        return Err("expected one row per label and two finite single-factor domains".into());
    }
    let outputs = rows
        .iter()
        .map(|x| net.at(x))
        .collect::<iprob::Result<Vec<_>>>()?;
    unary(
        &Arrow::new(input, target, &outputs)?,
        "Network::at finite law dictionary",
    )
}
fn unary(a: &Arrow, why: &str) -> Res<Model> {
    let mut m = Model::new();
    let src = a.source().name();
    let name = if src == "value" { "result" } else { "value" };
    m.input(a.source())?;
    m.add(name, &[&src], a, why)?;
    m.expose("prediction", name)?;
    Ok(m)
}
