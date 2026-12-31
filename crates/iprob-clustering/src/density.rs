//! Numerical predictive codes only. Membership and empirical mass remain native.
use super::*;
type Rows = [Vec<f64>];
pub(crate) fn proportions(w: &[Q]) -> Result<Vec<f64>> {
    if w.iter().any(|q| q <= &r(0)) {
        return Err("evaluation needs strictly positive masses".into());
    }
    let p: Vec<_> = Measure::normalized(w)
        .map_err(|e| e.to_string())?
        .weights()
        .iter()
        .map(iprob::rat_f64)
        .collect();
    if p.iter().any(|&v| v <= 0. || !v.is_finite()) {
        return Err("normalized mass outside numerical density range".into());
    }
    Ok(p)
}
#[derive(Debug)]
pub(crate) struct Transform {
    pub mean: Vec<f64>,
    pub scale: Vec<f64>,
}
impl Transform {
    pub fn fit(x: &Rows, p: &[f64], raw: bool) -> Self {
        let d = x[0].len();
        let mut mean = vec![0.; d];
        let mut scale = vec![0.; d];
        if !raw {
            for (row, &w) in x.iter().zip(p) {
                for j in 0..d {
                    mean[j] += w * row[j]
                }
            }
            for (row, &w) in x.iter().zip(p) {
                for j in 0..d {
                    scale[j] += w * (row[j] - mean[j]).powi(2)
                }
            }
        }
        for s in &mut scale {
            *s = if *s > 0. { s.sqrt() } else { 1. }
        }
        Self { mean, scale }
    }
    pub fn apply(&self, x: &Rows) -> Result<Vec<Vec<f64>>> {
        x.iter()
            .map(|row| {
                if row.len() != self.mean.len() {
                    return Err("coordinate dimension mismatch".into());
                }
                Ok(row
                    .iter()
                    .enumerate()
                    .map(|(j, v)| (v - self.mean[j]) / self.scale[j])
                    .collect())
            })
            .collect()
    }
}
fn variance(x: &Rows, p: &[f64]) -> f64 {
    let d = x[0].len();
    let mut mu = vec![0.; d];
    for (row, &w) in x.iter().zip(p) {
        for j in 0..d {
            mu[j] += row[j] * w
        }
    }
    let v = x
        .iter()
        .zip(p)
        .map(|(row, w)| w * distance(row, &mu))
        .sum::<f64>()
        / d as f64;
    if v > 0. {
        v
    } else {
        1.
    }
}
fn distance(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| (a - b).powi(2)).sum()
}
fn add_log(x: f64, y: f64) -> f64 {
    if x == f64::NEG_INFINITY {
        return y;
    }
    x.max(y) + (-(x - y).abs()).exp().ln_1p()
}
struct Gaussian {
    mu: Vec<f64>,
    lower: Vec<Vec<f64>>,
    mass: f64,
    log_factor: f64,
}
impl Gaussian {
    fn new(d: usize) -> Self {
        Self {
            mu: vec![0.; d],
            lower: vec![vec![0.; d]; d],
            mass: 0.,
            log_factor: 0.,
        }
    }
    fn factor(&mut self, ridge: f64) -> Result<()> {
        let l = &mut self.lower;
        self.log_factor = self.mass.ln() - 0.5 * l.len() as f64 * std::f64::consts::TAU.ln();
        for i in 0..l.len() {
            l[i][i] += ridge;
            for j in 0..=i {
                let v = l[i][j] - (0..j).map(|k| l[i][k] * l[j][k]).sum::<f64>();
                l[i][j] = if i == j {
                    if v <= 0. || !v.is_finite() {
                        return Err(
                            "covariance is numerically singular, rescale coordinates".into()
                        );
                    }
                    self.log_factor -= 0.5 * v.ln();
                    v.sqrt()
                } else {
                    v / l[j][j]
                };
            }
        }
        Ok(())
    }
    fn log_joint(&self, x: &[f64], tmp: &mut [f64]) -> f64 {
        let mut z = self.log_factor;
        for (j, row) in self.lower.iter().enumerate() {
            tmp[j] = (x[j] - self.mu[j] - (0..j).map(|k| tmp[k] * row[k]).sum::<f64>()) / row[j];
            z -= 0.5 * tmp[j] * tmp[j];
        }
        z
    }
}
pub(crate) struct Fold<'a> {
    pub model: &'a Cluster,
    pub p: Vec<f64>,
    pub q: Vec<Vec<f64>>,
    pub w: Vec<f64>,
    pub idx: Vec<usize>,
}
impl Fold<'_> {
    pub fn gaussian(&self, c: &Candidate) -> Result<[f64; 2]> {
        let x = &self.model.points;
        let d = x[0].len();
        let mut models: Vec<_> = (0..c.groups).map(|_| Gaussian::new(d)).collect();
        for (&z, &w) in c.labels.iter().zip(&self.p) {
            models[z].mass += w
        }
        for ((row, &z), &w) in x.iter().zip(&c.labels).zip(&self.p) {
            let g = &mut models[z];
            for (v, t) in g.mu.iter_mut().zip(row) {
                *v += t * (w / g.mass)
            }
        }
        for ((row, &z), &w) in x.iter().zip(&c.labels).zip(&self.p) {
            let g = &mut models[z];
            for j in 0..d {
                for k in 0..=j {
                    g.lower[j][k] += (row[j] - g.mu[j]) * (row[k] - g.mu[k]) * (w / g.mass)
                }
            }
        }
        let ridge = 1e-5 * variance(x, &self.p);
        for g in &mut models {
            g.factor(ridge)?
        }
        let mut tmp = vec![0.; d];
        let mut score = [0.; 2];
        for ((row, &i), &w) in self.q.iter().zip(&self.idx).zip(&self.w) {
            let mut mix = f64::NEG_INFINITY;
            for (j, g) in models.iter().enumerate() {
                let v = g.log_joint(row, &mut tmp);
                if j == c.labels[i] {
                    score[0] -= w * v * std::f64::consts::LOG2_E
                }
                mix = add_log(mix, v);
            }
            score[1] -= w * mix * std::f64::consts::LOG2_E;
        }
        if score.iter().all(|s| s.is_finite()) {
            Ok(score)
        } else {
            Err("nonfinite Gaussian code".into())
        }
    }
    pub fn kde(&self) -> Result<[f64; 3]> {
        let x = &self.model.points;
        let d = x[0].len() as f64;
        let floor = variance(x, &self.p) * 1e-5;
        let params: Vec<_> = self
            .p
            .iter()
            .zip(&self.model.geometry.radii)
            .map(|(p, r)| {
                [0.25, 0.5, 1.].map(|h| {
                    let v = if *r == 0. { floor } else { (h * r).powi(2) };
                    (p.ln() - 0.5 * d * (std::f64::consts::TAU * v).ln(), 0.5 / v)
                })
            })
            .collect();
        let mut score = [0.; 3];
        for (q, &w) in self.q.iter().zip(&self.w) {
            // Online log-sum-exp. Accumulate relative to the largest
            // log density seen so far and take one log per bandwidth.
            let mut peak = [f64::NEG_INFINITY; 3];
            let mut sums = [0.0_f64; 3];
            for (row, k) in x.iter().zip(&params) {
                let dist = distance(row, q);
                for j in 0..3 {
                    let log = k[j].0 - k[j].1 * dist;
                    if log > peak[j] {
                        sums[j] = 1.0 + sums[j] * (peak[j] - log).exp();
                        peak[j] = log;
                    } else if log != f64::NEG_INFINITY {
                        sums[j] += (log - peak[j]).exp();
                    }
                }
            }
            for j in 0..3 {
                score[j] -= w * (peak[j] + sums[j].ln()) * std::f64::consts::LOG2_E
            }
        }
        if score.iter().all(|s| s.is_finite()) {
            Ok(score)
        } else {
            Err("nonfinite kernel code".into())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iprob::{rat_f64, Gauss};
    #[test]
    fn direct_density_oracle() {
        let x = vec![vec![0., 0.], vec![2., 0.], vec![1., 3.], vec![5., 2.]];
        let exact = Gauss::of_data(
            &["x", "y"],
            &x.iter()
                .map(|row| row.iter().map(|&v| r(v as i64)).collect())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let model = Cluster::fit(x.clone(), None, Config::default()).unwrap();
        let q = vec![vec![1., 2.]];
        let f = Fold {
            model: &model,
            p: vec![0.25; 4],
            q: q.clone(),
            w: vec![1.],
            idx: vec![2],
        };
        let (u, v) = (
            1. - rat_f64(&exact.shift()[0]),
            2. - rat_f64(&exact.shift()[1]),
        );
        let (a, b, c) = (
            rat_f64(&exact.noise()[0][0]),
            rat_f64(&exact.noise()[0][1]),
            rat_f64(&exact.noise()[1][1]),
        );
        let eps = (a + c) * 0.5e-5;
        let det = (a + eps) * (c + eps) - b * b;
        let density = (-0.5 * ((c + eps) * u * u - 2. * b * u * v + (a + eps) * v * v) / det).exp()
            / (std::f64::consts::TAU * det.sqrt());
        for code in f.gaussian(&model.candidates()[0]).unwrap() {
            assert!((code + density.log2()).abs() < 1e-12)
        }
        for (bits, h) in f.kde().unwrap().into_iter().zip([0.25, 0.5, 1.0]) {
            let direct = x
                .iter()
                .map(|row| {
                    let v = h
                        * h
                        * x.iter()
                            .map(|other| distance(row, other))
                            .fold(0., f64::max);
                    (-distance(row, &q[0]) / (2. * v)).exp() / (std::f64::consts::TAU * v)
                })
                .sum::<f64>()
                / 4.;
            assert!((bits + direct.log2()).abs() < 1e-12);
        }
    }
}
