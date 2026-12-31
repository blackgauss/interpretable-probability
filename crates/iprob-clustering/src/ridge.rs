//! Planar ridge proposal. Repeatedly move only in the locally estimated
//! normal direction. Use a fixed sparse stencil and no supplied origin.
use super::Geometry;
pub fn costs(x: &[Vec<f64>], g: &Geometry) -> Vec<f64> {
    let n = x.len();
    let mut near = vec![vec![]; n];
    for e in &g.edges {
        near[e.a].push(e.b);
        near[e.b].push(e.a)
    }
    let mut scales: Vec<_> = near
        .iter()
        .enumerate()
        .map(|(i, js)| {
            let mut ds: Vec<_> = js
                .iter()
                .map(|&j| (x[i][0] - x[j][0]).hypot(x[i][1] - x[j][1]))
                .collect();
            ds.sort_unstable_by(f64::total_cmp);
            ds[5.min(ds.len() - 1)]
        })
        .collect();
    scales.sort_unstable_by(f64::total_cmp);
    let h = scales[n / 2].max(1e-140);
    let mut z: Vec<_> = x.iter().map(|p| [p[0], p[1]]).collect();
    let mut axes = vec![[0., 0.]; n];
    for pass in 0..5 {
        let mut next = z.clone();
        for (i, p) in z.iter().enumerate() {
            let mut m = 1.;
            let (mut a, mut b, mut aa, mut bb, mut ab) = (0., 0., 0., 0., 0.);
            for &j in &near[i] {
                let (s, t) = ((z[j][0] - p[0]) / h, (z[j][1] - p[1]) / h);
                if s.abs() > 10. || t.abs() > 10. {
                    continue;
                }
                let u = axes[i][0] * s + axes[i][1] * t;
                let w = (-0.5 * (s * s + t * t) / if pass == 0 { 1. } else { 3.4225 }
                    - 1.5 * u * u)
                    .exp();
                m += w;
                a += w * s;
                b += w * t;
                aa += w * s * s;
                bb += w * t * t;
                ab += w * s * t;
            }
            let theta = 0.5 * (2. * (ab - a * b / m)).atan2(aa - bb - (a * a - b * b) / m);
            let (s, c) = theta.sin_cos();
            axes[i] = [-s, c];
            let step = h * (-s * a + c * b) / m;
            next[i] = [p[0] - step * s, p[1] + step * c];
        }
        z = next;
    }
    g.edges
        .iter()
        .map(|e| {
            let (i, j) = (e.a, e.b);
            let (s, t) = (z[i][0] - z[j][0], z[i][1] - z[j][1]);
            let transverse = |k: usize| (axes[k][0] * s + axes[k][1] * t).powi(2);
            (s * s + t * t + 6. * (transverse(i) + transverse(j))).sqrt()
        })
        .collect()
}
