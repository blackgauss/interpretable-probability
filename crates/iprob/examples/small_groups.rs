//! Eighteen baseball players after 45 times at bat in 1970, and how they did in the rest
//! of the season (Efron and Morris, 1975). Pooling their results predicts it better than
//! taking each player's own.
//!
//!     cargo run --example small_groups

use iprob::{pool, rat_f64, rat_int, Beta, Rational};

const PLAYERS: [(&str, u64, f64); 18] = [
    ("Clemente", 18, 0.346), ("F. Robinson", 17, 0.298), ("F. Howard", 16, 0.276),
    ("Johnstone", 15, 0.222), ("Berry", 14, 0.273), ("Spencer", 14, 0.270),
    ("Kessinger", 13, 0.263), ("Alvarado", 12, 0.210), ("Santo", 11, 0.269),
    ("Swoboda", 11, 0.230), ("Unser", 10, 0.264), ("Williams", 10, 0.256),
    ("Scott", 10, 0.303), ("Petrocelli", 10, 0.264), ("E. Rodriguez", 10, 0.226),
    ("Campaneris", 9, 0.285), ("Munson", 8, 0.316), ("Alvis", 7, 0.200),
];

fn main() -> iprob::Result<()> {
    // where the players may lie around, and how close together
    let mut shared = vec![];
    for mean in 1..20 {
        for strength in [5, 10, 20, 50, 100, 200, 500, 1000] {
            shared.push((Beta::around(&Rational::new(mean.into(), 20.into()), &rat_int(strength))?, rat_int(1)));
        }
    }
    let seen: Vec<(u64, u64)> = PLAYERS.iter().map(|p| (p.1, 45)).collect();
    let pooled = pool(&shared, &seen)?;
    println!("{}", pooled.describe(|k| PLAYERS[k].0.into()));

    println!("How many earlier times at bat the others count for, and how likely:");
    for strength in [5, 10, 20, 50, 100, 200, 500, 1000] {
        let chance: Rational =
            pooled.shared().iter().filter(|s| s.0.strength() == rat_int(strength)).map(|s| &s.1).sum();
        println!("  {strength:>4}  {:>5.1}%", 100.0 * rat_f64(&chance));
    }

    let (mut alone, mut together, mut better) = (0.0, 0.0, 0);
    for (k, player) in PLAYERS.iter().enumerate() {
        let own = (player.1 as f64 / 45.0 - player.2).powi(2);
        let ours = (rat_f64(&pooled.group(k)?.mean()) - player.2).powi(2);
        (alone, together, better) = (alone + own, together + ours, better + (ours < own) as u32);
    }
    println!("\nSquared error on the rest of the season: {alone:.3} alone, {together:.3} pooled.");
    println!("Pooling is closer for {better} of the 18.");
    Ok(())
}
