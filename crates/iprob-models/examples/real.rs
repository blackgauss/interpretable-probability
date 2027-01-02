mod shared;
use iprob::rat_int as r;
use iprob_data::{number, Dataset};
use iprob_models::Res;
use shared::{experiment, Sample};
fn main() -> Res<()> {
    let rows = if let Some(path) = std::env::args().nth(1) {
        let d = Dataset::from_csv(&std::fs::read_to_string(path)?)?;
        if d.len() != 731 {
            return Err("expected day.csv".into());
        }
        (0..d.len())
            .map(|i| -> Res<_> {
                let get = |name| -> Res<&str> { Ok(&d.row(i)[d.column(name)?]) };
                Ok(Sample {
                    day: get("instant")?.parse()?,
                    key: get("weekday")?.parse::<usize>()? + 7 * get("season")?.parse::<usize>()?,
                    features: vec![
                        number(get("temp")?)?,
                        number(get("hum")?)?,
                        number(get("windspeed")?)?,
                    ],
                    y: usize::from(get("casual")?.parse::<usize>()? >= 1000),
                    reference: None,
                })
            })
            .collect::<Res<Vec<_>>>()?
    } else {
        println!("offline simulation");
        (0..731)
            .map(|day| Sample {
                day,
                key: day % 7 + 7 * (day / 91 % 4),
                features: vec![
                    r((day % 31) as i64),
                    r((day % 19) as i64),
                    r((day % 11) as i64),
                ],
                y: usize::from(day % 31 > 15 && day % 7 < 3),
                reference: None,
            })
            .collect()
    };
    experiment(&rows, [365, 100, 80, 60])
}
