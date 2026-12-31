use iprob_data::Dataset;
use iprob_tabular::{Config, Fitted};
fn main() -> Result<(), String> {
    let data = Dataset::from_csv("size,shape,y\n1,round,a\n2,round,a\n4,square,b\n5,round,b\n")?;
    let m = Fitted::fit(
        &data,
        "y",
        false,
        None,
        Config {
            min_leaf: 1,
            ..Default::default()
        },
    )?;
    let q = Dataset::from_csv("shape,size\nnew,4\n")?;
    let model = Fitted::from_value(&m.to_value())?;
    assert_eq!(model.predict(&q)?[0][1].to_string(), "1");
    println!("{}", model.explain(&q, 0)?);
    Ok(())
}
