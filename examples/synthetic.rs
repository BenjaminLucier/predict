//! Synthetic data with a known truth. Run with `cargo run --example synthetic`.

use ndarray::{Axis, s};
use predict::linear::LinearRegression;
use predict::synthetic::{MakeBlobs, MakeClassification, MakeRegression};
use predict::{Fit, Result};

fn main() -> Result<()> {
    // ANCHOR: regression
    let data = MakeRegression::new()
        .with_n_samples(200)
        .with_noise(0.5)
        .with_seed(42)
        .generate()?;

    // The truth the targets were drawn from: a model fitted on
    // `data.dataset()?` should recover it.
    println!("true coefficients: {:.1}", data.coef);
    let dataset = data.dataset()?; // finite, with targets, borrowing x and y
    // ANCHOR_END: regression
    println!(
        "{} rows of {} features",
        dataset.n_samples(),
        dataset.n_features()
    );
    assert_eq!((dataset.n_samples(), dataset.n_features()), (200, 10));
    // The informative features come first, with coefficients in (0, 100]; the rest get 0.
    let informative = data.coef.iter().take_while(|&&w| w != 0.0).count();
    assert!(0 < informative && informative < 10);
    assert!(
        data.coef
            .iter()
            .take(informative)
            .all(|&w| 0.0 < w && w <= 100.0)
    );
    assert!(data.coef.iter().skip(informative).all(|&w| w == 0.0));
    // A model fitted on the dataset recovers the truth: the standard error is about 0.5 / √200.
    let model = LinearRegression::new().fit(&dataset)?;
    for (fitted, truth) in model.coef().iter().zip(&data.coef) {
        assert!((fitted - truth).abs() < 0.2, "{fitted} is far from {truth}");
    }

    // ANCHOR: stream
    let mut stream = MakeRegression::new().with_seed(42).stream()?;
    let truth = stream.coef().to_owned();

    // One row at a time...
    let (x, y) = stream.next().expect("streams never end");

    // ...or in batches, each a matrix that becomes a dataset.
    for batch in stream.batches(1_000).take(3) {
        let dataset = batch.dataset()?;
        assert_eq!(dataset.n_samples(), 1_000);
    }
    // ANCHOR_END: stream
    println!("first streamed row: {x:.2} -> {y:.2}; truth {truth:.1}");
    // A seed gives the same coefficients at every noise level, and `generate()` is the first
    // rows of the stream, however they're batched.
    assert_eq!(truth, data.coef);
    assert_eq!(x, data.x.row(0));
    let batch = MakeRegression::new()
        .with_seed(42)
        .stream()?
        .batches(250)
        .next()
        .expect("streams never end");
    assert_eq!(batch.x.slice(s![..200, ..]), data.x);

    // ANCHOR: blobs
    let blobs = MakeBlobs::new()
        .with_n_centers(4)
        .with_cluster_std(0.5)
        .with_seed(1)
        .generate()?;
    // `blobs.y` says which of `blobs.centers` each row was drawn around.
    // ANCHOR_END: blobs
    println!("blob centres:\n{:.2}", blobs.centers);
    // Four centres in the box (-10, 10), and each row close to the centre it was drawn around.
    assert_eq!(blobs.centers.nrows(), 4);
    assert!(blobs.centers.iter().all(|c| c.abs() < 10.0));
    for (row, &center) in blobs.x.outer_iter().zip(&blobs.y) {
        let offset = &row - &blobs.centers.row(center);
        assert!(offset.iter().all(|d| d.abs() < 2.5), "{offset}");
    }

    // ANCHOR: classification
    let classes = MakeClassification::new()
        .with_n_classes(3)
        .with_n_informative(2)
        .with_class_sep(2.0)
        .with_class_weights(vec![0.6, 0.3, 0.1])
        .with_seed(7)
        .generate()?;
    // ANCHOR_END: classification
    let sizes: Vec<usize> = (0..3)
        .map(|class| classes.y.iter().filter(|&&y| y == class).count())
        .collect();
    println!(
        "class sizes (after 1% flips): {sizes:?}; feature means {:.2}",
        classes.x.mean_axis(Axis(0)).expect("rows")
    );
    // Each class's corner has every coordinate ±2, the class_sep.
    assert_eq!(classes.centers.dim(), (3, 2));
    assert!(
        classes
            .centers
            .iter()
            .all(|c| (c.abs() - 2.0).abs() < 1e-12)
    );
    // Class sizes are their shares of 100 rows, give or take the 1% of rows flipped.
    assert_eq!(classes.x.dim(), (100, 20));
    for (size, share) in sizes.iter().zip([60, 30, 10]) {
        assert!(size.abs_diff(share) <= 2, "{sizes:?}");
    }
    Ok(())
}
