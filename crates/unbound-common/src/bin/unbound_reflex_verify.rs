use std::env;
use std::fs;
use unbound_common::onchain::{eval_reflex_bitnet, REFLEX_IN_DIM, REFLEX_WEIGHTS_BLOB_SIZE};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() != 3 {
        eprintln!("Usage: unbound-reflex-verify <reflex_weights.bin> <features_json>");
        std::process::exit(2);
    }
    let weights = fs::read(&args[1])?;
    if weights.len() != REFLEX_WEIGHTS_BLOB_SIZE {
        return Err(format!(
            "expected {} weight bytes, got {}",
            REFLEX_WEIGHTS_BLOB_SIZE,
            weights.len()
        )
        .into());
    }
    let feat_vec: Vec<i8> = serde_json::from_str(&fs::read_to_string(&args[2])?)?;
    if feat_vec.len() != REFLEX_IN_DIM {
        return Err(format!("expected {} i8 features, got {}", REFLEX_IN_DIM, feat_vec.len()).into());
    }
    let mut features = [0i8; REFLEX_IN_DIM];
    features.copy_from_slice(&feat_vec);

    let logits = eval_reflex_bitnet(&weights, &features)
        .map_err(|e| format!("eval_reflex_bitnet failed: {e:?}"))?;
    println!("{}", serde_json::to_string(&logits)?);
    Ok(())
}
