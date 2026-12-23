use rand::{RngExt, SeedableRng, rngs::SmallRng};
use uzu_engine_macros::uzu_test;

use crate::backends::cpu::kernel::moe::select_tree_expert_set;

#[uzu_test]
fn test_moe_tree_smoothing_cpu_properties() {
    let mut rng = SmallRng::seed_from_u64(0x5eed_cafe);
    let n = 8usize;
    let e = 256usize;
    let k = 8usize;
    let logits: Vec<Vec<f32>> = (0..n).map(|_| (0..e).map(|_| rng.random_range(-4.0f32..4.0)).collect()).collect();
    let weights = vec![1.0, 0.72, 0.45, 0.28, 0.15, 0.08, 0.03, 0.0];

    // Monotonicity: larger rho produces a superset (same prefix of greedy selection).
    let s_70 = select_tree_expert_set(&logits, &weights, k, 0.70);
    let s_90 = select_tree_expert_set(&logits, &weights, k, 0.90);
    let s_95 = select_tree_expert_set(&logits, &weights, k, 0.95);
    let s_99 = select_tree_expert_set(&logits, &weights, k, 0.99);
    let s_100 = select_tree_expert_set(&logits, &weights, k, 1.0);
    assert!(!s_70.is_empty());
    assert!(
        s_70.len() <= s_90.len() && s_90.len() <= s_95.len() && s_95.len() <= s_99.len() && s_99.len() <= s_100.len()
    );
    assert_eq!(&s_90[..s_70.len()], &s_70[..]);
    assert_eq!(&s_95[..s_90.len()], &s_90[..]);
    assert_eq!(&s_99[..s_95.len()], &s_95[..]);
    assert_eq!(&s_100[..s_99.len()], &s_99[..]);

    // Scaling weights by a power of two leaves the selected set unchanged.
    let scaled_weights: Vec<f32> = weights.iter().map(|&w| w * 8.0).collect();
    assert_eq!(s_95, select_tree_expert_set(&logits, &scaled_weights, k, 0.95));
}
