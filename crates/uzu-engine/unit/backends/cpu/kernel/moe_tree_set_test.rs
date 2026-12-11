//! The set of the tree expert rule (`tree_set_choice`) against a direct evaluation of the rule's objective.

use rand::{RngExt, SeedableRng, rngs::SmallRng};
use rand_distr::{Distribution, Normal};
use uzu_engine_macros::uzu_test;

use super::tree_set_choice;
use crate::backends::common::kernel::moe::MoeTreeSetParameters;

/// Value of each expert at each row in float64: its softmax weight over all experts divided by the summed softmax weight
/// of the row's own top-k (ties to the smaller index).
fn values(
    logits: &[Vec<f32>],
    k: usize,
) -> Vec<Vec<f64>> {
    logits
        .iter()
        .map(|row| {
            let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let weights: Vec<f64> = row.iter().map(|&s| (s as f64 - top).exp()).collect();
            let mut ranked: Vec<usize> = (0..row.len()).collect();
            ranked.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
            let own: f64 = ranked[..k].iter().map(|&e| weights[e]).sum();
            weights.iter().map(|w| w / own).collect()
        })
        .collect()
}

/// F(S) = sum_n w[n] * (sum of the k largest values of row n inside S), sorted from scratch: no incremental thresholds.
fn kept_mixture(
    values: &[Vec<f64>],
    weights: &[f32],
    set: &[usize],
    k: usize,
) -> f64 {
    values
        .iter()
        .zip(weights)
        .map(|(row, &weight)| {
            let mut inside: Vec<f64> = set.iter().map(|&e| row[e]).collect();
            inside.sort_by(|a, b| b.total_cmp(a));
            weight as f64 * inside.iter().take(k).sum::<f64>()
        })
        .sum()
}

/// The rule's greedy by its definition: start empty, add argmax_e F(S + e) - F(S) (ties to the smaller index); the
/// first k additions are unconditional, then stop when the best gain is below the threshold or |S| = max_set.
fn reference_set(
    logits: &[Vec<f32>],
    weights: &[f32],
    k: usize,
    threshold: f32,
    max_set: usize,
) -> Vec<bool> {
    let values = values(logits, k);
    let experts = logits[0].len();
    let mut set: Vec<usize> = Vec::new();
    loop {
        let base = kept_mixture(&values, weights, &set, k);
        let best = (0..experts)
            .filter(|e| !set.contains(e))
            .map(|e| {
                let mut grown = set.clone();
                grown.push(e);
                (kept_mixture(&values, weights, &grown, k) - base, e)
            })
            .fold(None, |best: Option<(f64, usize)>, (gain, e)| match best {
                Some((best_gain, _)) if best_gain >= gain => best,
                _ => Some((gain, e)),
            });
        let Some((gain, expert)) = best else {
            break;
        };
        if set.len() >= k && (gain < threshold as f64 || set.len() >= max_set) {
            break;
        }
        set.push(expert);
    }
    (0..experts).map(|e| set.contains(&e)).collect()
}

struct Case {
    logits: Vec<Vec<f32>>,
    weights: Vec<f32>,
    k: usize,
}

fn random_case(
    rng: &mut SmallRng,
    rows: usize,
    experts: usize,
    k: usize,
) -> Case {
    let normal = Normal::new(0.0f32, 1.5).unwrap();
    let logits = (0..rows).map(|_| (0..experts).map(|_| normal.sample(rng)).collect()).collect();
    // The root is certain; the other nodes' acceptance probabilities spread over (0, 1).
    let weights = (0..rows)
        .map(|row| {
            if row == 0 {
                1.0
            } else {
                rng.random_range(0.0f32..1.0).powi(2)
            }
        })
        .collect();
    Case {
        logits,
        weights,
        k,
    }
}

fn choose(
    case: &Case,
    threshold: f32,
    max_set: u32,
) -> (Vec<bool>, usize) {
    tree_set_choice(
        &case.logits,
        &case.weights,
        case.k,
        MoeTreeSetParameters {
            threshold,
            max_set,
            apply: true,
        },
    )
}

#[uzu_test]
fn greedy_matches_the_objective_evaluated_directly() {
    // Reference: the rule's definition with F(S) recomputed in float64 at every candidate.
    let mut rng = SmallRng::seed_from_u64(11);
    let mut checked = 0;
    for (rows, experts, k) in [(1, 16, 2), (4, 32, 4), (8, 64, 8), (12, 48, 6), (16, 40, 8)] {
        for _ in 0..6 {
            let case = random_case(&mut rng, rows, experts, k);
            for threshold in [0.003f32, 0.03, 0.3] {
                let max_set = (experts / 2) as u32;
                let (taken, size) = choose(&case, threshold, max_set);
                let expected = reference_set(&case.logits, &case.weights, k, threshold, max_set as usize);
                assert_eq!(taken, expected, "rows {rows} experts {experts} k {k} threshold {threshold}");
                assert_eq!(size, taken.iter().filter(|&&t| t).count());
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 90);
}

#[uzu_test]
fn an_unreachable_threshold_keeps_exactly_k_experts_of_largest_weighted_value() {
    // While |S| < k every node's threshold is 0, so the gain of e is u_e = sum_n w[n] v[n][e]: the first k are its top-k.
    let mut rng = SmallRng::seed_from_u64(12);
    let case = random_case(&mut rng, 8, 64, 8);
    let (taken, size) = choose(&case, f32::INFINITY, 64);
    assert_eq!(size, 8);
    let values = values(&case.logits, case.k);
    let u: Vec<f64> =
        (0..64).map(|e| values.iter().zip(&case.weights).map(|(row, &w)| w as f64 * row[e]).sum()).collect();
    let mut ranked: Vec<usize> = (0..64).collect();
    ranked.sort_by(|&a, &b| u[b].total_cmp(&u[a]).then(a.cmp(&b)));
    for (rank, &expert) in ranked.iter().enumerate() {
        assert_eq!(taken[expert], rank < 8, "expert {expert} of rank {rank}");
    }
}

#[uzu_test]
fn a_lone_certain_root_keeps_its_own_top_k() {
    // With zero weight elsewhere only the root counts, and outside its own top-k no expert has a positive gain once
    // the k own experts are in (their values are the k largest).
    let mut rng = SmallRng::seed_from_u64(13);
    let mut case = random_case(&mut rng, 6, 48, 8);
    case.weights.iter_mut().skip(1).for_each(|w| *w = 0.0);
    let (taken, size) = choose(&case, 1e-6, 48);
    assert_eq!(size, 8);
    let root = &case.logits[0];
    let mut ranked: Vec<usize> = (0..48).collect();
    ranked.sort_by(|&a, &b| root[b].total_cmp(&root[a]).then(a.cmp(&b)));
    for (rank, &expert) in ranked.iter().enumerate() {
        assert_eq!(taken[expert], rank < 8);
    }
}

#[uzu_test]
fn scaling_weights_and_threshold_together_keeps_the_set() {
    // F(S) - tau |S| scales by c when both the weights and tau do; c = 4 is exact in binary floating point.
    let mut rng = SmallRng::seed_from_u64(14);
    for _ in 0..10 {
        let case = random_case(&mut rng, 8, 64, 8);
        let scaled = Case {
            weights: case.weights.iter().map(|w| w * 4.0).collect(),
            logits: case.logits.clone(),
            k: case.k,
        };
        assert_eq!(choose(&case, 0.01, 64), choose(&scaled, 0.04, 64));
    }
}

#[uzu_test]
fn the_cap_and_the_threshold_bound_the_set() {
    // max_set is a hard cap; a smaller threshold never yields a smaller set (gains only shrink as S grows).
    let mut rng = SmallRng::seed_from_u64(15);
    let case = random_case(&mut rng, 16, 128, 8);
    let (_, capped) = choose(&case, 0.0, 20);
    assert_eq!(capped, 20);
    let sizes: Vec<usize> = [0.1f32, 0.03, 0.01, 0.003, 0.001].iter().map(|&t| choose(&case, t, 128).1).collect();
    assert!(sizes.windows(2).all(|pair| pair[0] <= pair[1]), "{sizes:?}");
}
