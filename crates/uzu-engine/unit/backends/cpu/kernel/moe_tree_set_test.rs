//! The set of the tree expert rule (`tree_set_choice`) against direct evaluations of its definition.

use rand::{RngExt, SeedableRng, rngs::SmallRng};
use rand_distr::{Distribution, Normal};
use uzu_engine_macros::uzu_test;

use super::{TREE_SET_KEPT_FLOOR, tree_set_choice};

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

/// K(S) of one row: the sum of its k largest values inside S, sorted from scratch (no incremental thresholds).
fn kept(
    row: &[f64],
    set: &[usize],
    k: usize,
) -> f64 {
    let mut inside: Vec<f64> = set.iter().map(|&e| row[e]).collect();
    inside.sort_by(|a, b| b.total_cmp(a));
    inside.iter().take(k).sum()
}

/// sum_n w[n] K[n](S).
fn covered(
    values: &[Vec<f64>],
    weights: &[f32],
    set: &[usize],
    k: usize,
) -> f64 {
    values.iter().zip(weights).map(|(row, &weight)| weight as f64 * kept(row, set, k)).sum()
}

/// The mass the set must cover: the floor's share of the weights, capped at the cover of every row's own top-k.
fn target(
    values: &[Vec<f64>],
    weights: &[f32],
    k: usize,
    mass_floor: f32,
) -> f64 {
    let all: Vec<usize> = (0..values[0].len()).collect();
    let total: f64 = weights.iter().map(|&w| w as f64).sum();
    (mass_floor as f64 * total).min(covered(values, weights, &all, k))
}

/// The rule by its definition in float64: start empty and, while S is empty or covers less than the target, add
/// argmax_e sum_n w[n] ln(1 + (K[n](S + e) - K[n](S)) / max(K[n](S), floor)), ties to the smaller index.
/// Returns the picks in order.
fn reference_picks(
    logits: &[Vec<f32>],
    weights: &[f32],
    k: usize,
    mass_floor: f32,
) -> Vec<usize> {
    let values = values(logits, k);
    let experts = logits[0].len();
    let target = target(&values, weights, k, mass_floor);
    let mut set: Vec<usize> = Vec::new();
    while (set.is_empty() || covered(&values, weights, &set, k) < target) && set.len() < experts {
        let base: Vec<f64> = values.iter().map(|row| kept(row, &set, k)).collect();
        let best = (0..experts)
            .filter(|e| !set.contains(e))
            .map(|e| {
                let mut grown = set.clone();
                grown.push(e);
                let gain: f64 = values
                    .iter()
                    .zip(weights)
                    .zip(&base)
                    .map(|((row, &weight), &before)| {
                        let rise = kept(row, &grown, k) - before;
                        weight as f64 * (1.0 + rise / before.max(TREE_SET_KEPT_FLOOR as f64)).ln()
                    })
                    .sum();
                (gain, e)
            })
            .fold(None, |best: Option<(f64, usize)>, (gain, e)| match best {
                Some((best_gain, _)) if best_gain >= gain => best,
                _ => Some((gain, e)),
            });
        set.push(best.unwrap().1);
    }
    set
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
    spread_case(rng, rows, experts, k, 1.5)
}

/// Logits of standard deviation `spread`: the larger, the sharper the routers and the smaller the kept shares early on.
fn spread_case(
    rng: &mut SmallRng,
    rows: usize,
    experts: usize,
    k: usize,
    spread: f32,
) -> Case {
    let normal = Normal::new(0.0f32, spread).unwrap();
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
    mass_floor: f32,
) -> (Vec<bool>, usize) {
    tree_set_choice(&case.logits, &case.weights, case.k, mass_floor)
}

fn members(taken: &[bool]) -> Vec<usize> {
    (0..taken.len()).filter(|&e| taken[e]).collect()
}

#[uzu_test]
fn greedy_matches_the_definition_evaluated_directly() {
    // Reference: the rule's definition with every K[n] recomputed in float64 at every candidate.
    let mut rng = SmallRng::seed_from_u64(21);
    let mut checked = 0;
    for (rows, experts, k) in [(1, 16, 2), (4, 32, 4), (8, 64, 8), (12, 48, 6), (16, 40, 8)] {
        for _ in 0..6 {
            let case = random_case(&mut rng, rows, experts, k);
            for mass_floor in [0.5f32, 0.8, 0.95, 1.0] {
                let (taken, size) = choose(&case, mass_floor);
                let mut expected = reference_picks(&case.logits, &case.weights, k, mass_floor);
                expected.sort();
                assert_eq!(members(&taken), expected, "rows {rows} experts {experts} k {k} floor {mass_floor}");
                assert_eq!(size, expected.len());
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 120);
}

#[uzu_test]
fn greedy_matches_the_definition_on_sharp_routers() {
    // Sharp routers leave rows keeping little after the first picks, where the gain's floor max(K, 1e-3) (not, say,
    // K + 1e-3) decides between close candidates: in float64 simulations of this setting the two differ on 1-3% of sets.
    let mut rng = SmallRng::seed_from_u64(27);
    for _ in 0..150 {
        let case = spread_case(&mut rng, 12, 24, 8, 4.0);
        for mass_floor in [0.5f32, 0.9] {
            let mut expected = reference_picks(&case.logits, &case.weights, case.k, mass_floor);
            expected.sort();
            assert_eq!(members(&choose(&case, mass_floor).0), expected, "floor {mass_floor}");
        }
    }
}

#[uzu_test]
fn a_higher_floor_extends_the_set() {
    // The picks do not depend on the floor, only where they stop: the sets of rising floors are nested.
    let mut rng = SmallRng::seed_from_u64(22);
    for _ in 0..8 {
        let case = random_case(&mut rng, 8, 64, 8);
        let sets: Vec<Vec<bool>> =
            [0.0f32, 0.3, 0.6, 0.8, 0.9, 0.95, 0.99, 1.0].iter().map(|&floor| choose(&case, floor).0).collect();
        for pair in sets.windows(2) {
            assert!(pair[0].iter().zip(&pair[1]).all(|(&lower, &higher)| !lower || higher), "{pair:?}");
        }
        assert_eq!(members(&sets[0]).len(), 1, "a floor of zero stops at the first expert");
    }
}

#[uzu_test]
fn the_set_covers_the_floor() {
    // Whatever the picks, the set stops only once the weighted kept mass reaches the (capped) floor.
    let mut rng = SmallRng::seed_from_u64(23);
    for _ in 0..10 {
        let case = random_case(&mut rng, 12, 96, 8);
        let values = values(&case.logits, case.k);
        for mass_floor in [0.4f32, 0.7, 0.9, 0.99] {
            let set = members(&choose(&case, mass_floor).0);
            let target = target(&values, &case.weights, case.k, mass_floor);
            // The f32 sums of the rule against float64: a few ulps of a sum of order 1-10.
            assert!(covered(&values, &case.weights, &set, case.k) >= target * (1.0 - 1e-5), "floor {mass_floor}");
        }
    }
}

#[uzu_test]
fn a_floor_of_one_keeps_every_weighted_rows_own_top_k() {
    // With the floor at the cover of all own experts, no weighted row may lose any of its own top-k; rows of zero
    // weight count for nothing.
    let mut rng = SmallRng::seed_from_u64(24);
    for _ in 0..6 {
        let mut case = random_case(&mut rng, 10, 80, 8);
        case.weights[3] = 0.0;
        case.weights[7] = 0.0;
        let taken = choose(&case, 1.0).0;
        for (row, &weight) in case.logits.iter().zip(&case.weights).filter(|(_, weight)| **weight > 0.0) {
            let mut ranked: Vec<usize> = (0..row.len()).collect();
            ranked.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
            assert!(ranked[..case.k].iter().all(|&e| taken[e]), "a row of weight {weight} lost an own expert");
        }
    }
}

#[uzu_test]
fn a_lone_certain_root_takes_the_shortest_prefix_of_its_ranking() {
    // With zero weight elsewhere only the root counts; for one row the gain grows with the value, so the picks follow
    // its ranking and stop at the first prefix whose values reach the floor (the root's own top-k at a floor of 1).
    let mut rng = SmallRng::seed_from_u64(25);
    let mut checked = 0;
    for _ in 0..12 {
        let mut case = random_case(&mut rng, 6, 48, 8);
        case.weights.iter_mut().skip(1).for_each(|w| *w = 0.0);
        let values = values(&case.logits, case.k);
        let mut ranked: Vec<usize> = (0..48).collect();
        ranked.sort_by(|&a, &b| values[0][b].total_cmp(&values[0][a]).then(a.cmp(&b)));
        for mass_floor in [0.5f32, 0.75, 0.9, 1.0] {
            let mut sum = 0.0f64;
            let length = ranked.iter().position(|&e| {
                sum += values[0][e];
                sum >= mass_floor as f64 - 1e-9
            });
            let length = length.map_or(case.k, |position| (position + 1).min(case.k));
            // Below 1, prefix sums within float rounding of the floor make the boundary ambiguous: skip them. At 1 the
            // floor is capped at the root's own top-k exactly.
            let prefix: f64 = ranked[..length].iter().map(|&e| values[0][e]).sum();
            let shorter: f64 = ranked[..length - 1].iter().map(|&e| values[0][e]).sum();
            let near = |sum: f64| (sum - mass_floor as f64).abs() < 1e-5;
            if mass_floor < 1.0 && (near(prefix) || near(shorter)) {
                continue;
            }
            let mut expected = ranked[..length].to_vec();
            expected.sort();
            assert_eq!(members(&choose(&case, mass_floor).0), expected, "floor {mass_floor}");
            checked += 1;
        }
    }
    assert!(checked >= 40, "only {checked} unambiguous cases");
}

#[uzu_test]
fn scaling_all_weights_by_a_power_of_two_keeps_the_set() {
    // Gains, the weighted cover and the floor all scale by c, and c = 4 is exact in binary floating point.
    let mut rng = SmallRng::seed_from_u64(26);
    for _ in 0..10 {
        let case = random_case(&mut rng, 8, 64, 8);
        let scaled = Case {
            weights: case.weights.iter().map(|w| w * 4.0).collect(),
            logits: case.logits.clone(),
            k: case.k,
        };
        for mass_floor in [0.6f32, 0.9, 1.0] {
            assert_eq!(choose(&case, mass_floor), choose(&scaled, mass_floor));
        }
    }
}
