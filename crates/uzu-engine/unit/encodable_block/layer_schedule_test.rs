use std::collections::BTreeSet;

use proptest::{collection::vec, option, prelude::*, sample::Index};
use serde::de::DeserializeOwned;
use serde_json::json;
use uzu_engine_macros::uzu_test;

use super::{CacheStep, LayerId, LayerSchedule, LoopAction, ReadoutStep, ScheduleError, StateId, StepState};
use crate::config::{
    stream_op::AnyStreamOpConfig,
    transformer::TransformerConfig,
    transformer_layer::{MixerSublayerConfig, MlpSublayerConfig, SublayerConfigCommon, TransformerLayerConfig},
};

fn tagged<T: DeserializeOwned>(value: serde_json::Value) -> T {
    serde_json::from_value(value).unwrap()
}

/// A layer that only owns its KV cache. Everything [`LayerSchedule`] doesn't read is a placeholder. Every layer
/// starts an attention residual block, so any layer can be a loop entry.
fn layer() -> TransformerLayerConfig {
    let common = |connection_config| SublayerConfigCommon {
        pre_norm_config: None,
        conv_config: None,
        post_norm_config: None,
        connection_config,
        output_conv_config: None,
    };

    TransformerLayerConfig {
        prologue_configs: [].into(),
        mixer: MixerSublayerConfig {
            common: common(Some(tagged(json!({
                "type": "AttnResQKVReadConfig",
                "read_mode": "shared",
                "starts_block": true,
                "message_gate_config": null,
            })))),
            body_config: tagged(json!({
                "type": "ShortConvConfig",
                "in_projection_config": {},
                "conv_config": { "has_biases": false },
                "out_projection_config": {},
                "kernel_size": 1,
            })),
        },
        mlp: MlpSublayerConfig {
            common: common(None),
            body_config: tagged(json!({
                "type": "DenseMLPConfig",
                "linear_config": {},
                "activation": { "type": "SiLU", "alpha": 1.0, "soft_cap": null },
                "has_up_biases": false,
                "has_down_biases": false,
                "gate_clipping": null,
                "up_clipping": null,
                "up_soft_cap": null,
            })),
        },
        epilogue_configs: [].into(),
        hidden_dim: None,
        kv_source_layer_index: None,
        rope_config: None,
    }
}

fn ngram_injection() -> AnyStreamOpConfig {
    tagged(json!({
        "type": "NGramInjectionConfig",
        "hash_config": {
            "token_vocab_size": 1,
            "ngram_size": 2,
            "heads_per_ngram": 1,
            "eos_token_id": 0,
            "multipliers": [1],
            "head_vocab_sizes": [1],
        },
        "linear_config": {},
        "norm_config": {
            "epsilon": 1e-6,
            "scale_offset": null,
            "upcast_mode": "only_normalization",
            "subtract_mean": false,
            "has_scale": true,
            "has_biases": false,
        },
        "conv_config": { "has_biases": false },
        "embedding_dim": 1,
        "conv_kernel_size": 1,
    }))
}

/// One [`layer`] per entry, sharing the KV cache of the given layer if any.
fn layers(kv_sources: &[Option<u32>]) -> Vec<TransformerLayerConfig> {
    kv_sources
        .iter()
        .map(|&kv_source_layer_index| TransformerLayerConfig {
            kv_source_layer_index,
            ..layer()
        })
        .collect()
}

fn schedule(
    layers: Vec<TransformerLayerConfig>,
    layer_order: Option<&[u32]>,
    hidden_targets: Option<&[u32]>,
) -> Result<LayerSchedule, ScheduleError> {
    let config = TransformerConfig {
        residual_config: tagged(json!({ "type": "BlockAttnResConfig", "epsilon": 1e-6 })),
        layer_configs: layers.into(),
        output_norm_config: None,
        model_dim: 1,
        hidden_dim: 1,
        layer_order: layer_order.map(Box::from),
    };
    LayerSchedule::new(&config, hidden_targets)
}

fn owned(
    layer: u32,
    state: u32,
) -> CacheStep {
    CacheStep {
        layer: LayerId(layer),
        state: StepState::Owned(StateId(state)),
        loop_action: None,
        captures_hidden: false,
    }
}

fn shared(
    layer: u32,
    state: u32,
) -> CacheStep {
    CacheStep {
        state: StepState::Shared(StateId(state)),
        ..owned(layer, state)
    }
}

fn readout(
    layer: u32,
    state: u32,
) -> ReadoutStep {
    ReadoutStep {
        layer: LayerId(layer),
        state: StateId(state),
        captures_hidden: false,
    }
}

impl CacheStep {
    fn start(self) -> Self {
        Self {
            loop_action: Some(LoopAction::Start),
            ..self
        }
    }

    fn restart(self) -> Self {
        Self {
            loop_action: Some(LoopAction::Restart),
            ..self
        }
    }

    fn hidden(self) -> Self {
        Self {
            captures_hidden: true,
            ..self
        }
    }
}

fn build(
    kv_sources: &[Option<u32>],
    layer_order: Option<&[u32]>,
    hidden_targets: Option<&[u32]>,
) -> LayerSchedule {
    schedule(layers(kv_sources), layer_order, hidden_targets).unwrap()
}

#[uzu_test]
fn trailing_shared_layers_become_readout_steps() {
    let schedule = build(&[None, None, Some(0), Some(1)], None, None);

    assert_eq!(*schedule.cache_steps, [owned(0, 0), owned(1, 1)]);
    assert_eq!(*schedule.readout_steps, [readout(2, 0), readout(3, 1)]);
}

#[uzu_test]
fn shared_layer_feeding_an_owning_layer_stays_a_cache_step() {
    // Layer 1 writes no state, but layer 2 does and depends on layer 1's output.
    let schedule = build(&[None, Some(0), None], None, None);

    assert_eq!(*schedule.cache_steps, [owned(0, 0), shared(1, 0), owned(2, 1)]);
    assert!(schedule.readout_steps.is_empty());
}

#[uzu_test]
fn trailing_shared_ngram_layer_stays_a_cache_step() {
    let mut layers = layers(&[None, Some(0), Some(0)]);
    layers[1].prologue_configs = [ngram_injection()].into();
    let schedule = schedule(layers, None, None).unwrap();

    assert_eq!(*schedule.cache_steps, [owned(0, 0), shared(1, 0)]);
    assert_eq!(*schedule.readout_steps, [readout(2, 0)]);
    assert_eq!(schedule.first_ngram_step, Some(1));
}

#[uzu_test]
fn pre_ngram_steps_stop_at_first_ngram_visit() {
    let mut layers = layers(&[None; 3]);
    layers[2].prologue_configs = [ngram_injection()].into();
    let schedule = schedule(layers, Some(&[0, 1, 0, 1, 2]), None).unwrap();

    assert_eq!(schedule.first_ngram_step, Some(4));
    assert_eq!(build(&[None; 3], Some(&[0, 1, 0, 1, 2]), None).first_ngram_step, None);
}

#[uzu_test]
fn loop_starts_at_first_visit_and_restarts_at_jump_back() {
    let schedule = build(&[None; 4], Some(&[0, 1, 2, 1, 2, 3]), None);

    assert_eq!(
        *schedule.cache_steps,
        [owned(0, 0), owned(1, 1).start(), owned(2, 2), owned(1, 3).restart(), owned(2, 4), owned(3, 5)]
    );
    assert!(schedule.readout_steps.is_empty());
}

#[uzu_test]
fn single_layer_loop_restarts_into_itself() {
    let schedule = build(&[None; 2], Some(&[0, 0, 1]), None);

    assert_eq!(*schedule.cache_steps, [owned(0, 0).start(), owned(0, 1).restart(), owned(1, 2)]);
}

#[uzu_test]
fn repeated_passes_share_one_start() {
    let schedule = build(&[None; 3], Some(&[0, 1, 1, 1, 2]), None);

    assert_eq!(
        *schedule.cache_steps,
        [owned(0, 0), owned(1, 1).start(), owned(1, 2).restart(), owned(1, 3).restart(), owned(2, 4)]
    );
}

#[uzu_test]
fn separate_loops_each_get_a_start() {
    let schedule = build(&[None; 4], Some(&[0, 1, 0, 1, 2, 3, 2, 3]), None);

    assert_eq!(
        *schedule.cache_steps,
        [
            owned(0, 0).start(),
            owned(1, 1),
            owned(0, 2).restart(),
            owned(1, 3),
            owned(2, 4).start(),
            owned(3, 5),
            owned(2, 6).restart(),
            owned(3, 7),
        ]
    );
}

#[uzu_test]
fn hidden_targets_are_step_indices() {
    // Step 2 is the second visit to layer 0; matching on layer index would capture step 0 instead.
    let schedule = build(&[None; 2], Some(&[0, 1, 0, 1]), Some(&[2]));

    assert_eq!(*schedule.cache_steps, [owned(0, 0).start(), owned(1, 1), owned(0, 2).restart().hidden(), owned(1, 3)]);
    assert_eq!(schedule.hidden_capture_count, 1);
}

#[uzu_test]
fn hidden_target_on_readout_step() {
    let schedule = build(&[None, None, Some(0)], None, Some(&[0, 2]));

    assert_eq!(*schedule.cache_steps, [owned(0, 0).hidden(), owned(1, 1)]);
    assert_eq!(
        *schedule.readout_steps,
        [ReadoutStep {
            captures_hidden: true,
            ..readout(2, 0)
        }]
    );
    assert_eq!(schedule.hidden_capture_count, 2);
    assert!(schedule.has_readout_hiddens);
}

#[uzu_test]
fn rejects_invalid_configs() {
    use ScheduleError::*;

    let cases: &[(&str, &[Option<u32>], Option<&[u32]>, Option<&[u32]>, ScheduleError)] = &[
        ("no layers", &[], None, None, NoSteps),
        ("empty order", &[None], Some(&[]), None, NoSteps),
        ("order starts past layer 0", &[None; 2], Some(&[1, 0, 1]), None, SkippedLayerIndex(0)),
        ("order skips a layer", &[None; 3], Some(&[0, 2, 1]), None, SkippedLayerIndex(1)),
        ("order never reaches the last layer", &[None; 3], Some(&[0, 1, 0, 1]), None, SkippedLayerIndex(2)),
        (
            "order references a missing layer",
            &[None],
            Some(&[0, 1]),
            None,
            LayerIndexOutOfBounds {
                index: 1,
                len: 1,
            },
        ),
        ("loop over a KV-sharing layer", &[None, Some(0)], Some(&[0, 1, 0, 1]), None, LoopingAndSharedKVCache(1)),
        ("KV source is a later layer", &[Some(1), None], None, None, SharedNotIntoOwned(0, 1)),
        ("KV source is itself shared", &[None, Some(0), Some(1)], None, None, SharedNotIntoOwned(2, 1)),
        (
            "KV source is out of range",
            &[None, Some(5)],
            None,
            None,
            LayerIndexOutOfBounds {
                index: 5,
                len: 2,
            },
        ),
        ("hidden targets unsorted", &[None; 3], None, Some(&[2, 1]), HiddenIndicesOutOfOrder(1)),
        ("hidden targets duplicated", &[None; 3], None, Some(&[1, 1]), HiddenIndicesOutOfOrder(1)),
        ("hidden target past the last step", &[None; 2], None, Some(&[2]), HiddenIndicesOutOfOrder(2)),
        (
            "hidden target before a loop restart",
            &[None; 2],
            Some(&[0, 1, 0, 1]),
            Some(&[1]),
            HiddenCaptureBeforeLoopRestart(1),
        ),
    ];

    for (name, kv_sources, layer_order, hidden_targets, expected) in cases {
        assert_eq!(schedule(layers(kv_sources), *layer_order, *hidden_targets).unwrap_err(), *expected, "{name}");
    }
}

/// A valid looped order: each step visits either the next unvisited layer or an already visited one, and every
/// layer is visited.
fn layer_order() -> impl Strategy<Value = (usize, Vec<u32>)> {
    (1..6usize, vec(option::of(any::<Index>()), 0..16)).prop_map(|(layer_count, moves)| {
        let mut order = vec![0];
        let mut max_visited = 0;
        for revisit in moves {
            match revisit {
                Some(index) => order.push(index.index(max_visited as usize + 1) as u32),
                None if max_visited + 1 < layer_count as u32 => {
                    max_visited += 1;
                    order.push(max_visited);
                },
                None => {},
            }
        }
        order.extend(max_visited + 1..layer_count as u32);
        (layer_count, order)
    })
}

#[uzu_test]
fn looped_schedule_follows_order() {
    proptest!(|((layer_count, order) in layer_order(), hidden_mask in vec(any::<bool>(), 32))| {
        let restarts_after = |step: usize| order.get(step + 1).is_some_and(|&next| next <= order[step]);
        let captures = |step: usize| hidden_mask[step] && !restarts_after(step);
        let hidden_targets = (0..order.len()).filter(|&step| captures(step)).map(|step| step as u32).collect::<Vec<_>>();
        let schedule = schedule(layers(&vec![None; layer_count]), Some(&order), Some(&hidden_targets)).unwrap();

        let restart_targets = order.windows(2).filter(|pair| pair[1] <= pair[0]).map(|pair| pair[1]).collect::<BTreeSet<_>>();
        let expected = order.iter().enumerate().map(|(step, &layer)| CacheStep {
            layer: LayerId(layer),
            state: StepState::Owned(StateId(step as u32)),
            loop_action: if step > 0 && layer <= order[step - 1] {
                Some(LoopAction::Restart)
            } else if restart_targets.contains(&layer) && !order[..step].contains(&layer) {
                Some(LoopAction::Start)
            } else {
                None
            },
            captures_hidden: captures(step),
        }).collect::<Vec<_>>();

        prop_assert_eq!(&*schedule.cache_steps, &*expected);
        prop_assert!(schedule.readout_steps.is_empty());
        prop_assert_eq!(schedule.hidden_capture_count as usize, hidden_targets.len());
    });
}
