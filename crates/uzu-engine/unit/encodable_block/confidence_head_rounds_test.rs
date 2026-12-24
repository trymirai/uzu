//! The weaver's whole loop with a confidence head, run by the engine's own code (`Weaver::encode_tree`) from frozen
//! inputs and random weights: the merged kernels against the separate ones they replace, and the finished tree against
//! the selection rule replayed on the host.

use std::{cmp::Reverse, ops::Range, sync::Arc};

use futures::executor::block_on;
use half::bf16;
use parking_lot::Mutex;
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use uzu_engine_macros::uzu_test;

use super::{ConfidenceHead, ConfidenceHeadRoundShape, ConfidenceHeadStep};
use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBuffer, CommandBufferEncoding, CommandBufferExecutable,
            CommandBufferPending, Context, Kernels,
            gpu_types::weaver::{
                CANDIDATES_MAX, FRONTIER_MAX_WIDTH, FRONTIER_NO_WINNER, FrontierIdx, TreeIdx, WeaverSelectionMode,
            },
            kernel::WeaverSelectKernel,
        },
        cpu::Cpu,
    },
    config::{
        confidence_head::ConfidenceHeadConfig,
        embedding::{AnyEmbeddingConfig, tied_embedding::TiedEmbeddingConfig},
        weaver::WeaverConfig,
    },
    data_type::DataType,
    encodable_block::{
        embedding::Embedding,
        weaver::{Weaver, WeaverTreeShape},
    },
    safetensors::ParameterLoader,
    tests::helpers::{buffer_to_vec, create_buffer, create_buffer_with_data, create_context, for_each_non_cpu_backend},
};

/// A round of the head as the kernels that ConfidenceHeadRound merges, in the order the weaver ran them: the
/// WeaverSelect children pass, ConfidenceHeadNodes, ConfidenceHeadEdges and the WeaverSelect frontier pass of the next
/// round. Each is a dispatch of its own, so every pass sees everything the ones before it wrote.
pub(super) struct SeparateRounds<B: Backend> {
    children: <B::Kernels as Kernels>::WeaverSelectKernel,
    frontier: <B::Kernels as Kernels>::WeaverSelectKernel,
    node_candidate_logits: Mutex<B::GlobalGpuBuffer>,
}

impl<B: Backend> SeparateRounds<B> {
    fn new(context: &B::Context) -> Self {
        let kernel =
            |mode| <B::Kernels as Kernels>::WeaverSelectKernel::new(context, 256, mode, false).expect("select kernel");
        Self {
            children: kernel(WeaverSelectionMode::Children),
            frontier: kernel(WeaverSelectionMode::Frontier),
            node_candidate_logits: Mutex::new(create_buffer::<B, f32>(
                context,
                (FRONTIER_MAX_WIDTH * CANDIDATES_MAX) as usize,
            )),
        }
    }

    pub(super) fn encode(
        &self,
        head: &ConfidenceHead<B>,
        step: &mut ConfidenceHeadStep<B>,
        shape: ConfidenceHeadRoundShape,
        residual_logits: impl BufferRef<Backend = B>,
        candidate_logits: impl BufferRef<Backend = B>,
        candidate_ids: impl BufferRef<Backend = B>,
        depth_seeds: impl BufferRef<Backend = B>,
        mut node_metadata: impl BufferMut<Backend = B>,
        mut node_valid: impl BufferMut<Backend = B>,
        mut node_token_ids: impl BufferMut<Backend = B>,
        mut node_ancestor_indices: impl BufferMut<Backend = B>,
        mut node_candidate_ids: impl BufferMut<Backend = B>,
        mut frontier: impl BufferMut<Backend = B>,
        mut packed_tree: impl BufferMut<Backend = B>,
        mut slot_ancestors: impl BufferMut<Backend = B>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) {
        let params = step.params;
        let capacity = params.tree_slot_count * params.children;
        let mut node_candidate_logits = self.node_candidate_logits.lock();
        head.encode_rows(step, node_metadata.as_ref(), node_valid.as_ref(), command_buffer);
        self.children.encode(
            Some(residual_logits),
            Some(depth_seeds),
            frontier.reborrow(),
            packed_tree.reborrow(),
            None::<&mut B::GlobalGpuBuffer>,
            None::<&mut B::GlobalGpuBuffer>,
            node_metadata.reborrow(),
            None::<&mut B::GlobalGpuBuffer>,
            node_valid.reborrow(),
            candidate_ids,
            candidate_logits,
            node_candidate_ids.reborrow(),
            &mut *node_candidate_logits,
            shape.rows,
            u32::from(shape.children_from_pool),
            params.candidates,
            params.children,
            params.vocab_size,
            capacity,
            params.tree_slot_count,
            0,
            shape.next_start_slot,
            shape.ancestor_stride,
            shape.lookahead_count,
            shape.candidate_depth_count,
            shape.noise_scale,
            None,
            command_buffer,
        );
        head.nodes.encode(
            residual_logits,
            candidate_logits,
            &step.pool_features,
            &step.round_metadata,
            &step.round_valid,
            &step.draft,
            &mut step.scores,
            &mut step.nodes,
            &mut step.node_inputs,
            params,
            shape.rows,
            command_buffer,
        );
        head.edges.encode(
            Some(&step.round_metadata),
            Some(&step.round_valid),
            Some(candidate_ids),
            Some(&step.pool_features),
            &mut step.slot_rows,
            Some(&mut step.row_slots),
            &step.nodes,
            None::<&B::ScratchBuffer>,
            None::<&B::ScratchBuffer>,
            &head.token_features,
            &mut step.child_numbers,
            &mut step.child_pools,
            &step.scores,
            frontier.reborrow(),
            packed_tree.reborrow(),
            Some(&mut step.child_inputs),
            params,
            shape.rows,
            command_buffer,
        );
        if shape.next_rows == 0 {
            return;
        }
        self.frontier.encode(
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            frontier.reborrow(),
            packed_tree.reborrow(),
            Some(slot_ancestors.reborrow()),
            Some(node_token_ids.reborrow()),
            node_metadata.reborrow(),
            Some(node_ancestor_indices.reborrow()),
            node_valid.reborrow(),
            candidate_ids,
            candidate_logits,
            node_candidate_ids.reborrow(),
            &mut *node_candidate_logits,
            0,
            0,
            params.candidates,
            params.children,
            params.vocab_size,
            capacity,
            params.tree_slot_count,
            shape.next_rows,
            shape.next_start_slot,
            shape.ancestor_stride,
            shape.lookahead_count,
            shape.candidate_depth_count,
            shape.noise_scale,
            None,
            command_buffer,
        );
    }
}

// A small target and drafter around a head of the shipped width (64, pools of 16, edges of 128, a tree block of 256).
const VOCAB: u32 = 4096;
const TARGET_DIM: u32 = 64;
const WEAVER_DIM: u32 = 256;
const WEAVER_HEAD_DIM: u32 = 128;
const WEAVER_HIDDEN: u32 = 256;
const WEAVER_LAYERS: u32 = 2;
const HEAD_DIM: u32 = 64;
const POOL_DIM: u32 = 16;
const EDGE_DIM: u32 = 128;
const BLOCK_DIM: u32 = 256;
const BLOCK_HIDDEN: u32 = 512;
const BLOCK_HEADS: u32 = 4;
const MAX_DEPTH: u32 = 15;
const EXPAND: u32 = 4;
const ROOT_TOKEN: u32 = 7;
/// Copied before every tree, so that a tree starts from memory and not from what the last one left in the caches.
const EVICTED_BYTES: usize = 64 << 20;

/// A tree of `rounds` rounds with `children` children per expanded node, at most `depth` tokens deep with the root.
#[derive(Clone, Copy, Debug)]
struct Tree {
    rounds: u32,
    children: u32,
    depth: u32,
    noise_scale: f32,
}

/// The trees of the shipped models: Qwen4 and Inkling, then the 9B and 27B.
const SMALL: Tree = Tree {
    rounds: 8,
    children: 4,
    depth: 8,
    noise_scale: 0.8,
};
const LARGE: Tree = Tree {
    rounds: 16,
    children: 4,
    depth: 16,
    noise_scale: 0.8,
};
/// Runs out of nodes to expand: some rounds hold a single such node next to three that only pass through, whose
/// threadgroups finish long before it does.
const UNEVEN: Tree = Tree {
    rounds: 8,
    children: 3,
    depth: 4,
    noise_scale: 0.8,
};
/// Noise that rounds away next to a logit, for the scores that `Scores::Tied` makes equal.
const NOISELESS: Tree = Tree {
    noise_scale: 1e-20,
    ..SMALL
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Scores {
    Random,
    /// The draft gives its tokens in pairs of equal logits, the weaver adds nothing and the head scores a child by its
    /// logits alone: siblings tie, and so do the children of tied nodes.
    Tied,
}

impl Tree {
    fn shape(self) -> WeaverTreeShape {
        WeaverTreeShape {
            tree_budget: 8,
            max_depth: self.depth,
            dflash_depth: MAX_DEPTH + 1,
            rounds: self.rounds,
            expand_per_round: EXPAND,
            expand_width: self.children,
            noise_scale: self.noise_scale,
            prune_noise_scale: None,
        }
    }

    fn slots(self) -> usize {
        self.shape().slot_count() as usize
    }
}

struct Tensors {
    rng: SmallRng,
    header: serde_json::Value,
    data: Vec<u8>,
}

impl Tensors {
    fn add(
        &mut self,
        name: &str,
        data_type: DataType,
        shape: &[u32],
        values: &[f32],
    ) {
        assert_eq!(values.len(), shape.iter().product::<u32>() as usize, "{name}");
        let start = self.data.len();
        match data_type {
            DataType::F32 => self.data.extend_from_slice(bytemuck::cast_slice(values)),
            DataType::BF16 => {
                let values = values.iter().copied().map(bf16::from_f32).collect::<Vec<_>>();
                self.data.extend_from_slice(bytemuck::cast_slice(&values));
            },
            _ => unreachable!(),
        }
        self.header[name] =
            serde_json::json!({"dtype": data_type, "shape": shape, "data_offsets": [start, self.data.len()]});
    }

    fn normal(
        &mut self,
        count: usize,
        scale: f32,
    ) -> Vec<f32> {
        (0..count)
            .map(|_| {
                let (radius, angle) = (self.rng.random::<f32>(), self.rng.random::<f32>());
                (-2.0 * (1.0 - radius).ln()).sqrt() * (std::f32::consts::TAU * angle).cos() * scale
            })
            .collect()
    }

    /// Weights of a dense layer with outputs of the size of its inputs, small biases.
    fn dense(
        &mut self,
        name: &str,
        weights: &str,
        inputs: u32,
        outputs: u32,
        biases: bool,
    ) {
        let values = self.normal((inputs * outputs) as usize, (inputs as f32).recip().sqrt());
        self.add(&format!("{name}.{weights}"), DataType::BF16, &[outputs, inputs], &values);
        if biases {
            let values = self.normal(outputs as usize, 0.1);
            self.add(&format!("{name}.biases"), DataType::BF16, &[outputs], &values);
        }
    }

    fn linear(
        &mut self,
        name: &str,
        inputs: u32,
        outputs: u32,
        biases: bool,
    ) {
        self.header["__metadata__"][format!("{name}.weights.spec")] =
            r#"{"type": "FullPrecisionSpec", "layout": "output_input"}"#.into();
        self.dense(name, "weights.weights", inputs, outputs, biases);
    }

    /// The layer norm of a module (separate scales and biases), or the packed (2, width) form of the head's kernels.
    fn norm(
        &mut self,
        name: &str,
        width: u32,
        biases: bool,
    ) {
        self.add(&format!("{name}.scales"), DataType::F32, &[width], &vec![1.0; width as usize]);
        if biases {
            let values = self.normal(width as usize, 0.1);
            self.add(&format!("{name}.biases"), DataType::F32, &[width], &values);
        }
    }

    fn packed_norm(
        &mut self,
        name: &str,
        width: u32,
    ) {
        let mut values = vec![1.0; width as usize];
        values.extend(self.normal(width as usize, 0.1));
        self.add(name, DataType::BF16, &[2, width], &values);
    }

    fn clear(
        &mut self,
        name: &str,
    ) {
        let offset = |index: usize| self.header[name]["data_offsets"][index].as_u64().expect("offset") as usize;
        let range = offset(0)..offset(1);
        self.data[range].fill(0);
    }

    /// The target's embedding, a weaver and a confidence head.
    fn new(scores: Scores) -> Self {
        let mut tensors = Self {
            rng: SmallRng::seed_from_u64(3),
            header: serde_json::json!({"__metadata__": {
                "embedding.spec": r#"{"type": "FullPrecisionSpec", "layout": "input_output"}"#,
            }}),
            data: Vec::new(),
        };
        let t = &mut tensors;
        let values = t.normal((VOCAB * TARGET_DIM) as usize, 1.0);
        t.add("embedding.weights", DataType::BF16, &[VOCAB, TARGET_DIM], &values);

        t.norm("weaver.embedding_norm", TARGET_DIM, false);
        t.norm("weaver.hidden_state_norm", TARGET_DIM, false);
        t.norm("weaver.output_norm", WEAVER_DIM, false);
        t.linear("weaver.embedding_projection", TARGET_DIM, WEAVER_DIM, true);
        t.linear("weaver.hidden_state_projection", TARGET_DIM, WEAVER_DIM, true);
        t.linear("weaver.query_projection", WEAVER_DIM, TARGET_DIM, false);
        for layer in 0..WEAVER_LAYERS {
            let name = |part: &str| format!("weaver.blocks.{layer}.{part}");
            t.norm(&name("pre_attention_norm"), WEAVER_DIM, false);
            t.norm(&name("pre_mlp_norm"), WEAVER_DIM, false);
            t.linear(&name("qkv_projection"), WEAVER_DIM, 3 * WEAVER_DIM, false);
            t.linear(&name("out_projection"), WEAVER_DIM, WEAVER_DIM, false);
            t.linear(&name("mlp.up_projection"), WEAVER_DIM, 2 * WEAVER_HIDDEN, true);
            t.linear(&name("mlp.down_projection"), WEAVER_HIDDEN, WEAVER_DIM, true);
        }

        for part in ["draft", "token"] {
            t.norm(&format!("head.{part}_norm"), TARGET_DIM, true);
            t.linear(&format!("head.{part}_projection"), TARGET_DIM, HEAD_DIM, true);
        }
        t.dense("head.pool_set.entry", "weights", 3, POOL_DIM, true);
        t.dense("head.pool_set.hidden", "weights", POOL_DIM, POOL_DIM, true);
        t.dense("head.pool_set.out", "weights", 2 * POOL_DIM, HEAD_DIM, true);
        t.add("head.slot.stats", DataType::BF16, &[2, 4], &[-5.0, 0.0, 0.5, 100.0, 2.0, 2.0, 1.5, 100.0]);
        let inputs = 3 * HEAD_DIM + 4;
        t.packed_norm("head.edge.input_norm", inputs);
        t.packed_norm("head.edge.block_norm", HEAD_DIM);
        t.packed_norm("head.edge.final_norm", HEAD_DIM);
        t.dense("head.edge.entry", "weights", inputs, HEAD_DIM, true);
        t.dense("head.edge.up", "weights", HEAD_DIM, EDGE_DIM, true);
        t.dense("head.edge.down", "weights", EDGE_DIM, HEAD_DIM, true);
        t.dense("head.edge.readout", "weights", HEAD_DIM, 3, true);
        t.linear("head.tree.node_in", HEAD_DIM, BLOCK_DIM, true);
        t.linear("head.tree.child_in", HEAD_DIM + 4, BLOCK_DIM, true);
        t.linear("head.tree.couple_node", BLOCK_DIM, HEAD_DIM, true);
        t.linear("head.tree.couple_child", BLOCK_DIM, HEAD_DIM, true);
        t.norm("head.tree.final_norm", BLOCK_DIM, true);
        let values = t.normal(((MAX_DEPTH + 1) * BLOCK_DIM) as usize, 0.1);
        t.add("head.tree.depth_embedding", DataType::BF16, &[MAX_DEPTH + 1, BLOCK_DIM], &values);
        let values = t.normal((BLOCK_HEADS * 6) as usize, 0.1);
        t.add("head.tree.relation_bias", DataType::BF16, &[BLOCK_HEADS, 6], &values);
        t.norm("head.tree.layers.0.attention_norm", BLOCK_DIM, true);
        t.norm("head.tree.layers.0.mlp_norm", BLOCK_DIM, true);
        t.linear("head.tree.layers.0.qkv", BLOCK_DIM, 3 * BLOCK_DIM, true);
        t.linear("head.tree.layers.0.out", BLOCK_DIM, BLOCK_DIM, true);
        t.linear("head.tree.layers.0.up", BLOCK_DIM, BLOCK_HIDDEN, true);
        t.linear("head.tree.layers.0.down", BLOCK_HIDDEN, BLOCK_DIM, true);
        if scores == Scores::Tied {
            t.clear("weaver.query_projection.weights.weights");
            t.clear("head.edge.readout.weights");
        }
        tensors
    }

    fn write(&self) -> std::path::PathBuf {
        let header = serde_json::to_vec(&self.header).expect("header");
        let path = std::env::temp_dir().join(format!("uzu-confidence-head-{:016x}.safetensors", rand::random::<u64>()));
        std::fs::write(&path, [&(header.len() as u64).to_le_bytes()[..], &header, &self.data].concat())
            .expect("write weights");
        path
    }
}

fn norm_config(
    subtract_mean: bool,
    has_biases: bool,
) -> serde_json::Value {
    serde_json::json!({
        "epsilon": 1e-5, "scale_offset": null, "upcast_mode": "full_layer",
        "subtract_mean": subtract_mean, "has_scale": true, "has_biases": has_biases,
    })
}

struct Engine<B: Backend> {
    context: Arc<B::Context>,
    embedding: Embedding<B>,
    weaver: Weaver<B>,
    head: ConfidenceHead<B>,
    target_hidden: B::GlobalGpuBuffer,
    draft_hidden: B::GlobalGpuBuffer,
    draft_logits: B::GlobalGpuBuffer,
    root_token: B::GlobalGpuBuffer,
    evicting: [B::GlobalGpuBuffer; 2],
}

impl<B: Backend> Engine<B> {
    /// With `separate_kernels` neither the rounds nor the tree block use a kernel that merges several.
    fn new(
        separate_kernels: bool,
        scores: Scores,
    ) -> Self {
        let context = create_context::<B>();
        let mut tensors = Tensors::new(scores);
        let path = tensors.write();
        let loader = block_on(ParameterLoader::<B>::new(&path, &context)).expect("loader");
        std::fs::remove_file(&path).expect("remove weights");
        let tree = loader.tree();
        let embedding_config = AnyEmbeddingConfig::TiedEmbeddingConfig(TiedEmbeddingConfig {
            ty: Default::default(),
            input_scale: None,
            logit_scale: None,
            logit_soft_cap: None,
        });
        let (embedding, _) =
            block_on(Embedding::new(VOCAB, TARGET_DIM, DataType::BF16, &embedding_config, &tree, &context))
                .expect("embedding");
        let weaver_config: WeaverConfig = serde_json::from_value(serde_json::json!({
            "type": "WeaverConfig",
            "model_dim": WEAVER_DIM,
            "target_model_dim": TARGET_DIM,
            "target_embedding_dim": TARGET_DIM,
            "num_layers": WEAVER_LAYERS,
            "num_heads": WEAVER_DIM / WEAVER_HEAD_DIM,
            "hidden_dim": WEAVER_HIDDEN,
            "max_depth": MAX_DEPTH,
            "candidate_pool_size": CANDIDATES_MAX,
            "linear_config": {},
            "norm_config": norm_config(false, false),
            "rope_config": {
                "type": "UnscaledRoPEConfig", "base": 10000.0, "max_sequence_length": 64, "head_dim": WEAVER_HEAD_DIM,
            },
        }))
        .expect("weaver config");
        let weaver = block_on(Weaver::new(VOCAB, &weaver_config, None, &tree.subtree("weaver"), &context))
            .unwrap_or_else(|error| panic!("weaver: {error}"));
        let head_config: ConfidenceHeadConfig = serde_json::from_value(serde_json::json!({
            "model_dim": HEAD_DIM,
            "pool_hidden_dim": POOL_DIM,
            "edge_hidden_dim": EDGE_DIM,
            "logit_cap": 50.0,
            "max_depth": MAX_DEPTH,
            "norm_config": norm_config(true, true),
            "tree_attention_config": {
                "model_dim": BLOCK_DIM, "num_layers": 1, "num_heads": BLOCK_HEADS, "hidden_dim": BLOCK_HIDDEN,
            },
        }))
        .expect("head config");
        let mut head =
            block_on(ConfidenceHead::new(&head_config, &tree.subtree("head"), &embedding, MAX_DEPTH, &context))
                .expect("head");
        loader.assert_all_tensors_read().expect("every tensor belongs to a module");
        if separate_kernels {
            head.separate_rounds = Some(SeparateRounds::<B>::new(&context));
            head.tree_attention.as_mut().expect("tree block").use_separate_layers();
        }

        let mut hidden = |rows: u32| {
            let values = tensors.normal((rows * TARGET_DIM) as usize, 1.0);
            create_buffer_with_data::<B, bf16>(&context, &values.into_iter().map(bf16::from_f32).collect::<Vec<_>>())
        };
        let target_hidden = hidden(1);
        let draft_hidden = hidden(MAX_DEPTH + 1);
        let logits = tensors.normal((MAX_DEPTH * VOCAB) as usize, 2.0);
        let mut logits = logits.into_iter().map(bf16::from_f32).collect::<Vec<_>>();
        if scores == Scores::Tied {
            logits.chunks_exact_mut(2).for_each(|pair| pair[1] = pair[0]);
        }
        Self {
            target_hidden,
            draft_hidden,
            draft_logits: create_buffer_with_data::<B, bf16>(&context, &logits),
            root_token: create_buffer_with_data::<B, u32>(&context, &[ROOT_TOKEN]),
            evicting: [(); 2].map(|_| create_buffer::<B, u8>(&context, EVICTED_BYTES)),
            context,
            embedding,
            weaver,
            head,
        }
    }

    /// The packed tree and the frontier of one tree per seed. The noise differs between them, so what an earlier tree
    /// left in memory or in a cache is not what the next one has to read.
    fn trees(
        &mut self,
        tree: Tree,
        seeds: Range<u64>,
    ) -> Vec<Finished> {
        let mut finished = Vec::new();
        for seeds in seeds.collect::<Vec<_>>().chunks(8) {
            let mut command_buffer = self.context.create_command_buffer(None, None).expect("command buffer");
            let mut encoded = Vec::new();
            for seed in seeds {
                let [source, target] = &mut self.evicting;
                command_buffer.encode_copy(&*source, target);
                let mut rng = SmallRng::seed_from_u64(*seed);
                let depth_seeds = (0..MAX_DEPTH).map(|_| rng.random::<u64>()).collect::<Vec<_>>();
                let candidates = self
                    .weaver
                    .encode_candidates(&self.draft_logits, MAX_DEPTH, &mut command_buffer)
                    .expect("candidates");
                let encoded_tree = self
                    .weaver
                    .encode_tree(
                        &self.target_hidden,
                        &self.draft_hidden,
                        &self.embedding,
                        &candidates,
                        &depth_seeds,
                        &self.root_token,
                        tree.shape(),
                        Some(&self.head),
                        &mut command_buffer,
                    )
                    .expect("tree");
                // both have to outlive the commands that use them
                encoded.push((encoded_tree, candidates));
            }
            block_on(command_buffer.end_encoding().submit().wait_until_completed()).expect("completed");
            finished.extend(encoded.iter().map(|(encoded, _)| Finished {
                packed_tree: buffer_to_vec::<B, u32>(&self.context, encoded.packed_tree()),
                frontier: buffer_to_vec::<B, u32>(&self.context, encoded.frontier()),
            }));
        }
        finished
    }
}

#[derive(PartialEq, Eq)]
struct Finished {
    packed_tree: Vec<u32>,
    frontier: Vec<u32>,
}

impl Finished {
    /// The same nodes and children in the same places, scores up to rounding. Both sides run the same source, but the
    /// compiler rounds the last bit of a few edge scores in 100,000 differently in the merged kernel, and a path adds up
    /// to 15 edges: 16 units of 2^-23, relative to the score or to 1.
    fn assert_same_tree(
        &self,
        expected: &Self,
        name: &str,
    ) {
        const TOLERANCE: f32 = 16.0 * f32::EPSILON;
        let tree_scores = [TreeIdx::PathLogprobBits as usize, TreeIdx::EdgeLogprobBits as usize];
        let frontier_scores = [FrontierIdx::PathLogprobBits as usize, FrontierIdx::EdgeLogprobBits as usize];
        for (buffer, columns, scores, actual, expected) in [
            ("packed tree", TreeIdx::COUNT, tree_scores, &self.packed_tree, &expected.packed_tree),
            ("frontier", FrontierIdx::COUNT, frontier_scores, &self.frontier, &expected.frontier),
        ] {
            assert_eq!(actual.len(), expected.len());
            let rows = actual.len() / columns;
            for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                let (column, row) = (index / rows, index % rows);
                let same = if scores.contains(&column) {
                    let (actual, expected) = (f32::from_bits(*actual), f32::from_bits(*expected));
                    (actual - expected).abs() <= TOLERANCE * expected.abs().max(1.0)
                } else if buffer == "frontier" && column == FrontierIdx::PathScoreKey as usize {
                    // the bits of the path score in their numeric order
                    actual.abs_diff(*expected) <= 16
                } else {
                    actual == expected
                };
                assert!(same, "{name}: column {column}, row {row} of the {buffer}: {actual:#x} != {expected:#x}");
            }
        }
    }

    /// Rebuilds the tree from the finished frontier as WeaverSelect documents its frontier pass, one entry at a time:
    /// after a round, the EXPAND best entries among the children of all nodes expanded so far, those that can still be
    /// expanded first, then by path score, then by lower parent, token and index. Independent of the kernels: it only
    /// reads what they stored, and a selection made from stale entries does not replay.
    fn assert_replays(
        &self,
        tree: Tree,
        name: &str,
    ) {
        let slots = tree.slots();
        let children = tree.children as usize;
        let capacity = slots * children;
        let lookahead = tree.depth - 1;
        let stored = |field: TreeIdx, slot: usize| self.packed_tree[field as usize * slots + slot];
        let entry = |field: FrontierIdx, index: usize| self.frontier[field as usize * capacity + index];
        assert_eq!(
            [TreeIdx::TokenId, TreeIdx::ParentSlot, TreeIdx::Depth, TreeIdx::Valid].map(|field| stored(field, 0)),
            [ROOT_TOKEN, FRONTIER_NO_WINNER, 0, 1],
            "{name}: root"
        );
        let mut open = Vec::new();
        let mut first_slot = 0;
        for round in 0..tree.rounds {
            let rows = if round == 0 {
                1
            } else {
                EXPAND as usize
            };
            for slot in first_slot..first_slot + rows {
                let depth = stored(TreeIdx::Depth, slot);
                if stored(TreeIdx::Valid, slot) == 0 || depth >= lookahead {
                    continue;
                }
                for index in slot * children..(slot + 1) * children {
                    assert_eq!(entry(FrontierIdx::ParentSlot, index), slot as u32, "{name}: parent of entry {index}");
                    assert_eq!(entry(FrontierIdx::Depth, index), depth + 1, "{name}: depth of entry {index}");
                    open.push(index);
                }
            }
            first_slot += rows;
            if round + 1 == tree.rounds {
                break;
            }
            for slot in first_slot..first_slot + EXPAND as usize {
                let best = open.iter().copied().enumerate().max_by_key(|(_, index)| {
                    let field = |field| entry(field, *index);
                    (
                        field(FrontierIdx::Depth) < lookahead,
                        field(FrontierIdx::PathScoreKey) >> 1,
                        Reverse((field(FrontierIdx::ParentSlot), field(FrontierIdx::TokenId), *index)),
                    )
                });
                let expected = match best {
                    Some((position, index)) => {
                        open.remove(position);
                        [
                            entry(FrontierIdx::TokenId, index),
                            entry(FrontierIdx::ParentSlot, index),
                            entry(FrontierIdx::Depth, index),
                            entry(FrontierIdx::PathLogprobBits, index),
                            1,
                        ]
                    },
                    None => [0, FRONTIER_NO_WINNER, 0, 0, 0],
                };
                let fields =
                    [TreeIdx::TokenId, TreeIdx::ParentSlot, TreeIdx::Depth, TreeIdx::PathLogprobBits, TreeIdx::Valid];
                assert_eq!(fields.map(|field| stored(field, slot)), expected, "{name}: slot {slot}");
            }
        }
        let active = (0..capacity).filter(|index| entry(FrontierIdx::Active, *index) != 0).collect::<Vec<_>>();
        open.sort_unstable();
        assert_eq!(active, open, "{name}: entries left in the frontier");
    }
}

/// `count` trees of each shape from the merged and from the separate kernels of one backend, in the same loop.
fn compare_trees<B: Backend>(
    scores: Scores,
    trees: &[(Tree, u64)],
    first_seed: u64,
) -> Vec<Finished> {
    let [mut merged, mut separate] = [false, true].map(|separate| Engine::<B>::new(separate, scores));
    let mut finished = Vec::new();
    for &(tree, count) in trees {
        let seeds = first_seed..first_seed + count;
        let expected = separate.trees(tree, seeds.clone());
        assert!(count == 1 || expected[0] != expected[1], "the noise has to change the tree");
        let actual = merged.trees(tree, seeds.clone());
        for ((actual, expected), seed) in actual.iter().zip(&expected).zip(seeds) {
            let name = format!("{tree:?} seed {seed}");
            actual.assert_same_tree(expected, &name);
            actual.assert_replays(tree, &name);
        }
        finished.extend(actual);
    }
    finished
}

#[uzu_test]
fn tree_of_merged_rounds_matches_the_separate_kernels() {
    // Differential, same backend and same loop: the merged kernels compute what the separate ones compute, so the whole
    // tree is the same, the tree block's refinement included. The uneven tree also catches a round that hands over
    // before its slowest threadgroup has written its children.
    compare_trees::<Cpu>(Scores::Random, &[(SMALL, 2), (UNEVEN, 3)], 0);
    for_each_non_cpu_backend!(|B| {
        compare_trees::<B>(Scores::Random, &[(SMALL, 3), (LARGE, 3), (UNEVEN, 24)], 0);
    });
}

#[uzu_test]
fn equal_scores_go_by_parent_and_token() {
    // Spec (WeaverSelect's frontier pass): among equal path scores the lower parent slot wins, then the lower token.
    // Checked against the separate kernels and against the rule replayed on the host.
    let has_ties = |finished: Vec<Finished>| {
        let [parents, keys] = [FrontierIdx::ParentSlot, FrontierIdx::PathScoreKey].map(|field| {
            let frontier = &finished[0].frontier;
            let capacity = frontier.len() / FrontierIdx::COUNT;
            &frontier[field as usize * capacity..][..capacity]
        });
        let entries = || parents.iter().zip(keys);
        assert!(
            entries().any(|(parent, key)| entries().any(|(other, same)| *key != 0 && key == same && parent != other)),
            "children of different parents have to tie"
        );
    };
    has_ties(compare_trees::<Cpu>(Scores::Tied, &[(NOISELESS, 1)], 0));
    for_each_non_cpu_backend!(|B| has_ties(compare_trees::<B>(Scores::Tied, &[(NOISELESS, 1)], 0)));
}

#[uzu_test]
fn last_threadgroup_of_a_round_reads_what_the_others_wrote() {
    // Stress: the frontier pass at the end of a merged round runs in one threadgroup and reads what the round's other
    // threadgroups wrote in the same dispatch. More than 1,000 such hand-overs, each compared with the separate
    // kernels, where a barrier lies between the writes and the reads. (A round hands over if it expanded more than
    // one node and another one follows.)
    let trees = [(SMALL, 96), (LARGE, 48)];
    assert!(trees.iter().map(|(tree, count)| u64::from(tree.rounds - 2) * count).sum::<u64>() > 1000);
    for_each_non_cpu_backend!(|B| {
        compare_trees::<B>(Scores::Random, &trees, 100);
    });
}
