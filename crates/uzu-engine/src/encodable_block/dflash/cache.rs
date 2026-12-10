use std::ops::Range;

use super::{DFlash, DFlashEncodeError};
use crate::{
    backends::common::{Backend, BufferMut, BufferRef, CommandBuffer, CommandBufferEncoding, Context},
    encodable_block::mixer::{
        MixerState,
        attention::{ATTENTION_SUFFIX_CAPACITY, AttentionState},
    },
    utils::size_for_shape::size_for_shape,
};

struct RolloverContext<B: Backend> {
    normalized_features: B::GlobalGpuBuffer,
    rope_positions: Range<u32>,
    row_bytes: usize,
}

enum ContextWrite {
    Append {
        rope_position: u32,
    },
    Replace,
}

pub struct DFlashState<B: Backend> {
    layer_states: Box<[AttentionState<B>]>,
    rope_position: u32,
    context_length: u32,
    max_rope_length: u32,
    rollover_context: Option<RolloverContext<B>>,
}

impl<B: Backend> DFlashState<B> {
    pub fn new(
        dflash: &DFlash<B>,
        context_capacity: Option<u32>,
        draft_block_size: u32,
        context: &B::Context,
    ) -> Result<Self, B::Error> {
        let max_rope_length = dflash.max_context_length;
        let rollover_position = max_rope_length.saturating_sub(draft_block_size.min(dflash.block_size));
        let rollover_context = dflash
            .attention_window
            .filter(|&window| {
                window <= rollover_position && context_capacity.is_none_or(|capacity| capacity > max_rope_length)
            })
            .map(|window| {
                let row_bytes = size_for_shape(&[dflash.model_dim], dflash.data_type);
                Ok::<_, B::Error>(RolloverContext {
                    normalized_features: context.create_buffer_gpu(window as usize * row_bytes)?,
                    rope_positions: rollover_position - window..rollover_position,
                    row_bytes,
                })
            })
            .transpose()?;
        let draft_capacity = context_capacity.unwrap_or(max_rope_length).min(max_rope_length);
        let layer_states = dflash
            .layers
            .iter()
            .map(|layer| AttentionState::create_empty(DFlash::attention_mixer(layer), Some(draft_capacity), context))
            .collect::<Result<Box<[_]>, _>>()?;
        Ok(Self {
            layer_states,
            rope_position: 0,
            context_length: 0,
            max_rope_length,
            rollover_context,
        })
    }

    pub fn context_length(&self) -> u32 {
        self.context_length
    }

    pub fn can_draft(
        &self,
        draft_block_size: u32,
    ) -> bool {
        draft_block_size <= self.max_rope_length.saturating_sub(self.rope_position)
    }

    pub(super) fn prepare_draft(
        &mut self,
        block_size: u32,
    ) -> Result<&mut [AttentionState<B>], B::Error> {
        self.prepare_layers(self.rope_position, block_size)?;
        Ok(&mut self.layer_states)
    }

    fn prepare_layers(
        &mut self,
        rope_position: u32,
        num_tokens: u32,
    ) -> Result<(), B::Error> {
        self.layer_states.iter_mut().try_for_each(|layer| layer.prepare(rope_position, num_tokens))
    }

    /// `prefill_end` is the target context length after the whole prefill.
    pub fn encode_accept(
        &mut self,
        dflash: &DFlash<B>,
        target_features: &[B::ScratchBuffer],
        accepted_indices: &[u32],
        prefill_end: Option<u32>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), DFlashEncodeError<B>> {
        if accepted_indices.is_empty() {
            return Ok(());
        }
        let context_length = self.context_length + accepted_indices.len() as u32;
        let skipped = dflash.attention_window.map_or(0, |window| {
            prefill_end
                .unwrap_or(context_length)
                .saturating_sub(window)
                .saturating_sub(self.context_length)
                .min(accepted_indices.len() as u32)
        });
        let accepted_indices = &accepted_indices[skipped as usize..];
        let accepted = accepted_indices.len() as u32;
        let mut rope_position = if skipped == 0 {
            self.rope_position
        } else {
            0
        };
        let rollover = self
            .rollover_context
            .as_ref()
            .filter(|context| accepted > context.rope_positions.end.saturating_sub(rope_position));
        if accepted == 0 {
            self.reset_layer_ring_counters();
        } else if rollover.is_some() || accepted <= self.max_rope_length.saturating_sub(rope_position) {
            let command_buffer = &mut *command_buffer.debug_group("dflash accept");
            let features = dflash.encode_context_features(target_features, accepted_indices, command_buffer)?;
            if let Some(context) = rollover {
                let window = context.rope_positions.len() as u32;
                let retained = rope_position.min(window.saturating_sub(accepted));
                self.rebuild_context(dflash, features, retained, accepted, command_buffer)?;
                rope_position = retained;
            } else {
                let write = if skipped == 0 {
                    ContextWrite::Append {
                        rope_position,
                    }
                } else {
                    ContextWrite::Replace
                };
                self.append_context(dflash, features, accepted, write, command_buffer)?;
            }
        }
        self.context_length = context_length;
        self.rope_position = rope_position + accepted;
        Ok(())
    }

    fn reset_layer_ring_counters(&mut self) {
        self.layer_states.iter_mut().for_each(AttentionState::reset_ring_counters);
    }

    fn rebuild_context(
        &mut self,
        dflash: &DFlash<B>,
        accepted_features: B::ScratchBuffer,
        retained: u32,
        accepted: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), DFlashEncodeError<B>> {
        let command_buffer = &mut *command_buffer.debug_group("dflash rollover");
        let row_bytes = self.rollover_context.as_ref().unwrap().row_bytes;
        let bytes = |rows: u32| rows as usize * row_bytes;
        let saved_start = self.rope_position - retained;
        let saved_prefix_end = saved_start + (retained + accepted).saturating_sub(ATTENTION_SUFFIX_CAPACITY);

        // TODO(perf): fuse all rollover ops
        let saved_batches = (saved_start..saved_prefix_end)
            .step_by(ATTENTION_SUFFIX_CAPACITY as usize)
            .map(|start| (start..(start + ATTENTION_SUFFIX_CAPACITY).min(saved_prefix_end), None));
        let final_batch = (saved_prefix_end..self.rope_position, Some(accepted_features));
        let mut write = ContextWrite::Replace;
        for (saved_rows, new_features) in saved_batches.chain(std::iter::once(final_batch)) {
            if saved_rows.is_empty() {
                let features = new_features.expect("final rollover batch has accepted features");
                return self.append_context(dflash, features, accepted, write, command_buffer);
            }

            let context = self.rollover_context.as_ref().unwrap();
            let saved_count = saved_rows.len() as u32;
            let count = saved_count + new_features.as_ref().map_or(0, |_| accepted);
            let saved_offset = saved_rows
                .start
                .checked_sub(context.rope_positions.start)
                .expect("DFlash rollover must start within saved context");
            let mut features = command_buffer.allocate_scratch(bytes(count)).map_err(DFlashEncodeError::Backend)?;
            let (saved_dst, new_dst) = (&mut features).subrange_mut(..bytes(count)).split_at(bytes(saved_count));
            command_buffer.encode_copy(
                context.normalized_features.subrange(bytes(saved_offset)..bytes(saved_offset + saved_count)),
                saved_dst,
            );
            if let Some(new_features) = new_features {
                command_buffer.encode_copy((&new_features).subrange(..bytes(accepted)), new_dst);
            }
            self.append_context(dflash, features, count, write, command_buffer)?;
            write = ContextWrite::Append {
                rope_position: saved_rows.end - saved_start,
            };
        }
        Ok(())
    }

    fn append_context(
        &mut self,
        dflash: &DFlash<B>,
        normalized_features: B::ScratchBuffer,
        num_tokens: u32,
        write: ContextWrite,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), DFlashEncodeError<B>> {
        let position = match write {
            ContextWrite::Append {
                rope_position,
            } => rope_position,
            ContextWrite::Replace => 0,
        };
        let end = position + num_tokens;
        if let Some(context) = self.rollover_context.as_mut()
            && end > context.rope_positions.start
        {
            let start = context.rope_positions.start;
            let first = position.max(start);
            let bytes = |rows: u32| rows as usize * context.row_bytes;
            command_buffer.encode_copy(
                (&normalized_features).subrange(bytes(first - position)..bytes(num_tokens)),
                context.normalized_features.subrange_mut(bytes(first - start)..bytes(end - start)),
            );
        }
        let projected_kv = dflash.state_kv_projection.encode(normalized_features, num_tokens, command_buffer)?;
        self.prepare_layers(position, num_tokens).map_err(DFlashEncodeError::Backend)?;
        if matches!(write, ContextWrite::Replace) {
            self.reset_layer_ring_counters();
        }
        dflash
            .append_projected_context(&projected_kv, &mut self.layer_states, num_tokens, command_buffer)
            .map_err(DFlashEncodeError::Backend)
    }
}

#[cfg(test)]
#[path = "../../../unit/encodable_block/dflash_cache_test.rs"]
mod tests;
