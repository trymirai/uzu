//! Capture and restore accepted language-model state, including sampling and draft-model state.
//!
//! After closing a stream, use [`LanguageModelState::capture`] for the first piece and
//! [`LanguageModelState::capture_since`] with the preceding header for each subsequent piece.
//! Use [`StatePiece::join`] to compact two pieces or [`LanguageModel::restore_state_chain`] to restore them directly.
//! To inspect a stream before reading tensors, pass [`StatePieceHeader::read_from`]'s result to
//! [`LanguageModel::check_state_compatibility`], then call [`StatePieceHeader::read_body`] with the same reader.

use std::sync::Arc;

use shoji::types::session::vision::{VisionImage, VisionPixelLayout};

pub use crate::model_state::{
    STATE_VERSION, StateAllocationError as LanguageModelCreateEmptyStateError, StateError, StatePiece, StatePieceHeader,
};
use crate::{
    backends::common::Backend,
    encodable_block::{draft::common::DraftState, sampling::PRng, transformer::TransformerState},
    engine::language_model::LanguageModel,
    model_state::{self as piece, StateTransfer},
};

pub struct LanguageModelState<B: Backend> {
    pub(super) context: Arc<B::Context>,
    pub(super) layout: [u8; 32],
    images: Vec<piece::ImagePrefix>,
    pub(super) ready: bool,
    pub(super) tokens: Vec<u64>,
    pub(super) prng: PRng,
    pub(super) transformer_state: TransformerState<B>,
    pub(super) speculator_state: Option<DraftState<B>>,
    requested_capacity: Option<u32>,
    pub(super) max_context_length: Option<u32>,
}

impl<B: Backend> LanguageModelState<B> {
    pub(super) fn record_image(
        &mut self,
        context_offset: u32,
        rows: u32,
        image: &VisionImage,
        pad: u64,
    ) {
        let mut hash = blake3::Hasher::new();
        hash.update(&[match image.layout {
            VisionPixelLayout::RGB => 0,
            VisionPixelLayout::RGBA => 1,
        }]);
        hash.update(&image.width.to_le_bytes());
        hash.update(&image.height.to_le_bytes());
        hash.update(&pad.to_le_bytes());
        hash.update(&image.pixels);
        self.images.push(piece::ImagePrefix {
            token_offset: self.tokens.len(),
            context_offset,
            rows,
            digest: hash.finalize().into(),
        });
    }

    /// Captures the accepted state after closing the stream.
    pub async fn capture(&mut self) -> Result<StatePiece, StateError<B>> {
        self.capture_from(piece::Position::default()).await
    }

    /// Checks the saved endpoint against this state's token and image history without accessing device buffers.
    pub fn check_prefix(
        &self,
        previous: &StatePieceHeader,
    ) -> Result<(), StateError<B>> {
        if self.layout != previous.layout {
            return Err(StateError::Incompatible);
        }
        let base = previous.end;
        let tokens = self.tokens.get(..base.tokens).ok_or(StateError::NotPrefix)?;
        let images = self.images.get(..base.images).ok_or(StateError::NotPrefix)?;
        if base.context > self.transformer_state.context_length()
            || piece::Position::new(base.context, tokens, images) != base
            || self
                .images
                .get(base.images)
                .is_some_and(|image| image.context_offset < base.context || image.token_offset < base.tokens)
        {
            return Err(StateError::NotPrefix);
        }
        Ok(())
    }

    /// Captures only attention rows after the previous endpoint, plus current recurrent state.
    /// The header alone suffices to certify the previous token and image prefix.
    pub async fn capture_since(
        &mut self,
        previous: &StatePieceHeader,
    ) -> Result<StatePiece, StateError<B>> {
        self.check_prefix(previous)?;
        self.capture_from(previous.end).await
    }

    async fn capture_from(
        &mut self,
        base: piece::Position,
    ) -> Result<StatePiece, StateError<B>> {
        if !self.ready {
            return Err(StateError::Incomplete);
        }
        let end = piece::Position::new(self.transformer_state.context_length(), &self.tokens, &self.images);
        let mut transfer = StateTransfer::new(base.context, end.context, None, self.context.as_ref())?;
        self.transformer_state.transfer(&mut transfer)?;
        if let Some(state) = &mut self.speculator_state {
            state.transfer(&mut transfer)?;
        }
        let blocks = transfer.finish(&self.context).await?;
        Ok(StatePiece {
            header: StatePieceHeader {
                layout: self.layout,
                base,
                end,
            },
            seed: self.prng.seed(),
            capacity: self.requested_capacity,
            tokens: self.tokens[base.tokens..].to_vec(),
            images: self.images[base.images..].to_vec(),
            blocks,
        })
    }

    pub fn tokens(&self) -> &[u64] {
        &self.tokens
    }

    pub fn set_sampling_seed(
        &mut self,
        sampling_seed: u64,
    ) {
        self.prng = PRng::new(sampling_seed);
    }
}

impl<B: Backend> LanguageModel<B> {
    /// Checks the serialized state layout using only the header. The caller is responsible for
    /// matching weights, tokenization, and other model settings that affect the meaning of the state.
    pub fn check_state_compatibility(
        &self,
        header: &StatePieceHeader,
    ) -> Result<(), StateError<B>> {
        if header.layout != self.state_layout {
            return Err(StateError::Incompatible);
        }
        Ok(())
    }

    /// Restores a full piece (including one assembled with StatePiece::join) into a fresh state.
    pub async fn restore_state(
        &self,
        piece: &StatePiece,
    ) -> Result<LanguageModelState<B>, StateError<B>> {
        self.restore_state_chain(&[piece]).await
    }

    /// Restores a full piece followed by consecutive suffixes without building a combined host copy.
    pub async fn restore_state_chain(
        &self,
        pieces: &[&StatePiece],
    ) -> Result<LanguageModelState<B>, StateError<B>> {
        let Some((first, rest)) = pieces.split_first() else {
            return Err(piece::invalid("empty state piece chain").into());
        };
        self.check_state_compatibility(&first.header)?;
        if !first.header.is_full() {
            return Err(piece::invalid("state piece needs its preceding prefix").into());
        }
        let mut last = *first;
        for &next in rest {
            if !next.header.follows(&last.header) {
                return Err(StateError::NotPrefix);
            }
            last = next;
        }
        let end = last.header.end.context;
        if last.capacity.or_else(|| self.max_context_length()).is_some_and(|limit| end > limit) {
            return Err(piece::invalid("state context length exceeds capacity").into());
        }
        let mut state = self.create_empty_state(last.capacity, last.seed)?;
        for &piece in pieces {
            let mut transfer = StateTransfer::new(
                piece.header.base.context,
                piece.header.end.context,
                Some(&piece.blocks),
                self.engine.context.as_ref(),
            )?;
            state.transformer_state.transfer(&mut transfer)?;
            if let Some(draft) = &mut state.speculator_state {
                draft.transfer(&mut transfer)?;
            }
            transfer.finish(&self.engine.context).await?;
            state.tokens.extend_from_slice(&piece.tokens);
            state.images.extend_from_slice(&piece.images);
        }
        if piece::Position::new(end, &state.tokens, &state.images) != last.header.end {
            return Err(piece::invalid("state prefix digest mismatch").into());
        }
        Ok(state)
    }

    pub fn create_empty_state(
        &self,
        requested_context_length: Option<u32>,
        sampling_seed: u64,
    ) -> Result<LanguageModelState<B>, LanguageModelCreateEmptyStateError<B>> {
        let model_limit = self.max_context_length();
        if let (Some(requested), Some(limit)) = (requested_context_length, model_limit)
            && requested > limit
        {
            return Err(LanguageModelCreateEmptyStateError::InvalidCapacity("context exceeds the model limit"));
        }

        let max_context_length = if self.speculator.is_some() {
            requested_context_length.or(model_limit)
        } else {
            requested_context_length
        };
        let tokens = Vec::new();

        let prng = PRng::new(sampling_seed);

        let transformer_state = self.decoder.create_empty_state(max_context_length, &self.engine.context)?;
        let speculator_state =
            self.speculator.as_ref().map(|speculator| speculator.empty_state(max_context_length)).transpose()?;

        Ok(LanguageModelState {
            layout: self.state_layout,
            context: self.engine.context.clone(),
            ready: true,
            images: Vec::new(),
            tokens,
            prng,
            transformer_state,
            speculator_state,
            requested_capacity: max_context_length,
            max_context_length: max_context_length.or(model_limit),
        })
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "../../../unit/engine/language_model/state_piece_test.rs"]
mod tests;
