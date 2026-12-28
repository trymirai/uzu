//! Keeps old rows of the KV cache as INT4 once the cache outgrows a budget.

use std::range::Range;

pub use shoji::traits::backend::chat_token::{TokenClass, TokenLayout, TokenSpan};

use crate::{
    backends::common::Backend,
    encodable_block::transformer::TransformerState,
    engine::language_model::{LanguageModel, state::LanguageModelState},
    utils::ranges,
};

/// Classes that may be demoted, in the order they are.
const DEMOTION_ORDER: [TokenClass; 3] = [TokenClass::Reasoning, TokenClass::ToolResult, TokenClass::Answer];

/// When to demote and how much. Bytes count keys and values of the target model only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KVDemotionPolicy {
    /// Demote when the next prefill would need more than this.
    pub high_water_bytes: usize,
    /// Demote down to this, so that a growing dialogue doesn't convert a little at every step.
    pub low_water_bytes: usize,
    /// The last committed tokens always stay INT8.
    pub recent_tokens: u32,
}

impl KVDemotionPolicy {
    const DEFAULT_RECENT_TOKENS: u32 = 2048;

    /// Reads `UZU_KV_DEMOTION=<high MiB>[:<low MiB>[:<recent tokens>]]`. Off when it is unset.
    pub fn from_env() -> Option<Self> {
        let value = std::env::var("UZU_KV_DEMOTION").ok()?;
        Some(Self::parse(&value).unwrap_or_else(|| {
            panic!("UZU_KV_DEMOTION={value:?} is not <high MiB>[:<low MiB>[:<recent tokens>]] with low <= high")
        }))
    }

    fn parse(value: &str) -> Option<Self> {
        let mut parts = value.split(':');
        let high: usize = parts.next()?.parse().ok()?;
        let low = parts.next().map_or(Some(high / 4 * 3), |low| low.parse().ok())?;
        let recent_tokens = parts.next().map_or(Some(Self::DEFAULT_RECENT_TOKENS), |recent| recent.parse().ok())?;
        (parts.next().is_none() && low <= high).then_some(Self {
            high_water_bytes: high << 20,
            low_water_bytes: low << 20,
            recent_tokens,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KVDemotionOutcome {
    /// No policy is set.
    Disabled,
    /// No cache of this model can hold INT4 rows on this device.
    Unsupported,
    /// The last stream didn't close cleanly, so its GPU work may still read the cache.
    Unsettled,
    /// The token layout describes other tokens than the cache holds.
    Misaligned,
    /// The prefill will be refused, so converting would be in vain.
    ContextOverflow,
    WithinBudget,
    /// Over the budget, but every row left is protected, recent or in a partly protected page.
    NothingEligible,
    Demoted,
}

#[derive(Debug, Clone, Copy)]
pub struct KVDemotionReport {
    pub outcome: KVDemotionOutcome,
    /// Tokens converted now.
    pub demoted_tokens: u32,
    /// All INT4 tokens.
    pub total_demoted_tokens: u32,
    /// Bytes that keys and values take after the next prefill.
    pub forecast_bytes: usize,
}

impl KVDemotionReport {
    fn new<B: Backend>(
        outcome: KVDemotionOutcome,
        demoted_tokens: u32,
        transformer: &TransformerState<B>,
        forecast_bytes: usize,
    ) -> Self {
        Self {
            outcome,
            demoted_tokens,
            total_demoted_tokens: ranges::count(&transformer.demoted_tiles())
                * transformer.demotion_tile_keys().unwrap_or(0),
            forecast_bytes,
        }
    }
}

/// Picks whole units to demote.
struct Planner<'a> {
    spans: &'a [TokenSpan],
    /// Rows below this may be demoted.
    end: u32,
    unit: u32,
    demoted: &'a [Range<u32>],
}

impl Planner<'_> {
    /// Units to demote so that at least `units` more are, oldest first within a class. Completed turns go before the
    /// current one, which starts at the last user message.
    fn plan(
        &self,
        mut units: u32,
    ) -> Vec<Range<u32>> {
        if units == 0 {
            return Vec::new();
        }
        let turn_start =
            self.spans.iter().rev().find(|span| span.class == TokenClass::User).map_or(0, |span| span.range.start);
        let mut admitted = Vec::new();
        let mut planned = Vec::new();
        for is_current_turn in [false, true] {
            for class in DEMOTION_ORDER {
                admitted.extend(
                    self.spans
                        .iter()
                        .filter(|span| span.class == class && (span.range.start >= turn_start) == is_current_turn)
                        .map(|span| Range::from(span.range.start..span.range.end.min(self.end))),
                );
                // Classes that touch share units, so align their union.
                let eligible = ranges::align_inward(&ranges::coalesce(admitted.clone()), self.unit);
                let taken = ranges::union(self.demoted, &planned);
                for range in ranges::subtract(&eligible, &taken) {
                    let count = ((range.end - range.start) / self.unit).min(units);
                    planned.push((range.start..range.start + count * self.unit).into());
                    units -= count;
                    if units == 0 {
                        return ranges::coalesce(planned);
                    }
                }
            }
        }
        ranges::coalesce(planned)
    }
}

impl<B: Backend> LanguageModelState<B> {
    pub fn set_kv_demotion_policy(
        &mut self,
        policy: Option<KVDemotionPolicy>,
    ) {
        self.kv_demotion_policy = policy;
    }

    /// Whether [`LanguageModel::demote`] needs token spans at all.
    pub fn kv_demotion_policy(&self) -> Option<KVDemotionPolicy> {
        self.kv_demotion_policy
    }

    /// Bytes of physical memory behind the keys and values of the target model.
    pub fn kv_mapped_bytes(&self) -> usize {
        self.transformer_state.kv_mapped_bytes()
    }
}

impl<B: Backend> LanguageModel<B> {
    /// Demotes old rows if a prefill of `incoming_tokens` would take the cache over the budget of its policy. `layout`
    /// describes the committed tokens and the incoming ones.
    ///
    /// An error leaves the cache valid, with fewer rows demoted than planned.
    pub fn demote(
        &self,
        state: &mut LanguageModelState<B>,
        layout: &TokenLayout,
        incoming_tokens: u32,
    ) -> Result<KVDemotionReport, B::Error> {
        let spans = &layout.spans;
        assert!(spans.windows(2).all(|pair| pair[0].range.end <= pair[1].range.start), "unsorted token spans");
        let cached_tokens = state.tokens.len();
        let is_settled = state.is_settled;
        let policy = state.kv_demotion_policy;
        let transformer = &mut state.transformer_state;
        let context_length = transformer.context_length();
        // What `prefill` maps. The passes after it map a few rows more.
        let forecast = |transformer: &TransformerState<B>| {
            transformer.kv_forecast_bytes(context_length + incoming_tokens, incoming_tokens)
        };
        let unchanged = |outcome, transformer: &TransformerState<B>| {
            Ok(KVDemotionReport::new(outcome, 0, transformer, forecast(transformer)))
        };
        let Some(policy) = policy else {
            return unchanged(KVDemotionOutcome::Disabled, transformer);
        };
        let (Some(tile_keys), Some(unit_tiles)) = (transformer.demotion_tile_keys(), transformer.demotion_unit_tiles())
        else {
            return unchanged(KVDemotionOutcome::Unsupported, transformer);
        };
        if !is_settled {
            return unchanged(KVDemotionOutcome::Unsettled, transformer);
        }
        if layout.length != cached_tokens + incoming_tokens as usize || cached_tokens != context_length as usize {
            return unchanged(KVDemotionOutcome::Misaligned, transformer);
        }
        if state.max_context_length.is_some_and(|limit| context_length + incoming_tokens > limit) {
            return unchanged(KVDemotionOutcome::ContextOverflow, transformer);
        }
        if forecast(transformer) <= policy.high_water_bytes {
            return unchanged(KVDemotionOutcome::WithinBudget, transformer);
        }

        let unit_saving = unit_tiles as usize * transformer.demotion_tile_saving();
        let to_tokens = |range: &Range<u32>| Range::from(range.start * tile_keys..range.end * tile_keys);
        let mut demoted_tokens = 0;
        // Once is enough unless an earlier error left some caches ahead of the others.
        loop {
            let excess = forecast(transformer).saturating_sub(policy.low_water_bytes);
            let demoted: Vec<_> = transformer.demoted_tiles().iter().map(to_tokens).collect();
            let tokens = Planner {
                spans,
                end: context_length.saturating_sub(policy.recent_tokens),
                unit: unit_tiles * tile_keys,
                demoted: &demoted,
            }
            .plan(excess.div_ceil(unit_saving).try_into().unwrap_or(u32::MAX));
            if tokens.is_empty() {
                break;
            }
            let tiles: Vec<Range<u32>> =
                tokens.iter().map(|range| (range.start / tile_keys..range.end / tile_keys).into()).collect();
            transformer.demote(&tiles, &self.engine.context)?;
            demoted_tokens += ranges::count(&tokens);
        }
        let outcome = if demoted_tokens == 0 {
            KVDemotionOutcome::NothingEligible
        } else {
            KVDemotionOutcome::Demoted
        };
        Ok(KVDemotionReport::new(outcome, demoted_tokens, transformer, forecast(transformer)))
    }
}

#[cfg(test)]
#[path = "../../../unit/engine/language_model/demotion_test.rs"]
mod tests;

#[cfg(test)]
#[path = "../../../unit/engine/language_model/demotion_model_test.rs"]
mod model_tests;
