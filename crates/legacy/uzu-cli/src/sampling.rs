//! Maps llama.cpp sampling flags onto uzu's sampling policy.
//!
//! Anything the user does not set keeps the model's own recommended value; anything the user sets
//! overrides it. llama.cpp's "disabled" values (top-k 0, top-p 1.0, min-p 0.0, repeat-penalty 1.0)
//! switch the corresponding stage off even if the model default had it on.

use anyhow::{Result, bail};
use shoji::types::basic::{SamplingMethod, SamplingParameters, SamplingPolicy};

const DEFAULT_REPEAT_LAST_N: i64 = 64;

#[derive(Debug, Default, Clone, Copy)]
pub struct SamplingFlags {
    pub temp: Option<f64>,
    pub top_k: Option<i64>,
    pub top_p: Option<f64>,
    pub min_p: Option<f64>,
    pub repeat_penalty: Option<f64>,
    pub repeat_last_n: Option<i64>,
    pub greedy: bool,
}

impl SamplingFlags {
    fn is_empty(&self) -> bool {
        self.temp.is_none()
            && self.top_k.is_none()
            && self.top_p.is_none()
            && self.min_p.is_none()
            && self.repeat_penalty.is_none()
            && self.repeat_last_n.is_none()
            && !self.greedy
    }
}

pub fn build_policy(
    flags: SamplingFlags,
    defaults: Option<SamplingParameters>,
) -> Result<SamplingPolicy> {
    if flags.is_empty() {
        return Ok(SamplingPolicy::Default {});
    }
    if flags.greedy || flags.temp.is_some_and(|temp| temp <= 0.0) {
        return Ok(SamplingPolicy::Custom {
            method: SamplingMethod::Greedy {},
        });
    }

    let defaults = defaults.unwrap_or_default();

    if let Some(temp) = flags.temp
        && temp.is_nan()
    {
        bail!("--temp must be a number");
    }
    let top_k = match flags.top_k {
        Some(k) if k <= 0 => None,
        Some(k) => Some(k),
        None => defaults.top_k,
    };
    let top_p = match flags.top_p {
        Some(p) if p >= 1.0 => None,
        Some(p) if p <= 0.0 => bail!("--top-p must be in (0, 1]"),
        Some(p) => Some(p),
        None => defaults.top_p,
    };
    let min_p = match flags.min_p {
        Some(p) if p <= 0.0 => None,
        Some(p) if p > 1.0 => bail!("--min-p must be in [0, 1]"),
        Some(p) => Some(p),
        None => defaults.min_p,
    };

    let (repetition_penalty, suffix_repetition_length) = match (flags.repeat_penalty, flags.repeat_last_n) {
        (Some(penalty), _) if penalty <= 0.0 => bail!("--repeat-penalty must be > 0"),
        (_, Some(0)) => (None, None),
        (_, Some(n)) if n < 0 => {
            bail!("--repeat-last-n -1 (whole context) is not supported; give a token count such as 256")
        },
        (Some(penalty), _) if (penalty - 1.0).abs() < f64::EPSILON => (None, None),
        (Some(penalty), last_n) => (Some(penalty), Some(last_n.unwrap_or(DEFAULT_REPEAT_LAST_N))),
        (None, Some(n)) => match defaults.repetition_penalty {
            Some(penalty) => (Some(penalty), Some(n)),
            None => (None, None),
        },
        (None, None) => (defaults.repetition_penalty, defaults.suffix_repetition_length),
    };

    Ok(SamplingPolicy::Custom {
        method: SamplingMethod::Stochastic {
            temperature: flags.temp.or(defaults.temperature),
            top_k,
            top_p,
            min_p,
            repetition_penalty,
            suffix_repetition_length,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn defaults() -> SamplingParameters {
        SamplingParameters {
            temperature: Some(0.6),
            top_k: Some(20),
            top_p: Some(0.95),
            min_p: None,
            repetition_penalty: None,
            suffix_repetition_length: None,
        }
    }

    fn stochastic(policy: SamplingPolicy) -> (Option<f64>, Option<i64>, Option<f64>, Option<f64>, Option<f64>, Option<i64>) {
        match policy {
            SamplingPolicy::Custom {
                method:
                    SamplingMethod::Stochastic {
                        temperature,
                        top_k,
                        top_p,
                        min_p,
                        repetition_penalty,
                        suffix_repetition_length,
                    },
            } => (temperature, top_k, top_p, min_p, repetition_penalty, suffix_repetition_length),
            other => panic!("expected stochastic, got {other:?}"),
        }
    }

    #[test]
    fn no_flags_keeps_model_default() {
        assert_eq!(build_policy(SamplingFlags::default(), Some(defaults())).unwrap(), SamplingPolicy::Default {});
    }

    #[test]
    fn temp_zero_and_greedy_are_greedy() {
        for flags in [
            SamplingFlags { temp: Some(0.0), ..Default::default() },
            SamplingFlags { greedy: true, ..Default::default() },
        ] {
            assert_eq!(
                build_policy(flags, Some(defaults())).unwrap(),
                SamplingPolicy::Custom { method: SamplingMethod::Greedy {} }
            );
        }
    }

    #[test]
    fn overrides_one_field_and_keeps_the_rest() {
        let flags = SamplingFlags { temp: Some(0.8), ..Default::default() };
        let (temp, top_k, top_p, ..) = stochastic(build_policy(flags, Some(defaults())).unwrap());
        assert_eq!((temp, top_k, top_p), (Some(0.8), Some(20), Some(0.95)));
    }

    #[test]
    fn llama_cpp_disabled_values_turn_stages_off() {
        let flags = SamplingFlags { top_k: Some(0), top_p: Some(1.0), temp: Some(1.0), ..Default::default() };
        let (_, top_k, top_p, ..) = stochastic(build_policy(flags, Some(defaults())).unwrap());
        assert_eq!((top_k, top_p), (None, None));
    }

    #[test]
    fn repeat_penalty_gets_default_window() {
        let flags = SamplingFlags { repeat_penalty: Some(1.1), ..Default::default() };
        let (.., penalty, window) = stochastic(build_policy(flags, Some(defaults())).unwrap());
        assert_eq!((penalty, window), (Some(1.1), Some(64)));
    }

    #[test]
    fn repeat_penalty_one_or_window_zero_disables() {
        for flags in [
            SamplingFlags { repeat_penalty: Some(1.0), temp: Some(0.5), ..Default::default() },
            SamplingFlags { repeat_penalty: Some(1.3), repeat_last_n: Some(0), ..Default::default() },
        ] {
            let (.., penalty, window) = stochastic(build_policy(flags, Some(defaults())).unwrap());
            assert_eq!((penalty, window), (None, None));
        }
    }

    #[test]
    fn invalid_values_are_errors() {
        assert!(build_policy(SamplingFlags { top_p: Some(0.0), temp: Some(1.0), ..Default::default() }, None).is_err());
        assert!(build_policy(SamplingFlags { min_p: Some(2.0), temp: Some(1.0), ..Default::default() }, None).is_err());
        assert!(build_policy(SamplingFlags { repeat_last_n: Some(-1), temp: Some(1.0), ..Default::default() }, None).is_err());
    }
}
