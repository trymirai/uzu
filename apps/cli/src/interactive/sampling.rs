use shoji::types::basic::SamplingParameters;
pub use uzu_app_core::{SamplingMode, sampling_parameters_summary};

pub trait SamplingParametersExt {
    fn summary(&self) -> String;
}

impl SamplingParametersExt for SamplingParameters {
    fn summary(&self) -> String {
        sampling_parameters_summary(self)
    }
}
