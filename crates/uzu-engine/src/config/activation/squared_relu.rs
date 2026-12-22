use uzu_engine_macros::uzu_config;

/// `relu(tanh_clamp * tanh(x / tanh_clamp))^2`
#[uzu_config(super::Activation)]
pub struct SquaredReLU {
    pub tanh_clamp: f32,
}
