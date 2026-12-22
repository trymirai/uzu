use num_traits::Float;

const GELU_K0: f32 = 0.044715;
/// sqrt(2/pi)
const GELU_K1: f32 = 0.7978846;

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq)]
pub enum ActivationType {
    SILU,
    GELUApprox,
    GELUExact,
    IDENTITY,
    SOFTPLUS,
    SIGMOID,
    SquaredRelu,
}

impl ActivationType {
    /// `alpha` is the slope of SiLU and the tanh clamp of squared ReLU; every other activation ignores it.
    pub fn activate<T: Float>(
        &self,
        x: T,
        alpha: f32,
    ) -> T {
        match self {
            ActivationType::SILU => activation_silu_alpha(x, alpha),
            ActivationType::GELUApprox => gelu_approx(x),
            ActivationType::GELUExact => gelu_exact(x),
            ActivationType::IDENTITY => x,
            ActivationType::SOFTPLUS => softplus(x),
            ActivationType::SIGMOID => sigmoid(x),
            ActivationType::SquaredRelu => squared_relu(x, alpha),
        }
    }
}

pub fn activation_silu_alpha<T: Float>(
    x: T,
    alpha: f32,
) -> T {
    let x_float = x.to_f32().unwrap();
    let y_float = x_float / (1.0f32 + (-alpha * x_float).exp());
    T::from(y_float).unwrap()
}

fn squared_relu<T: Float>(
    x: T,
    tanh_clamp: f32,
) -> T {
    let clamped = tanh_clamp * (x.to_f32().unwrap() / tanh_clamp).tanh();
    T::from(clamped.max(0.0).powi(2)).unwrap()
}

fn sigmoid<T: Float>(x: T) -> T {
    let x_float = x.to_f32().unwrap();
    let y_float = 1.0f32 / (1.0f32 + (-x_float).exp());
    T::from(y_float).unwrap()
}

fn gelu_approx<T: Float>(x: T) -> T {
    let x_float = x.to_f32().unwrap();
    let tan_arg = GELU_K1 * (x_float + GELU_K0 * x_float * x_float * x_float);
    let y_float = 0.5f32 * x_float * (1.0f32 + tan_arg.tanh());
    T::from(y_float).unwrap()
}

fn gelu_exact<T: Float>(x: T) -> T {
    let x_float = x.to_f32().unwrap();
    let y_float = 0.5f32 * x_float * (1.0f32 + libm::erff(x_float * std::f32::consts::FRAC_1_SQRT_2));
    T::from(y_float).unwrap()
}

fn softplus<T: Float>(x: T) -> T {
    let x_float = x.to_f32().unwrap();
    if x_float > 20f32 {
        return x;
    }

    let result = (1f32 + x_float.exp()).ln();
    T::from(result).unwrap()
}
