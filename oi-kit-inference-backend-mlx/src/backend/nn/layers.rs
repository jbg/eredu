//! Activation functions.

use safemlx::{
    array,
    error::{Exception, Result as MlxResult},
    ops::{erf, expm1, maximum, r#where, tanh},
    Array, Stream,
};

use super::arithmetic::{narrow_activation, NarrowActivation};

/// Applies the SiLU activation function.
pub fn silu(x: Array, stream: &Stream) -> Result<Array, Exception> {
    let dtype = x.dtype();
    if dtype == safemlx::Dtype::Float32 && x.ndim() > 0 && super::ordered_f32::supported(stream)? {
        return super::ordered_f32::silu(&x, stream);
    }
    if let Some(output) = narrow_activation(&x, NarrowActivation::Silu, stream)? {
        return Ok(output);
    }
    // SiLU is one pointwise operation. Keep its intermediate sigmoid in FP32
    // for low-precision input so it is rounded only once at the output.
    let work = match dtype {
        safemlx::Dtype::Bfloat16 | safemlx::Dtype::Float16 => {
            x.as_dtype(safemlx::Dtype::Float32, stream)?
        }
        _ => x,
    };
    if let Some(output) =
        super::arithmetic::f32_pointwise(&work, super::arithmetic::Pointwise::Silu, stream)?
    {
        return output.as_dtype(dtype, stream);
    }
    work.divide(
        work.negative(stream)?
            .exp(stream)?
            .add(Array::from_f32(1.0), stream)?,
        stream,
    )?
    .as_dtype(dtype, stream)
}

/// Applies sigmoid with FP32 exponential and quotient rounding.
pub fn sigmoid(input: Array, stream: &Stream) -> Result<Array, Exception> {
    if let Some(output) = narrow_activation(&input, NarrowActivation::Sigmoid, stream)? {
        return Ok(output);
    }
    let dtype = input.dtype();
    // Sigmoid is one pointwise operation. Reduced-precision exp/add/divide
    // intermediates would introduce additional rounding before its result.
    let work = match dtype {
        safemlx::Dtype::Bfloat16 | safemlx::Dtype::Float16 => {
            input.as_dtype(safemlx::Dtype::Float32, stream)?
        }
        _ => input,
    };
    let output = match super::arithmetic::f32_pointwise(
        &work,
        super::arithmetic::Pointwise::Sigmoid,
        stream,
    )? {
        Some(output) => output,
        None => safemlx::ops::sigmoid(work, stream)?,
    };
    output.as_dtype(dtype, stream)
}

/// Applies the squared rectified-linear activation.
pub fn relu2(x: Array, stream: &Stream) -> Result<Array, Exception> {
    let zero = Array::from_f32(0.0).as_dtype(x.dtype(), stream)?;
    maximum(&x, zero, stream)?.square(stream)
}

/// Applies a gated equation with scalar operations rounded to each branch dtype.
pub(crate) fn gated_product(
    mut gate: Array,
    mut up: Array,
    policy: oi_kit_inference_nn::GatedProductPolicy,
    stream: &Stream,
) -> Result<Array, Exception> {
    use oi_kit_inference_nn::GatedProductActivation;
    policy
        .validate()
        .map_err(|error| Exception::custom(error.to_string()))?;
    if policy.softcaps().is_some() {
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        if let Some(output) =
            super::gated_arithmetic::bf16_softcapped_silu(&gate, &up, policy, stream)?
        {
            return Ok(output);
        }
        return policy
            .apply_softcapped::<super::shared::MlxNeuralBackend>(
                &crate::MlxTensor::from_array(gate),
                &crate::MlxTensor::from_array(up),
                stream,
            )
            .map(crate::MlxTensor::into_array)
            .map_err(|error| Exception::custom(error.to_string()));
    }
    if policy == oi_kit_inference_nn::GatedProductPolicy::ordinary_silu() {
        if let Some(output) = narrow_activation(&gate, NarrowActivation::SwiGlu(&up), stream)? {
            return Ok(output);
        }
    }
    let gate_dtype = gate.dtype();
    let up_dtype = up.dtype();
    // Scalars keep their full precision during the operation; the result rounds
    // at the same boundary as tensor/scalar arithmetic in the reference.
    if let Some(bound) = policy.gate_upper_bound() {
        gate = safemlx::ops::minimum(gate, Array::from_f32(bound), stream)?
            .as_dtype(gate_dtype, stream)?;
    }
    if let Some(bound) = policy.up_absolute_bound() {
        up = safemlx::ops::clip(up, (-bound, bound), stream)?.as_dtype(up_dtype, stream)?;
    }
    if policy.up_offset() != 0.0 {
        up = up
            .add(Array::from_f32(policy.up_offset()), stream)?
            .as_dtype(up_dtype, stream)?;
    }
    if policy.multiply_before_sigmoid() {
        if let Some(output) = super::gated_arithmetic::silu_product_first(&gate, &up, stream)? {
            return Ok(output);
        }
        let product = gate.multiply(&up, stream)?;
        return product.multiply(sigmoid(gate, stream)?, stream);
    }
    let gate = match policy.activation() {
        GatedProductActivation::Silu if policy.sigmoid_multiplier() == 1.0 => silu(gate, stream)?,
        GatedProductActivation::Silu => {
            let scaled = gate
                .multiply(Array::from_f32(policy.sigmoid_multiplier()), stream)?
                .as_dtype(gate_dtype, stream)?;
            gate.multiply(safemlx::ops::sigmoid(scaled, stream)?, stream)?
        }
        GatedProductActivation::Gelu => gelu(gate, stream)?,
        GatedProductActivation::GeluApproximate => {
            if let Some(output) = super::gated_arithmetic::gelu_product(&gate, &up, stream)? {
                return Ok(output);
            }
            gelu_approximate(gate, stream)?
        }
        GatedProductActivation::GeluApproximateF16 => gelu_approximate_f16(gate, stream)?,
        _ => return Err(Exception::custom("unsupported gated-product activation")),
    };
    gate.multiply(up, stream)
}

/// Applies the exponential linear unit.
pub fn elu(
    x: impl AsRef<Array>,
    alpha: impl Into<Option<f32>>,
    stream: impl AsRef<Stream>,
) -> MlxResult<Array> {
    let stream = stream.as_ref();
    let x = x.as_ref();
    let dtype = x.dtype();
    let work = match dtype {
        safemlx::Dtype::Bfloat16 | safemlx::Dtype::Float16 => {
            x.as_dtype(safemlx::Dtype::Float32, stream)?
        }
        _ => x.clone(),
    };
    let alpha = array!(alpha.into().unwrap_or(1.0));
    r#where(
        &work.gt(array!(0.0), stream)?,
        &work,
        alpha.multiply(expm1(&work, stream)?, stream)?,
        stream,
    )?
    .as_dtype(dtype, stream)
}

/// Applies softplus.
pub fn softplus(x: impl AsRef<Array>, stream: impl AsRef<Stream>) -> MlxResult<Array> {
    safemlx::ops::logaddexp(x.as_ref(), array!(0), stream)
}

/// Applies log-sigmoid.
pub fn log_sigmoid(x: impl AsRef<Array>, stream: impl AsRef<Stream>) -> MlxResult<Array> {
    let stream = stream.as_ref();
    softplus(x.as_ref().negative(stream)?, stream)?.negative(stream)
}

/// Applies exact GELU.
pub fn gelu(x: impl AsRef<Array>, stream: impl AsRef<Stream>) -> MlxResult<Array> {
    let stream = stream.as_ref();
    let dtype = x.as_ref().dtype();
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    if dtype == safemlx::Dtype::Bfloat16
        && stream.get_device()?.get_type()? == safemlx::DeviceType::Gpu
    {
        return metal_bf16_gelu(x.as_ref(), stream);
    }
    let work = match dtype {
        safemlx::Dtype::Bfloat16 | safemlx::Dtype::Float16 => {
            x.as_ref().as_dtype(safemlx::Dtype::Float32, stream)?
        }
        _ => x.as_ref().clone(),
    };
    work.multiply(
        array!(1).add(
            erf(work.divide(array!(2f32.sqrt()), stream)?, stream)?,
            stream,
        )?,
        stream,
    )?
    .divide(array!(2.0), stream)?
    .as_dtype(dtype, stream)
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
fn metal_bf16_gelu(input: &Array, stream: &Stream) -> MlxResult<Array> {
    use safemlx::{Device, DeviceType, Dtype};
    use std::cell::RefCell;

    thread_local! {
        static TABLE: RefCell<Option<Array>> = const { RefCell::new(None) };
    }
    TABLE.with(|table| {
        let mut table = table.borrow_mut();
        if table.is_none() {
            // Enumerate the complete BF16 domain once. The device erf approximation
            // can change the rounded GELU after cancellation in its negative tail.
            let values = (0..=u16::MAX)
                .map(half::bf16::from_bits)
                .collect::<Vec<_>>();
            let cpu = Stream::new_with_device(&Device::new(DeviceType::Cpu, 0));
            let values = gelu(Array::from_slice(&values, &[65_536]), &cpu)?.into_evaluated()?;
            *table = Some(values.as_array().copy(stream)?);
        }
        let bits = input.view_dtype(Dtype::Uint16, stream)?;
        Array::take_axis(
            table.as_ref().expect("BF16 GELU table initialized"),
            &bits,
            0,
            stream,
        )
    })
}

pub(crate) fn gelu_approximate_f16(x: impl AsRef<Array>, stream: &Stream) -> MlxResult<Array> {
    let x = x.as_ref();
    if x.dtype() != safemlx::Dtype::Float32 {
        return gelu_approximate(x, stream);
    }

    thread_local! {
        static TABLE: std::cell::OnceCell<Array> = const { std::cell::OnceCell::new() };
    }
    let table = TABLE.with(|slot| {
        slot.get_or_init(|| {
            let values = oi_kit_inference_nn::activations::gelu_approximate_f16_table();
            Array::from_slice(values, &[values.len() as i32])
        })
        .clone()
    });
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    if x.ndim() > 0
        && (1..=i32::MAX as usize).contains(&x.size())
        && stream.get_device()?.get_type()? == safemlx::DeviceType::Gpu
    {
        use safemlx::fast::{CustomKernelConfig, MetalKernel};
        thread_local! {
            static KERNEL: std::cell::RefCell<Option<MetalKernel>> = const { std::cell::RefCell::new(None) };
        }
        return KERNEL.with_borrow_mut(|kernel| {
            if kernel.is_none() {
                *kernel = Some(MetalKernel::new(
                    "half_rounded_gelu",
                    ["x", "table"],
                    ["out"],
                    include_str!("half_rounded_gelu.metal"),
                    "",
                    false,
                    false,
                )?);
            }
            kernel
                .as_ref()
                .expect("GELU kernel initialized")
                .apply_one_device(
                    [x, &table],
                    &CustomKernelConfig::new()
                        .with_grid([x.dim(-1), x.size() as i32 / x.dim(-1), 1])
                        .with_thread_group([32, 8, 1])
                        .with_output_arg(x.shape(), x.dtype()),
                    stream,
                )
        });
    }
    let indices = x
        .as_dtype(safemlx::Dtype::Float16, stream)?
        .view_dtype(safemlx::Dtype::Uint16, stream)?;
    let rounded = table.take_axis(indices, 0, stream)?;
    let below_upper = r#where(x.lt(Array::from_f32(10.0), stream)?, rounded, x, stream)?;
    r#where(
        x.le(Array::from_f32(-10.0), stream)?,
        Array::from_f32(0.0),
        below_upper,
        stream,
    )
}

/// Applies the tanh GELU approximation.
pub fn gelu_approximate(x: impl AsRef<Array>, stream: impl AsRef<Stream>) -> MlxResult<Array> {
    let stream = stream.as_ref();
    let x = x.as_ref();
    if matches!(
        x.dtype(),
        safemlx::Dtype::Bfloat16 | safemlx::Dtype::Float16
    ) {
        return gelu_approximate(x.as_dtype(safemlx::Dtype::Float32, stream)?, stream)?
            .as_dtype(x.dtype(), stream);
    }
    let inner = x
        .multiply(x, stream)?
        .multiply(x, stream)?
        .multiply(array!(0.044715f32), stream)?
        .add(x, stream)?
        .multiply(
            array!((2.0f64 / std::f64::consts::PI).sqrt() as f32),
            stream,
        )?;
    // Match the FP32 vector tanh saturation used by the tensor GELU reference.
    // The tail differs by at most one tanh ULP but cancellation in 1+tanh
    // makes that rounding visible even after a reduced-precision output cast.
    let saturation = array!(8.664_34_f32);
    let hyperbolic = r#where(
        inner.gt(&saturation, stream)?,
        array!(1.0f32),
        r#where(
            inner.lt(saturation.negative(stream)?, stream)?,
            array!(-1.0f32),
            tanh(&inner, stream)?,
            stream,
        )?,
        stream,
    )?;
    array!(0.5f32)
        .multiply(x, stream)?
        .multiply(hyperbolic.add(array!(1.0f32), stream)?, stream)
}
