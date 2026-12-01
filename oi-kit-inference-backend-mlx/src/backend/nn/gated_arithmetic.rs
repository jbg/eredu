//! Native gated arithmetic retaining the ordinary MLX FP32 operation boundaries.
//! Exact `dispatch_threads` grids include partial threadgroups, so elementwise
//! kernels do not specialize on the array length or need a padded-grid guard.
use safemlx::{error::Exception, Array, Stream};

#[cfg(all(feature = "metal", not(feature = "cuda")))]
use safemlx::{
    fast::{CustomKernelConfig, MetalKernel},
    DeviceType, Dtype,
};

pub(super) fn ordered_softcap_header() -> String {
    [
        super::arithmetic::ordered_sigmoid_header(),
        include_str!("ordered_f32_tanh.metal"),
        include_str!("ordered_f32_expert_activation.metal"),
    ]
    .concat()
}

pub(crate) const MAX_LAZY_EXPERT_ACTIVATION_BYTES: usize = 256 * 1024;

/// Caps supported by the BF16 Metal lookup kernel and its bounded batch sizing.
pub(super) fn bf16_lookup_softcaps(
    policy: oi_kit_inference_nn::GatedProductPolicy,
) -> Option<(f32, f32)> {
    let (gate, up) = policy.softcaps()?;
    (oi_kit_inference_nn::GatedProductPolicy::softcapped_silu(gate, up).ok() == Some(policy))
        .then_some((gate, up))
}

/// Each BF16 projection has a finite input domain. Retain the two FP32
/// factors for each bit pattern so routed batches consume only device arrays.
#[cfg(all(feature = "metal", not(feature = "cuda")))]
pub(crate) fn bf16_softcapped_silu(
    gate: &Array,
    up: &Array,
    policy: oi_kit_inference_nn::GatedProductPolicy,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    let Some((gate_cap, up_cap)) = bf16_lookup_softcaps(policy) else {
        return Ok(None);
    };
    if gate.dtype() != Dtype::Bfloat16
        || up.dtype() != Dtype::Bfloat16
        || gate.ndim() != 2
        || gate.shape() != up.shape()
        || gate.size() == 0
        || stream.get_device()?.get_type()? != DeviceType::Gpu
    {
        return Ok(None);
    }
    let factors = bf16_gate_factors(gate_cap, up_cap, stream)?;
    bf16_gate_product(gate, up, &factors, stream).map(Some)
}

/// Applies the bound softcapped-SiLU factors to corresponding BF16 branches.
#[cfg(all(feature = "metal", not(feature = "cuda")))]
pub(super) fn bf16_gate_product(
    gate: &Array,
    up: &Array,
    factors: &[Array; 2],
    stream: &Stream,
) -> Result<Array, Exception> {
    use std::cell::RefCell;
    thread_local! { static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
    let [gate_factors, up_factors] = factors;
    let size = i32::try_from(gate.size())
        .map_err(|_| Exception::custom("BF16 expert activation size overflows"))?;
    let config = CustomKernelConfig::new()
        .with_grid([size, 1, 1])
        .with_thread_group([256, 1, 1])
        .with_output_arg(gate.shape(), Dtype::Bfloat16);
    let output = KERNEL.with_borrow_mut(|kernel| {
        if kernel.is_none() {
            *kernel = Some(MetalKernel::new(
                "bf16_softcapped_silu",
                ["gate", "up", "gate_factors", "up_factors"],
                ["out"],
                r#"
                uint i = thread_position_in_grid.x;
                size_t row = i / uint(gate_shape[1]);
                size_t col = i % uint(gate_shape[1]);
                ushort g = as_type<ushort>(gate[row * gate_strides[0] + col * gate_strides[1]]);
                ushort u = as_type<ushort>(up[row * up_strides[0] + col * up_strides[1]]);
                out[i] = bfloat16_t(gate_factors[g] * up_factors[u]);
                "#,
                "",
                false,
                false,
            )?);
        }
        kernel
            .as_ref()
            .expect("BF16 activation kernel initialized")
            .apply_one_device([gate, up, gate_factors, up_factors], &config, stream)
    })?;
    if output.nbytes() > MAX_LAZY_EXPERT_ACTIVATION_BYTES {
        safemlx::transforms::eval([&output])?;
    }
    Ok(output)
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
pub(super) fn bf16_gate_factors(
    gate_cap: f32,
    up_cap: f32,
    stream: &Stream,
) -> Result<[Array; 2], Exception> {
    use std::cell::RefCell;
    thread_local! {
        static FACTORS: RefCell<Option<((i32, [f32; 2]), [Array; 2])>> = const { RefCell::new(None) };
    }
    let key = (stream.get_device()?.get_index()?, [gate_cap, up_cap]);
    FACTORS.with_borrow_mut(|cached| -> Result<_, Exception> {
        if let Some((previous, factors)) = cached {
            if *previous == key {
                return Ok(factors.clone());
            }
        }
        let domain: Vec<_> = (0..=u16::MAX).map(half::bf16::from_bits).collect();
        let domain = crate::MlxTensor::from_array(Array::from_slice(&domain, &[65536]));
        let (gate, up) = oi_kit_inference_nn::arithmetic::softcapped_silu_factors::<
            super::shared::MlxNeuralBackend,
        >(&domain, &domain, gate_cap, up_cap, stream)
        .map_err(|error| Exception::custom(error.to_string()))?;
        let factors = [gate.into_array(), up.into_array()];
        safemlx::transforms::eval(&factors)?;
        *cached = Some((key, factors.clone()));
        Ok(factors)
    })
}

/// Fuses the ordered routed activation with one output buffer. Large batches
/// settle at the same bound as the host activation before extending the graph.
pub(crate) fn ordered_softcapped_silu(
    gate: &Array,
    up: &Array,
    gate_cap: f32,
    up_cap: f32,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    {
        use std::cell::RefCell;
        thread_local! { static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
        if gate.dtype() != Dtype::Float32
            || up.dtype() != Dtype::Float32
            || gate.ndim() != 2
            || gate.shape() != up.shape()
            || gate.size() == 0
            || ![gate_cap, up_cap]
                .into_iter()
                .all(|cap| cap.is_finite() && cap > 0.0)
            || stream.get_device()?.get_type()? != DeviceType::Gpu
        {
            return Ok(None);
        }
        let size = i32::try_from(gate.size())
            .map_err(|_| Exception::custom("ordered expert activation size overflows"))?;
        let caps = Array::from_slice(&[gate_cap, up_cap, gate_cap.recip(), up_cap.recip()], &[4]);
        let config = CustomKernelConfig::new()
            .with_grid([size, 1, 1])
            .with_thread_group([256, 1, 1])
            .with_output_arg(gate.shape(), Dtype::Float32);
        let output = KERNEL.with(|cell| {
            if cell.borrow().is_none() {
                *cell.borrow_mut() = Some(MetalKernel::new(
                    "ordered_softcapped_silu",
                    ["gate", "up", "caps"],
                    ["out"],
                    r#"
                    uint i = thread_position_in_grid.x;
                    uint row = i / uint(gate_shape[1]);
                    uint column = i % uint(gate_shape[1]);
                    float g = gate[row * gate_strides[0] + column * gate_strides[1]];
                    float u = up[row * up_strides[0] + column * up_strides[1]];
                    out[i] = ordered_softcapped_product_f32(g, u,
                        float4(caps[0], caps[1], caps[2], caps[3]));
                    "#,
                    &ordered_softcap_header(),
                    false,
                    false,
                )?);
            }
            cell.borrow()
                .as_ref()
                .expect("ordered expert activation initialized")
                .apply_one_device([gate, up, &caps], &config, stream)
        })?;
        if output.nbytes() > MAX_LAZY_EXPERT_ACTIVATION_BYTES {
            // Keep large routed chunks at their activation boundary so the
            // lazy graph cannot retain intermediates from the remaining stack.
            safemlx::transforms::eval([&output])?;
        }
        Ok(Some(output))
    }
    #[cfg(not(all(feature = "metal", not(feature = "cuda"))))]
    {
        let _ = (gate, up, gate_cap, up_cap, stream);
        Ok(None)
    }
}

/// Applies the sigmoid to the rounded gate/up product.
pub(crate) fn silu_product_first(
    gate: &Array,
    up: &Array,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    {
        use std::cell::RefCell;
        thread_local! {
            static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
        }
        if gate.dtype() != Dtype::Float32
            || up.dtype() != Dtype::Float32
            || gate.shape() != up.shape()
            || gate.size() == 0
            || stream.get_device()?.get_type()? != DeviceType::Gpu
        {
            return Ok(None);
        }
        let size = i32::try_from(gate.size())
            .map_err(|_| Exception::custom("gated product size overflow"))?;
        let config = CustomKernelConfig::new()
            .with_grid([size, 1, 1])
            .with_thread_group([256, 1, 1])
            .with_output_arg(gate.shape(), Dtype::Float32);
        return KERNEL.with(|cell| {
            let mut kernel = cell.borrow_mut();
            if kernel.is_none() {
                *kernel = Some(MetalKernel::new(
                    "f32_swiglu_product_first",
                    ["gate", "up"],
                    ["out"],
                    r#"
                    uint i = thread_position_in_grid.x;
                    float x = gate[i];
                    float probability = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-x));
                    out[i] = (x * up[i]) * probability;
                    "#,
                    "",
                    true,
                    false,
                )?);
            }
            kernel
                .as_ref()
                .expect("SwiGLU kernel initialized")
                .apply_one_device([gate, up], &config, stream)
                .map(Some)
        });
    }
    #[cfg(not(all(feature = "metal", not(feature = "cuda"))))]
    {
        let _ = (gate, up, stream);
        Ok(None)
    }
}

/// Fuses the pointwise sides of grouped RMS without changing its sum reduction.
pub(crate) fn grouped_rms(
    input: &Array,
    gate: &Array,
    weight: &Array,
    groups: i32,
    epsilon: f32,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    {
        use std::cell::RefCell;
        if input.ndim() == 0
            || input.size() == 0
            || groups <= 0
            || input.dim(-1) % groups != 0
            || input.shape() != gate.shape()
            || weight.shape() != [input.dim(-1)]
            || [input, gate, weight]
                .iter()
                .any(|x| x.dtype() != Dtype::Float32)
            || stream.get_device()?.get_type()? != DeviceType::Gpu
        {
            return Ok(None);
        }
        let Ok(size) = i32::try_from(input.size()) else {
            return Ok(None);
        };
        let width = input.dim(-1) / groups;
        thread_local! {
            static PRE: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
            static POST: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
        }
        let mut outputs = PRE.with(|cell| -> Result<Vec<Array>, Exception> {
            if cell.borrow().is_none() {
                *cell.borrow_mut() = Some(MetalKernel::new(
                    "f32_gated_rms_inputs",
                    ["input", "gate"],
                    ["gated", "squared"],
                    r#"
                    uint i=thread_position_in_grid.x;
                    float x=gate[i];
                    // MLX's ordinary sigmoid, distinct from stable_exp_f32 SiLU.
                    float y=1.0f/(1.0f+metal::precise::exp(metal::abs(x)));
                    float probability=x<0 ? y : 1.0f-y;
                    float activated=x*probability;
                    float value=input[i]*activated;
                    gated[i]=value; squared[i]=value*value;
                    "#,
                    "#pragma clang fp contract(off)\n#pragma clang fp reassociate(off)\n",
                    true,
                    false,
                )?);
            }
            cell.borrow()
                .as_ref()
                .expect("gated RMS input kernel initialized")
                .apply_device(
                    [input, gate],
                    &CustomKernelConfig::new()
                        .with_grid([size, 1, 1])
                        .with_thread_group([256, 1, 1])
                        .with_output_arg(input.shape(), Dtype::Float32)
                        .with_output_arg(input.shape(), Dtype::Float32),
                    stream,
                )
        })?;
        let squared = outputs.pop().expect("squared output");
        let gated = outputs.pop().expect("gated output");
        // Retain native sum selection, including its rounding and shape-dependent
        // reduction order. The retained native mean divides once by its element count.
        let sums = squared
            .reshape(&[-1, groups, width], stream)?
            .sum_axis(-1, true, stream)?;
        let scalars = Array::from_slice(&[epsilon, width as f32], &[2]);
        let output = POST.with(|cell| -> Result<Array, Exception> {
            if cell.borrow().is_none() {
                *cell.borrow_mut() = Some(MetalKernel::new(
                    "f32_gated_rms_output",
                    ["gated", "sums", "weight", "scalars"],
                    ["output"],
                    r#"
                    uint i=thread_position_in_grid.x;
                    uint row=i/WIDTH;
                    float variance=sums[row]/scalars[1];
                    float inverse=metal::precise::rsqrt(variance+scalars[0]);
                    float normalized=gated[i]*inverse;
                    output[i]=normalized*weight[i%(GROUPS*WIDTH)];
                    "#,
                    "#pragma clang fp contract(off)\n#pragma clang fp reassociate(off)\n",
                    true,
                    false,
                )?);
            }
            cell.borrow()
                .as_ref()
                .expect("gated RMS output kernel initialized")
                .apply_one_device(
                    [&gated, &sums, weight, &scalars],
                    &CustomKernelConfig::new()
                        .with_template_arg_int("WIDTH", width)
                        .with_template_arg_int("GROUPS", groups)
                        .with_grid([size, 1, 1])
                        .with_thread_group([256, 1, 1])
                        .with_output_arg(input.shape(), Dtype::Float32),
                    stream,
                )
        })?;
        Ok(Some(output))
    }
    #[cfg(not(all(feature = "metal", not(feature = "cuda"))))]
    {
        let _ = (input, gate, weight, groups, epsilon, stream);
        Ok(None)
    }
}

/// Tanh-GELU followed by an independent product, with FP32 intermediates.
pub(crate) fn gelu_product(
    gate: &Array,
    up: &Array,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    {
        use std::cell::RefCell;
        if gate.ndim() == 0
            || gate.size() == 0
            || gate.shape() != up.shape()
            || gate.dtype() != Dtype::Float32
            || up.dtype() != Dtype::Float32
            || stream.get_device()?.get_type()? != DeviceType::Gpu
        {
            return Ok(None);
        }
        let Ok(size) = i32::try_from(gate.size()) else {
            return Ok(None);
        };
        // Retain the ordinary GELU multiplication order and its host-rounded
        // coefficient, including the reference tanh saturation boundary.
        let scalars = Array::from_slice(
            &[
                0.044715_f32,
                0.5,
                1.0,
                (2.0_f64 / std::f64::consts::PI).sqrt() as f32,
                8.664_34,
            ],
            &[5],
        );
        thread_local! { static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
        let output = KERNEL.with(|cell| -> Result<Array, Exception> {
            if cell.borrow().is_none() {
                *cell.borrow_mut() = Some(MetalKernel::new(
                    "f32_gelu_product",
                    ["gate", "up", "scalars"],
                    ["output"],
                    r#"
                    uint i=thread_position_in_grid.x;
                    float x=gate[i];
                    float square=x*x;
                    float cube=square*x;
                    float correction=cube*scalars[0];
                    float inner=x+correction;
                    float argument=inner*scalars[3];
                    float hyperbolic=argument>scalars[4] ? scalars[2] :
                        (argument<-scalars[4] ? -scalars[2] : metal::precise::tanh(argument));
                    float curved=hyperbolic+scalars[2];
                    float half_product=scalars[1]*x;
                    float activated=half_product*curved;
                    output[i]=activated*up[i];
                    "#,
                    "#pragma clang fp contract(off)\n#pragma clang fp reassociate(off)\n",
                    true,
                    false,
                )?);
            }
            cell.borrow()
                .as_ref()
                .expect("gated GELU kernel initialized")
                .apply_one_device(
                    [gate, up, &scalars],
                    &CustomKernelConfig::new()
                        .with_grid([size, 1, 1])
                        .with_thread_group([256, 1, 1])
                        .with_output_arg(gate.shape(), Dtype::Float32),
                    stream,
                )
        })?;
        Ok(Some(output))
    }
    #[cfg(not(all(feature = "metal", not(feature = "cuda"))))]
    {
        let _ = (gate, up, stream);
        Ok(None)
    }
}
