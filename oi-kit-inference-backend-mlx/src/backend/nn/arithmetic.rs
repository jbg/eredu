//! Native pointwise and softmax arithmetic with explicit rounding.
use safemlx::{error::Exception, Array, Stream};
pub(crate) fn metal_arithmetic_header() -> &'static str {
    static HEADER: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    HEADER.get_or_init(|| {
        [
            oi_kit_inference_nn::arithmetic::STABLE_EXP_SOURCE,
            include_str!("bf16_softmax_inverse.metal"),
        ]
        .concat()
    })
}

pub(super) fn ordered_sigmoid_header() -> &'static str {
    static HEADER: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    HEADER.get_or_init(|| {
        let mut header = String::from(include_str!("paired_f32.metal"));
        header.push_str("constant float2 sigmoid_exp2_table[128] = {\n");
        for index in 0..128 {
            let power = (f64::from(index) / 128.0).exp2();
            let high = power as f32;
            let low = (power - f64::from(high)) as f32;
            header.push_str(&format!("float2({high:.9e}f, {low:.9e}f),\n"));
        }
        header.push_str("};\n");
        header.push_str(include_str!("ordered_f32_sigmoid.metal"));
        header
    })
}

#[derive(Clone, Copy)]
pub(crate) enum Pointwise<'a> {
    Sigmoid,
    Silu,
    PairedTanh,
    SigmoidProduct(&'a Array),
    OrderedSigmoid,
    OrderedTanh,
}
pub(crate) fn f32_pointwise(
    input: &Array,
    operation: Pointwise<'_>,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    let (opcode, factor) = match operation {
        Pointwise::Sigmoid => (1, None),
        Pointwise::Silu => (2, None),
        Pointwise::PairedTanh => (3, None),
        Pointwise::SigmoidProduct(values) => (4, Some(values)),
        Pointwise::OrderedSigmoid => (5, None),
        Pointwise::OrderedTanh => (6, None),
    };
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    {
        use safemlx::{
            fast::{CustomKernelConfig, MetalKernel},
            DeviceType, Dtype,
        };
        use std::cell::RefCell;
        thread_local! { static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
        if input.dtype() != Dtype::Float32
            || factor.is_some_and(|factor| {
                factor.dtype() != Dtype::Float32 || factor.shape() != input.shape()
            })
            || input.size() == 0
            || stream.get_device()?.get_type()? != DeviceType::Gpu
        {
            return Ok(None);
        }
        let size = i32::try_from(input.size())
            .map_err(|_| Exception::custom("pointwise size overflow"))?;
        // MLX declares zero-dimensional custom-kernel inputs as scalar references.
        // Keep pointer indexing and the same rounded equation for every shape;
        // the output configuration retains the caller's original scalar shape.
        let scalar_input = (input.ndim() == 0)
            .then(|| input.reshape(&[1], stream))
            .transpose()?;
        let kernel_input = scalar_input.as_ref().unwrap_or(input);
        let scalar_factor = factor
            .filter(|factor| factor.ndim() == 0)
            .map(|factor| factor.reshape(&[1], stream))
            .transpose()?;
        let kernel_factor = scalar_factor.as_ref().or(factor).unwrap_or(kernel_input);
        let config = CustomKernelConfig::new()
            .with_template_arg_int("SIZE", size)
            .with_template_arg_int("OP", opcode)
            .with_grid([size, 1, 1])
            .with_thread_group([256, 1, 1])
            .with_output_arg(input.shape(), Dtype::Float32);
        let mut output = KERNEL.with(|cell| -> Result<Vec<Array>, Exception> {
            if cell.borrow().is_none() {
                *cell.borrow_mut() = Some(MetalKernel::new(
                    "f32_pointwise",
                    ["input", "factor"],
                    ["output"],
                    r#"
                    uint i = thread_position_in_grid.x;
                    if (i >= SIZE) return;
                    float x = input[i];
                    if (OP == 1) {
                        output[i] = metal::precise::divide(1.0f, 1.0f + stable_exp_f32(-x));
                    } else if (OP == 2) {
                        output[i] = x / (1.0f + stable_exp_f32(-x));
                    } else if (OP == 3) {
                        output[i] = paired_tanh_f32(x);
                    } else if (OP == 4) {
                        output[i] = ordered_sigmoid_product(x, factor[i]);
                    } else if (OP == 5) {
                        output[i] = ordered_sigmoid_f32(x);
                    } else {
                        output[i] = ordered_tanh_f32(x);
                    }
                    "#,
                    [
                        metal_arithmetic_header(),
                        ordered_sigmoid_header(),
                        include_str!("ordered_f32_tanh.metal"),
                        include_str!("paired_f32_tanh.metal"),
                    ]
                    .concat(),
                    true,
                    false,
                )?);
            }
            cell.borrow()
                .as_ref()
                .expect("pointwise kernel initialized")
                .apply_device([kernel_input, kernel_factor], &config, stream)
        })?;
        Ok(output.pop())
    }
    #[cfg(not(all(feature = "metal", not(feature = "cuda"))))]
    {
        let _ = (input, opcode, factor, stream);
        Ok(None)
    }
}

pub(super) enum NarrowActivation<'a> {
    Sigmoid,
    Silu,
    SwiGlu(&'a Array),
}

/// Reads narrow activations in their projection layout and rounds at the declared boundaries.
pub(super) fn narrow_activation(
    input: &Array,
    activation: NarrowActivation<'_>,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    let up = match activation {
        NarrowActivation::SwiGlu(up) => Some(up),
        _ => None,
    };
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    {
        use safemlx::{
            fast::{CustomKernelConfig, MetalKernel},
            DeviceType, Dtype,
        };
        use std::cell::RefCell;
        thread_local! { static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
        if !matches!(input.dtype(), Dtype::Bfloat16 | Dtype::Float16)
            || input.ndim() == 0
            || input.size() == 0
            || up.is_some_and(|up| up.shape() != input.shape() || up.dtype() != input.dtype())
            || stream.get_device()?.get_type()? != DeviceType::Gpu
        {
            return Ok(None);
        }
        let width = input.dim(-1);
        let height = if input.ndim() > 1 { input.dim(-2) } else { 1 };
        let Ok(planes) = i32::try_from(input.size() / width as usize / height as usize) else {
            return Ok(None);
        };
        let columns = width.min(256);
        let config = CustomKernelConfig::new()
            .with_template_arg_dtype("T", input.dtype())
            .with_template_arg_bool("SIGMOID", matches!(activation, NarrowActivation::Sigmoid))
            .with_template_arg_bool("GATED", up.is_some())
            .with_grid([width, height, planes])
            .with_thread_group([columns, height.min(256 / columns), 1])
            .with_output_arg(input.shape(), input.dtype());
        KERNEL.with_borrow_mut(|kernel| {
            if kernel.is_none() {
                *kernel = Some(MetalKernel::new(
                    "narrow_activation",
                    ["input", "up"],
                    ["output"],
                    include_str!("narrow_activation.metal"),
                    metal_arithmetic_header(),
                    false,
                    false,
                )?);
            }
            kernel
                .as_ref()
                .expect("narrow activation kernel initialized")
                .apply_one_device([input, up.unwrap_or(input)], &config, stream)
                .map(Some)
        })
    }
    #[cfg(not(all(feature = "metal", not(feature = "cuda"))))]
    {
        let _ = (input, up, stream);
        Ok(None)
    }
}

/// Cooperative FP32 softmax. Narrow probability storage uses a stable
/// exponential, pairwise summation and precise reciprocal before rounding.
pub(crate) fn softmax_last(
    input: &Array,
    narrow_probabilities: bool,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    {
        use safemlx::{
            fast::{CustomKernelConfig, MetalKernel},
            DeviceType, Dtype,
        };
        use std::cell::RefCell;
        thread_local! { static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
        if input.dtype() != Dtype::Float32
            || input.size() == 0
            || input.dim(-1) < 4
            || stream.get_device()?.get_type()? != DeviceType::Gpu
        {
            return Ok(None);
        }
        let width = input.dim(-1);
        let rows = i32::try_from(input.size() / width as usize)
            .map_err(|_| Exception::custom("softmax row count overflow"))?;
        // Shape data is a runtime input: growing histories reuse one shader.
        let dimensions = Array::from_slice(&[width, rows], &[2]);
        let config = CustomKernelConfig::new()
            .with_template_arg_bool("PAIRWISE", narrow_probabilities)
            .with_grid([32, rows, 1])
            .with_thread_group([32, 1, 1])
            .with_output_arg(input.shape(), Dtype::Float32);
        let mut output = KERNEL.with(|cell| -> Result<Vec<Array>, Exception> {
            if cell.borrow().is_none() {
                *cell.borrow_mut() = Some(MetalKernel::new(
                    "f32_ordered_parallel_softmax_last",
                    ["input", "dimensions"],
                    ["output"],
                    include_str!("softmax_f32.metal"),
                    metal_arithmetic_header(),
                    true,
                    false,
                )?);
            }
            cell.borrow()
                .as_ref()
                .expect("softmax kernel initialized")
                .apply_device([input, &dimensions], &config, stream)
        })?;
        Ok(output.pop())
    }
    #[cfg(not(all(feature = "metal", not(feature = "cuda"))))]
    {
        let _ = (input, narrow_probabilities, stream);
        Ok(None)
    }
}

/// Evaluates the fused binary16 projection without retaining intermediate lane tensors.
#[cfg(not(feature = "cuda"))]
pub(crate) fn binary16_projection(
    input: &Array,
    weight: &Array,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    use safemlx::{DeviceType, Dtype};
    let (&[rows, width], &[outputs, columns]) = (input.shape(), weight.shape()) else {
        return Ok(None);
    };
    let supported =
        |a: &Array| matches!(a.dtype(), Dtype::Float16 | Dtype::Bfloat16 | Dtype::Float32);
    if rows == 0
        || outputs == 0
        || width == 0
        || width != columns
        || !supported(input)
        || !supported(weight)
    {
        return Ok(None);
    }
    if stream.get_device()?.get_type()? == DeviceType::Cpu {
        return binary16_projection_cpu(input, weight, stream).map(Some);
    }
    #[cfg(feature = "metal")]
    if let Some(threads) = outputs.checked_mul(8) {
        return binary16_projection_metal(input, weight, rows, outputs, threads, stream).map(Some);
    }
    Ok(None)
}

#[cfg(not(feature = "cuda"))]
fn binary16_projection_cpu(
    input: &Array,
    weight: &Array,
    stream: &Stream,
) -> Result<Array, Exception> {
    use half::f16;
    use oi_kit_inference_nn::arithmetic::{binary16_mul_add, ordered_f32::sum4};
    use rayon::prelude::*;
    let prepare = |a: &Array| {
        a.as_dtype(safemlx::Dtype::Float16, stream)?
            .contiguous(false, stream)?
            .into_evaluated()
    };
    let x = prepare(input)?;
    let w = prepare(weight)?;
    let x = x.as_slice::<f16>();
    let w = w.as_slice::<f16>();
    let width = input.dim(1) as usize;
    let outputs = weight.dim(0) as usize;
    super::tensor::init_host_f32(&[input.dim(0), weight.dim(0)], |out| {
        out.par_iter_mut()
            .with_min_len(32)
            .enumerate()
            .for_each(|(i, v)| {
                let left = &x[(i / outputs) * width..][..width];
                let right = &w[(i % outputs) * width..][..width];
                let mut lanes = [0.; 8];
                for (lhs, rhs) in left.chunks(8).zip(right.chunks(8)) {
                    for ((sum, x), y) in lanes.iter_mut().zip(lhs).zip(rhs) {
                        *sum = binary16_mul_add(x.to_f32(), y.to_f32(), *sum);
                    }
                }
                if width % 8 != 0 {
                    for lane in &mut lanes[width % 8..] {
                        *lane += 0.;
                    }
                }
                *v = sum4(std::array::from_fn(|j| lanes[j] + lanes[j + 4]));
            });
        Ok(())
    })
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
fn binary16_projection_metal(
    input: &Array,
    weight: &Array,
    rows: i32,
    outputs: i32,
    threads: i32,
    stream: &Stream,
) -> Result<Array, Exception> {
    use safemlx::{
        fast::{CustomKernelConfig, MetalKernel},
        Dtype,
    };
    thread_local! {
        static KERNEL: std::cell::RefCell<Option<MetalKernel>> = const { std::cell::RefCell::new(None) };
    }
    let config = CustomKernelConfig::new()
        .with_grid([threads, rows, 1])
        .with_thread_group([32, 1, 1])
        .with_output_arg([rows, outputs], Dtype::Float32);
    KERNEL.with(|cell| {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(MetalKernel::new(
                "binary16_fused_projection",
                ["input", "weight"],
                ["out"],
                include_str!("binary16_projection.metal"),
                "",
                false,
                false,
            )?);
        }
        cell.borrow()
            .as_ref()
            .expect("initialized projection kernel")
            .apply_one_device([input, weight], &config, stream)
    })
}

/// One correctly rounded binary16 fused update using exact FP32 products and
/// an error-free sum. An odd FP32 low bit retains the side of a half midpoint.
pub(crate) fn fused_binary16_lane(
    x: &Array,
    y: &Array,
    lane: &Array,
    stream: &Stream,
) -> Result<Array, Exception> {
    use safemlx::{ops::r#where, Dtype};
    let zero = Array::from_f32(0.0);
    let one = Array::from_slice(&[1u32], &[]);
    let two = Array::from_slice(&[2u32], &[]);
    let zero_bits = Array::from_slice(&[0u32], &[]);

    let product = x.multiply(y, stream)?;
    let sum = product.add(lane, stream)?;
    let part = sum.subtract(&product, stream)?;
    let residual = product
        .subtract(sum.subtract(&part, stream)?, stream)?
        .add(lane.subtract(part, stream)?, stream)?;
    let bits = sum.view_dtype(Dtype::Uint32, stream)?;
    let even = bits.remainder(&two, stream)?.eq(&zero_bits, stream)?;
    let increment = sum
        .lt(&zero, stream)?
        .eq(residual.lt(&zero, stream)?, stream)?;
    let adjusted = r#where(
        increment,
        bits.add(&one, stream)?,
        bits.subtract(&one, stream)?,
        stream,
    )?
    .view_dtype(Dtype::Float32, stream)?;
    let adjust = even.logical_and(
        residual
            .gt(&zero, stream)?
            .logical_or(residual.lt(&zero, stream)?, stream)?,
        stream,
    )?;
    r#where(adjust, adjusted, sum, stream)?
        .as_dtype(Dtype::Float16, stream)?
        .as_dtype(Dtype::Float32, stream)
}

/// Fused FP32 pointwise update. The multiplier may broadcast to the input.
pub(crate) fn fused_f32(
    input: &Array,
    multiplier: &Array,
    addend: &Array,
    stream: &Stream,
) -> Result<Array, Exception> {
    use safemlx::{ops::broadcast_to, DeviceType, Dtype};

    let shape = input.shape();
    if input.size() == 0 {
        return Ok(input.clone());
    }
    let multiplier = broadcast_to(multiplier, shape, stream)?;
    if stream.get_device()?.get_type()? == DeviceType::Cpu {
        let read = |array: &Array| array.contiguous(false, stream)?.into_evaluated();
        let x = read(input)?;
        let y = read(&multiplier)?;
        let z = read(addend)?;
        let values: Vec<_> = x
            .as_slice::<f32>()
            .iter()
            .zip(y.as_slice::<f32>())
            .zip(z.as_slice::<f32>())
            .map(|((&x, &y), &z)| x.mul_add(y, z))
            .collect();
        return Ok(Array::from_slice(&values, shape));
    }

    let size = i32::try_from(input.size())
        .map_err(|_| Exception::custom("fused FP32 output size exceeds i32"))?;
    let config = safemlx::fast::CustomKernelConfig::new()
        .with_template_arg_int("SIZE", size)
        .with_grid([size, 1, 1])
        .with_thread_group([256, 1, 1])
        .with_output_arg(shape, Dtype::Float32);
    let inputs = [input, &multiplier, addend];
    #[cfg(any(feature = "metal", feature = "cuda"))]
    {
        use std::cell::RefCell;
        #[cfg(feature = "cuda")]
        fn kernel() -> Result<safemlx::fast::CudaKernel, Exception> {
            safemlx::fast::CudaKernel::new(
                "fused_f32",
                ["x", "y", "z"],
                ["out"],
                "int i = blockIdx.x * blockDim.x + threadIdx.x;
                 if (i < SIZE) out[i] = __fmaf_rn(x[i], y[i], z[i]);",
                "",
                true,
                0,
            )
        }
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        fn kernel() -> Result<safemlx::fast::MetalKernel, Exception> {
            safemlx::fast::MetalKernel::new(
                "fused_f32",
                ["x", "y", "z"],
                ["out"],
                "uint i = thread_position_in_grid.x;
                 if (i < SIZE) out[i] = metal::fma(x[i], y[i], z[i]);",
                "",
                true,
                false,
            )
        }
        #[cfg(feature = "cuda")]
        use safemlx::fast::CudaKernel as Kernel;
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        use safemlx::fast::MetalKernel as Kernel;
        thread_local! { static KERNEL: RefCell<Option<Kernel>> = const { RefCell::new(None) }; }
        KERNEL.with(|cell| {
            if cell.borrow().is_none() {
                *cell.borrow_mut() = Some(kernel()?);
            }
            let output = cell
                .borrow()
                .as_ref()
                .expect("fused FP32 kernel initialized")
                .apply_device(inputs, &config, stream)?;
            output
                .into_iter()
                .next()
                .ok_or_else(|| Exception::custom("missing fused FP32 output"))
        })
    }
    #[cfg(not(any(feature = "metal", feature = "cuda")))]
    {
        let _ = (inputs, config);
        Err(Exception::custom(
            "fused FP32 accelerator kernel unavailable",
        ))
    }
}
