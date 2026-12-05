mod masked_projection;
#[cfg(all(feature = "metal", not(feature = "cuda")))]
mod masked_scatter;
mod ranked;
mod rotary;

use crate::nn;
use oi_kit_inference_core::checkpoint::TensorDtype;
use oi_kit_inference_nn::{
    multimodal::{MaskedOutputProjectionInput, MultiAxisRotarySpec},
    AttentionMask, Error, Index, PadMode, Tensor,
};
use ref_cast::RefCast;
use safemlx::{
    argmin_axis,
    fast::{scaled_dot_product_attention, ScaledDotProductAttentionMask},
    ops::{
        addmm, argpartition_axis, concatenate_axis, conv1d, conv2d, conv_transpose1d, full,
        indexing::{put_along_axis, ArrayIndex, ArrayIndexOp, TryIndexOp},
        matmul, pad, softmax_axis, stack_axis, sum_axis, PadMode as MlxPadMode,
    },
    Array, Dtype, Stream,
};
use smallvec::SmallVec;

pub(crate) fn floating_dtype(element: oi_kit_inference_nn::TensorElementType) -> Option<Dtype> {
    use oi_kit_inference_nn::TensorElementType as T;
    match element {
        T::F16 => Some(Dtype::Float16),
        T::Bf16 => Some(Dtype::Bfloat16),
        T::F32 => Some(Dtype::Float32),
        T::F64 => Some(Dtype::Float64),
        _ => None,
    }
}

/// Native scalar metadata shared by capture and communication; no evaluation.
pub(crate) fn portable_dtype(dtype: Dtype) -> TensorDtype {
    match dtype {
        Dtype::Bool => TensorDtype::Bool,
        Dtype::Uint8 => TensorDtype::U8,
        Dtype::Uint16 => TensorDtype::U16,
        Dtype::Uint32 => TensorDtype::U32,
        Dtype::Uint64 => TensorDtype::U64,
        Dtype::Int8 => TensorDtype::I8,
        Dtype::Int16 => TensorDtype::I16,
        Dtype::Int32 => TensorDtype::I32,
        Dtype::Int64 => TensorDtype::I64,
        Dtype::Float16 => TensorDtype::F16,
        Dtype::Float32 => TensorDtype::F32,
        Dtype::Float64 => TensorDtype::F64,
        Dtype::Bfloat16 => TensorDtype::Bf16,
        Dtype::Complex64 => TensorDtype::Complex64,
    }
}

fn backend<T>(result: Result<T, safemlx::error::Exception>) -> Result<T, Error> {
    result.map_err(Error::backend)
}

/// Backend-native MLX tensor handle used at oi-kit-inference's neutral tensor boundary.
///
/// Conversions only move or borrow the underlying lazy array handle. They do
/// not evaluate, synchronize, copy, or materialize tensor values on the host.
#[repr(transparent)]
#[derive(Clone, Debug, RefCast)]
pub struct MlxTensor(Array);

impl MlxTensor {
    fn contiguous_f32(&self, context: &Stream) -> Result<Array, Error> {
        let value = if self.0.dtype() == Dtype::Float32 {
            self.0.clone()
        } else {
            backend(self.0.as_dtype(Dtype::Float32, context))?
        };
        backend(value.contiguous(false, context))
    }

    /// Wraps a backend-native array without evaluation or copying.
    pub const fn from_array(array: Array) -> Self {
        Self(array)
    }

    /// Borrows the backend-native array.
    pub const fn as_array(&self) -> &Array {
        &self.0
    }

    /// Unwraps the backend-native array without evaluation or copying.
    pub fn into_array(self) -> Array {
        self.0
    }
}

impl From<Array> for MlxTensor {
    fn from(array: Array) -> Self {
        Self::from_array(array)
    }
}

impl From<MlxTensor> for Array {
    fn from(tensor: MlxTensor) -> Self {
        tensor.into_array()
    }
}

impl AsRef<Array> for MlxTensor {
    fn as_ref(&self) -> &Array {
        self.as_array()
    }
}

fn tensor(result: Result<Array, safemlx::error::Exception>) -> Result<MlxTensor, Error> {
    backend(result).map(MlxTensor::from_array)
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
#[derive(Debug)]
struct MlxFixedShapeReplay(safemlx::transforms::graph_replay::ReplayGraph);

#[cfg(all(feature = "metal", not(feature = "cuda")))]
impl oi_kit_inference_nn::FixedShapeReplay<MlxTensor> for MlxFixedShapeReplay {
    fn apply(
        &self,
        inputs: &[&MlxTensor],
        context: &Stream,
    ) -> Result<Option<Vec<MlxTensor>>, Error> {
        let bindings: Vec<_> = inputs.iter().map(|value| value.as_array()).collect();
        backend(self.0.apply(&bindings, context)).map(|result| {
            result.map(|values| values.into_iter().map(MlxTensor::from_array).collect())
        })
    }
}

impl Tensor for MlxTensor {
    type Context = Stream;

    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    fn scope_scalar_projections(
        context: &Self::Context,
        rows: i32,
    ) -> Option<oi_kit_inference_nn::ScalarProjectionScope> {
        crate::backend::nn::native_quantization::scope_scalar_projections(context, rows)
    }

    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    fn supports_fixed_shape_replay(context: &Self::Context) -> bool {
        safemlx::transforms::graph_replay::is_available()
            && context.get_device().and_then(|d| d.get_type()).ok()
                == Some(safemlx::DeviceType::Gpu)
    }

    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    fn record_fixed_shape_replay(
        inputs: &[&Self],
        outputs: &[&Self],
        context: &Self::Context,
    ) -> Result<Option<std::sync::Arc<dyn oi_kit_inference_nn::FixedShapeReplay<Self>>>, Error>
    {
        // These custom kernels read their input arrays and only write their
        // declared outputs. All other custom kernels decline replay.
        const REPLAYABLE_KERNELS: &[&str] = &[
            "bf16_dense_tile",
            "bf16_nvfp4_tile",
            "bf16_expert_panel",
            "bf16_row_projection",
            "bf16_short_column_projection",
            "depthwise_f32_sum",
            "residual_depthwise_block",
            "f32_cascade_rms",
            "f32_pointwise",
            "f32_sum_last",
            "gated_causal_depthwise_step",
            "independent_f32_projection",
            "banked_projection",
            "tanh_gated_rms",
            "native_q4k_decode_2row",
            "native_q4k_decode_gated_pair",
            "native_q6k_decode_2row",
            "native_q6k_decode_wide_output",
            "native_q8_0_linear",
            "gguf_integer_dot_activations",
            "gguf_integer_dot_projection",
            "ordered_f32_attention_product",
            "ordered_f32_attention_rows",
            "ordered_f32_l2_clip",
            "ordered_f32_row_mix",
            "ordered_f32_sum_last",
            "ordered_routing_weights",
            "ordered_softcapped_silu",
            "routing_value_partition",
            "shared_query_f32_attention",
            "unranked_value_partition",
            "wide_square_rms",
            "wide_square_rms_multi",
        ];
        let inputs: Vec<_> = inputs.iter().map(|value| value.as_array()).collect();
        let outputs: Vec<_> = outputs.iter().map(|value| value.as_array()).collect();
        backend(safemlx::transforms::graph_replay::ReplayGraph::record(
            &inputs,
            &outputs,
            context,
            REPLAYABLE_KERNELS,
            &[],
        ))
        .map(|result| result.map(|graph| std::sync::Arc::new(MlxFixedShapeReplay(graph)) as _))
    }

    fn immutable_context_key(
        context: &Stream,
    ) -> Result<Option<oi_kit_inference_nn::TensorContextKey>, Error> {
        let device = backend(context.get_device())?;
        let kind = u32::from(backend(device.get_type())?);
        let index = backend(device.get_index())?;
        let stream = backend(context.get_index())?;
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        if crate::backend::nn::native_quantization::has_scalar_projection_scope(stream) {
            return Ok(None);
        }
        Ok(Some(oi_kit_inference_nn::TensorContextKey::new([
            u64::from(kind),
            index as u64,
            stream as u64,
        ])))
    }

    fn shape(&self) -> &[i32] {
        self.0.shape()
    }

    fn element_type(&self) -> Option<oi_kit_inference_nn::TensorElementType> {
        crate::backend::nn::memory::element_type(self.0.dtype())
    }

    fn inspect_storage(
        values: &[&Self],
    ) -> Result<oi_kit_inference_nn::tensor_storage::TensorStorageSurvey, Error> {
        use oi_kit_inference_nn::tensor_storage::{TensorStorageBacking, TensorStorageSurvey};
        let arrays = values
            .iter()
            .map(|value| value.as_array())
            .collect::<Vec<_>>();
        let native = safemlx::inspect_storage(&arrays).map_err(Error::classified)?;
        let backings = native
            .backings
            .into_iter()
            .map(|backing| {
                Ok(TensorStorageBacking {
                    allocator_owned: backing.allocator_owned,
                    allocator_capacity_bytes: backing
                        .allocator_capacity_bytes
                        .map(u64::try_from)
                        .transpose()
                        .map_err(Error::from)?,
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let survey = TensorStorageSurvey {
            values: native.values,
            backings,
        };
        survey.validate(values.len())?;
        Ok(survey)
    }

    fn publish_parameter(&mut self, replacement: &Self) {
        crate::backend::nn::parameter_conversion::invalidate(&self.0);
        *self = replacement.clone();
    }

    fn compact(&self, context: &Self::Context) -> Result<Self, Error> {
        // MLX contiguous also bounds excess backing storage (including already
        // contiguous slices). `copy` alone shares the original allocation.
        tensor(self.0.contiguous(false, context))
    }

    fn unloaded_f32(shape: &[i32], context: &Self::Context) -> Result<Self, Error> {
        tensor(Array::zeros::<f32>(shape, context))
    }

    fn unloaded_i32(shape: &[i32], context: &Self::Context) -> Result<Self, Error> {
        tensor(Array::zeros::<i32>(shape, context))
    }
    fn unloaded_i64(shape: &[i32], context: &Self::Context) -> Result<Self, Error> {
        tensor(Array::zeros::<i64>(shape, context))
    }

    fn from_f32_slice(
        values: &[f32],
        shape: &[i32],
        context: &Self::Context,
    ) -> Result<Self, Error> {
        tensor(Array::from_slice(values, shape).copy(context))
    }

    #[cfg(target_vendor = "apple")]
    fn init_f32(
        shape: &[i32],
        _context: &Self::Context,
        initialize: impl FnOnce(&mut [f32]),
    ) -> Result<Self, Error> {
        tensor(crate::backend::nn::tensor::init_host_f32(shape, |values| {
            initialize(values);
            Ok(())
        }))
    }

    fn from_i32_slice(
        values: &[i32],
        shape: &[i32],
        context: &Self::Context,
    ) -> Result<Self, Error> {
        tensor(Array::from_slice(values, shape).copy(context))
    }

    fn to_f32_vec(&self, context: &Self::Context) -> Result<Vec<f32>, Error> {
        let array = self.contiguous_f32(context)?;
        if array.size() == 0 {
            return Ok(Vec::new());
        }
        backend(array.evaluated())?
            .try_to_vec::<f32>()
            .map_err(Error::backend)
    }

    fn with_f32_values<R>(
        &self,
        context: &Stream,
        read: impl FnOnce(&[f32]) -> Result<R, Error>,
    ) -> Result<R, Error> {
        let array = self.contiguous_f32(context)?;
        let evaluated = backend(array.evaluated())?;
        let values = evaluated.try_as_cow::<f32>().map_err(Error::backend)?;
        read(&values)
    }

    fn to_i32_vec(&self, context: &Self::Context) -> Result<Vec<i32>, Error> {
        let array = if self.0.dtype() == Dtype::Int32 {
            self.0.clone()
        } else {
            backend(self.0.as_dtype(Dtype::Int32, context))?
        };
        let evaluated = backend(array.evaluated())?;
        if array.size() == 0 {
            return Ok(Vec::new());
        }
        evaluated.try_to_vec::<i32>().map_err(Error::backend)
    }

    fn require_finite(&self, context: &Self::Context) -> Result<(), Error> {
        if !matches!(
            self.0.dtype(),
            Dtype::Float16 | Dtype::Bfloat16 | Dtype::Float32 | Dtype::Float64
        ) {
            return Err(Error::backend(
                "finite-value admission requires floating values",
            ));
        }
        let invalid = backend(
            backend(backend(self.0.is_finite(context))?.logical_not(context))?.any(false, context),
        )?;
        backend(crate::backend::nn::tensor::register_device_validation(
            invalid,
            "non-finite floating values",
        ))
    }

    fn round_to_i32(&self, context: &Self::Context) -> Result<Self, Error> {
        self.require_finite(context)?;
        let rounded = backend(self.0.round(0, context))?;
        let below = backend(rounded.lt(Array::from_f32(-2147483648.0), context))?;
        let above = backend(rounded.ge(Array::from_f32(2147483648.0), context))?;
        let invalid = backend(backend(rounded.is_finite(context))?.logical_not(context))?;
        let invalid =
            backend(backend(invalid.logical_or(&below, context))?.logical_or(&above, context))?;
        backend(crate::backend::nn::tensor::register_device_validation(
            backend(invalid.any(false, context))?,
            "rounded value is outside I32",
        ))?;
        let zero = backend(Array::from_f32(0.0).as_dtype(rounded.dtype(), context))?;
        let safe = backend(safemlx::ops::r#where(&invalid, &zero, &rounded, context))?;
        tensor(safe.as_dtype(Dtype::Int32, context))
    }

    fn log1p(&self, context: &Self::Context) -> Result<Self, Error> {
        if !matches!(
            self.0.dtype(),
            Dtype::Float16 | Dtype::Bfloat16 | Dtype::Float32 | Dtype::Float64
        ) {
            return Err(Error::backend("log1p requires floating values"));
        }
        tensor(self.0.log1p(context))
    }

    fn full_f32(value: f32, shape: &[i32], context: &Self::Context) -> Result<Self, Error> {
        tensor(Array::full::<f32>(shape, Array::from_f32(value), context))
    }

    fn zeros_float(
        shape: &[i32],
        element: oi_kit_inference_nn::TensorElementType,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        let dtype = floating_dtype(element)
            .ok_or_else(|| Error::backend("zero allocation requires a floating precision"))?;
        tensor(safemlx::ops::zeros_dtype(shape, dtype, context))
    }

    fn full_i32(value: i32, shape: &[i32], context: &Self::Context) -> Result<Self, Error> {
        tensor(Array::full::<i32>(shape, Array::from_int(value), context))
    }

    fn add(&self, rhs: &Self, context: &Self::Context) -> Result<Self, Error> {
        tensor(Array::add(self.as_array(), rhs.as_array(), context))
    }

    fn subtract(&self, rhs: &Self, context: &Self::Context) -> Result<Self, Error> {
        tensor(Array::subtract(self.as_array(), rhs.as_array(), context))
    }

    fn multiply(&self, rhs: &Self, context: &Self::Context) -> Result<Self, Error> {
        tensor(Array::multiply(self.as_array(), rhs.as_array(), context))
    }

    fn cast_float(
        &self,
        element: oi_kit_inference_nn::TensorElementType,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        use oi_kit_inference_nn::TensorElementType as T;
        if !matches!(
            self.element_type(),
            Some(T::F16 | T::Bf16 | T::F32 | T::F64)
        ) {
            return Err(Error::backend("floating cast requires a floating input"));
        }
        let dtype = floating_dtype(element)
            .ok_or_else(|| Error::backend("floating cast requires a floating output"))?;
        tensor(self.as_array().as_dtype(dtype, context))
    }

    fn multiply_scalar(&self, rhs: f32, context: &Self::Context) -> Result<Self, Error> {
        let output = Array::multiply(self.as_array(), Array::from_f32(rhs), context)
            .map_err(Error::backend)?;
        if matches!(
            self.as_array().dtype(),
            safemlx::Dtype::Float16 | safemlx::Dtype::Bfloat16
        ) {
            tensor(output.as_dtype(self.as_array().dtype(), context))
        } else {
            Ok(MlxTensor::from_array(output))
        }
    }

    fn divide(&self, rhs: &Self, context: &Self::Context) -> Result<Self, Error> {
        tensor(Array::divide(self.as_array(), rhs.as_array(), context))
    }

    fn square(&self, context: &Self::Context) -> Result<Self, Error> {
        tensor(Array::square(self.as_array(), context))
    }

    fn abs(&self, context: &Self::Context) -> Result<Self, Error> {
        tensor(safemlx::ops::abs(self.as_array(), context))
    }
    fn sign(&self, context: &Self::Context) -> Result<Self, Error> {
        tensor(safemlx::ops::sign(self.as_array(), context))
    }
    fn reciprocal_sqrt(&self, context: &Self::Context) -> Result<Self, Error> {
        tensor(safemlx::ops::rsqrt(self.as_array(), context))
    }

    fn sqrt(&self, context: &Self::Context) -> Result<Self, Error> {
        tensor(safemlx::ops::sqrt(self.as_array(), context))
    }
    fn tanh(&self, context: &Self::Context) -> Result<Self, Error> {
        let input = self.as_array();
        if input.dtype() == safemlx::Dtype::Float32
            && context
                .get_device()
                .map_err(Error::backend)?
                .get_type()
                .map_err(Error::backend)?
                == safemlx::DeviceType::Cpu
        {
            // MLX's approximate SIMD tanh can move an F32 product across a
            // BF16 rounding boundary. Evaluate the host operation with libm.
            let contiguous = input.contiguous(false, context).map_err(Error::backend)?;
            let values = contiguous.into_evaluated().map_err(Error::backend)?;
            let output: Vec<_> = values.as_slice::<f32>().iter().map(|&x| x.tanh()).collect();
            return Ok(Self::from_array(Array::from_slice(&output, input.shape())));
        }
        tensor(safemlx::ops::tanh(input, context))
    }

    fn maximum_scalar(&self, rhs: f32, context: &Self::Context) -> Result<Self, Error> {
        let output = safemlx::ops::maximum(self.as_array(), Array::from_f32(rhs), context)
            .map_err(Error::backend)?;
        if matches!(
            self.as_array().dtype(),
            safemlx::Dtype::Float16 | safemlx::Dtype::Bfloat16
        ) {
            tensor(output.as_dtype(self.as_array().dtype(), context))
        } else {
            Ok(MlxTensor::from_array(output))
        }
    }

    fn maximum_i32(&self, rhs: i32, context: &Self::Context) -> Result<Self, Error> {
        tensor(safemlx::ops::maximum(
            self.as_array(),
            Array::from_int(rhs),
            context,
        ))
    }

    fn clip(&self, minimum: &Self, maximum: &Self, context: &Self::Context) -> Result<Self, Error> {
        tensor(safemlx::ops::clip(
            self.as_array(),
            (minimum.as_array(), maximum.as_array()),
            context,
        ))
    }

    fn softmax_axis(
        &self,
        axis: i32,
        precise: bool,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        tensor(softmax_axis(self.as_array(), axis, precise, context))
    }

    fn reshape(&self, shape: &[i32], context: &Self::Context) -> Result<Self, Error> {
        tensor(Array::reshape(self.as_array(), shape, context))
    }

    fn broadcast_to(&self, shape: &[i32], context: &Self::Context) -> Result<Self, Error> {
        tensor(safemlx::ops::broadcast_to(self.as_array(), shape, context))
    }

    fn transpose_axes(&self, axes: &[i32], context: &Self::Context) -> Result<Self, Error> {
        tensor(Array::transpose_axes(self.as_array(), axes, context))
    }

    fn swap_axes(&self, left: i32, right: i32, context: &Self::Context) -> Result<Self, Error> {
        tensor(Array::swap_axes(self.as_array(), left, right, context))
    }

    fn transpose(&self, context: &Self::Context) -> Result<Self, Error> {
        tensor(Array::transpose(self.as_array(), context))
    }

    fn expand_dims(&self, axis: i32, context: &Self::Context) -> Result<Self, Error> {
        tensor(Array::expand_dims(self.as_array(), axis, context))
    }

    fn squeeze_axes(&self, axes: &[i32], context: &Self::Context) -> Result<Self, Error> {
        tensor(Array::squeeze_axes(self.as_array(), axes, context))
    }

    fn index(&self, indexes: &[Index], context: &Self::Context) -> Result<Self, Error> {
        let indexes = indexes
            .iter()
            .map(|index| match index {
                Index::Full => (..).index_op(),
                Index::At(index) => index.index_op(),
                Index::Range(start, end) => (*start..*end).index_op(),
            })
            .collect::<SmallVec<[ArrayIndexOp<'_>; 5]>>();
        tensor(
            self.as_array()
                .try_index_device(indexes.as_slice(), context),
        )
    }

    fn reverse_last_axis(&self, context: &Self::Context) -> Result<Self, Error> {
        use safemlx::ops::indexing::{Ellipsis, IntoStrideBy};
        if self.shape().is_empty() {
            return Err(Error::backend("cannot reverse a scalar"));
        }
        tensor(
            self.0
                .try_index_device((Ellipsis, (..).stride_by(-1)), context),
        )
    }

    fn supports_row_selection(context: &Self::Context) -> bool {
        context
            .get_device()
            .and_then(|device| device.get_type())
            .is_ok_and(|device| device == safemlx::DeviceType::Gpu)
    }

    fn topk_rows(
        &self,
        rows: &Self,
        count: i32,
        context: &Self::Context,
    ) -> Result<Option<(Self, Self)>, Error> {
        if context
            .get_device()
            .map_err(Error::backend)?
            .get_type()
            .map_err(Error::backend)?
            != safemlx::DeviceType::Gpu
        {
            return Ok(None);
        }
        if self.0.ndim() != 1
            || self.0.dtype() != Dtype::Float32
            || rows.0.ndim() != 2
            || rows.0.dtype() != Dtype::Int32
            || rows.0.dim(0) != self.0.dim(0)
            || count <= 0
        {
            return Err(Error::backend("invalid top-k row geometry"));
        }
        let invalid =
            backend(backend(self.0.abs(context))?.lt(Array::from_f32(f32::INFINITY), context))?;
        let invalid = backend(invalid.logical_not(context))?;
        backend(crate::backend::nn::tensor::register_device_validation(
            backend(invalid.any(false, context))?,
            "nonfinite row selection score",
        ))?;
        let order = backend(safemlx::ops::argsort_axis(
            &backend(self.0.multiply(Array::from_f32(-1.), context))?,
            0,
            context,
        ))?;
        let order = backend(order.try_index_device(..count.min(self.0.dim(0)), context))?;
        Ok(Some((
            backend(self.0.take_axis(&order, 0, context))?.into(),
            backend(rows.0.take_axis(&order, 0, context))?.into(),
        )))
    }

    fn sorted_unique_indices(
        &self,
        upper: i32,
        context: &Self::Context,
    ) -> Result<Option<Self>, Error> {
        if context
            .get_device()
            .map_err(Error::backend)?
            .get_type()
            .map_err(Error::backend)?
            != safemlx::DeviceType::Gpu
        {
            return Ok(None);
        }
        if self.0.ndim() != 2 || self.0.dtype() != Dtype::Int32 || upper < 0 {
            return Err(Error::backend("invalid ordered index geometry"));
        }
        let range = backend(self.0.lt(Array::from_int(0), context))?;
        let range = backend(range.logical_or(
            &backend(self.0.ge(Array::from_int(upper), context))?,
            context,
        ))?;
        let mut invalid = backend(range.any(false, context))?;
        if self.0.dim(1) > 1 {
            let left = backend(self.0.try_index_device((.., ..self.0.dim(1) - 1), context))?;
            let right = backend(self.0.try_index_device((.., 1..), context))?;
            invalid = backend(invalid.logical_or(
                &backend(backend(left.ge(right, context))?.any(false, context))?,
                context,
            ))?;
        }
        let sorted = backend(safemlx::ops::sort_axis(
            &backend(self.0.reshape(&[-1], context))?,
            0,
            context,
        ))?;
        if sorted.dim(0) > 1 {
            let left = backend(sorted.try_index_device(..sorted.dim(0) - 1, context))?;
            let right = backend(sorted.try_index_device(1.., context))?;
            invalid = backend(invalid.logical_or(
                &backend(backend(left.eq(right, context))?.any(false, context))?,
                context,
            ))?;
        }
        backend(crate::backend::nn::tensor::register_device_validation(
            invalid,
            "invalid ordered unique indices",
        ))?;
        Ok(Some(sorted.into()))
    }

    fn frame_1d(&self, width: i32, step: i32, context: &Self::Context) -> Result<Self, Error> {
        let shape =
            oi_kit_inference_nn::operation_geometry::frame_shape_1d(self.shape(), width, step)?;
        let strides = [i64::from(self.dim(1)), i64::from(step), 1];
        tensor(self.0.as_strided(&shape[..], &strides[..], 0, context))
    }

    fn take_axis(&self, indexes: &Self, axis: i32, context: &Self::Context) -> Result<Self, Error> {
        let rank = i32::try_from(self.as_array().ndim()).map_err(Error::backend)?;
        let normalized = if axis < 0 { axis + rank } else { axis };
        if !(0..rank).contains(&normalized) {
            return Err(Error::backend("gather axis is outside tensor rank"));
        }
        let indexes = crate::backend::nn::tensor::validate_take_indices(
            indexes.as_array(),
            self.as_array().dim(normalized),
            context,
        )
        .map_err(Error::backend)?;
        tensor(Array::take_axis(self.as_array(), &indexes, axis, context))
    }

    fn gather_paired_rows(
        tables: &[(&Self, &Self)],
        indexes: &Self,
        context: &Stream,
    ) -> Result<Vec<(Self, Self)>, Error> {
        let rows = oi_kit_inference_nn::codebooks::paired_row_extent(tables, indexes)?;
        // All tables have the same index domain. Synchronous callers need one
        // bounds reduction for the bank; deferred callers retain one assertion.
        let safe = backend(crate::backend::nn::tensor::validate_take_indices(
            indexes.as_array(),
            rows,
            context,
        ))?;
        tables
            .iter()
            .enumerate()
            .map(|(i, (left, right))| {
                let i = i as i32;
                let ids = backend(safe.try_index_device(i..i + 1, context))?;
                let ids = backend(ids.squeeze_axes(&[0], context))?;
                Ok((
                    tensor(Array::take_axis(left.as_array(), &ids, 0, context))?,
                    tensor(Array::take_axis(right.as_array(), &ids, 0, context))?,
                ))
            })
            .collect()
    }

    fn ranked_topk(&self, count: i32, context: &Stream) -> Result<(Self, Self), Error> {
        use safemlx::ops::indexing::{take_along_axis, Ellipsis};
        let scores = self.as_array();
        let width = self.shape().last().copied().unwrap_or(0);
        if count <= 0 || count > width || !scores.dtype().is_float() {
            return Err(Error::backend("invalid ranked final-axis selection"));
        }
        if scores.size() == 0 {
            let empty = backend(scores.try_index_device((Ellipsis, ..count), context))?;
            let indices = tensor(empty.as_dtype(Dtype::Int32, context))?;
            return Ok((empty.into(), indices));
        }
        let finite =
            backend(backend(scores.abs(context))?.lt(Array::from_f32(f32::INFINITY), context))?;
        backend(crate::backend::nn::tensor::register_device_validation(
            backend(backend(finite.logical_not(context))?.any(false, context))?,
            "nonfinite ranked selection score",
        ))?;
        let indices = backend(ranked::ranked_indices(scores, count, context))?;
        Ok((
            tensor(take_along_axis(scores, &indices, -1, context))?,
            indices.into(),
        ))
    }

    fn scatter_last_axis(
        &self,
        indices: &Self,
        values: &Self,
        context: &Stream,
    ) -> Result<Self, Error> {
        let shape = self.shape();
        let index_shape = indices.shape();
        let rank = shape.len();
        if rank == 0
            || index_shape.len() != rank
            || values.shape() != index_shape
            || shape[..rank - 1] != index_shape[..rank - 1]
            || shape[rank - 1] <= 0
            || !matches!(indices.0.dtype(), Dtype::Int32 | Dtype::Int64)
        {
            return Err(Error::backend("invalid strict final-axis scatter geometry"));
        }
        let width = shape[rank - 1];
        let valid = backend(
            backend(indices.0.ge(Array::from_int(0), context))?.logical_and(
                backend(indices.0.lt(Array::from_int(width), context))?,
                context,
            ),
        )?;
        let mut invalid = backend(backend(valid.logical_not(context))?.any(false, context))?;
        if index_shape[rank - 1] > 1 {
            let sorted = backend(
                backend(safemlx::ops::sort_axis(&indices.0, -1, context))?
                    .reshape(&[-1, index_shape[rank - 1]], context),
            )?;
            let left =
                backend(sorted.try_index_device((.., ..index_shape[rank - 1] - 1), context))?;
            let right = backend(sorted.try_index_device((.., 1..), context))?;
            invalid = backend(invalid.logical_or(
                backend(backend(left.eq(right, context))?.any(false, context))?,
                context,
            ))?;
        }
        backend(crate::backend::nn::tensor::register_device_validation(
            invalid,
            "scatter indices must be unique and within the destination axis",
        ))?;
        let safe = backend(safemlx::ops::r#where(
            &valid,
            &indices.0,
            Array::from_int(0),
            context,
        ))?;
        let safe = backend(safe.as_dtype(Dtype::Int32, context))?;
        tensor(self.0.put_along_axis(
            &safe,
            backend(values.0.as_dtype(self.0.dtype(), context))?,
            -1,
            context,
        ))
    }

    fn zeros_like(&self, context: &Self::Context) -> Result<Self, Error> {
        tensor(safemlx::ops::zeros_like(self.as_array(), context))
    }

    fn prefix_mask(lengths: &[i32], keys: i32, context: &Stream) -> Result<Self, Error> {
        let rows = i32::try_from(lengths.len()).map_err(Error::backend)?;
        if keys < 0 {
            return Err(Error::backend("negative prefix mask width"));
        }
        let constant = if lengths.iter().all(|&end| end >= keys) {
            Some(true)
        } else if lengths.iter().all(|&end| end <= 0) {
            Some(false)
        } else {
            None
        };
        if let Some(value) = constant {
            return tensor(safemlx::ops::broadcast_to(
                Array::from_bool(value),
                &[rows, keys],
                context,
            ));
        }
        let ends = Array::from_slice(lengths, &[rows, 1]);
        let columns = backend(Array::arange::<_, i32>(None, keys, None, context))?;
        tensor(columns.lt(&ends, context))
    }

    fn equal_i32(&self, value: i32, context: &Self::Context) -> Result<Self, Error> {
        tensor(self.as_array().eq(Array::from_int(value), context))
    }

    fn logical_or(&self, rhs: &Self, context: &Self::Context) -> Result<Self, Error> {
        tensor(Array::logical_or(self.as_array(), rhs.as_array(), context))
    }

    fn where_condition(
        condition: &Self,
        when_true: &Self,
        when_false: &Self,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        tensor(safemlx::ops::r#where(
            condition.as_array(),
            when_true.as_array(),
            when_false.as_array(),
            context,
        ))
    }

    fn masked_scatter(
        &self,
        mask: &Self,
        source: &Self,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        if let Some(output) = backend(masked_scatter::rows(
            self.as_array(),
            mask.as_array(),
            source.as_array(),
            context,
        ))? {
            return Ok(Self::from_array(output));
        }
        tensor(safemlx::ops::indexing::masked_scatter(
            self.as_array(),
            mask.as_array(),
            source.as_array(),
            context,
        ))
    }

    fn rope_with_frequencies(
        &self,
        dimensions: i32,
        traditional: bool,
        offset: i32,
        frequencies: &Self,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        tensor(safemlx::fast::rope(
            self.as_array(),
            dimensions,
            traditional,
            None::<f32>,
            1.0,
            offset,
            frequencies.as_array(),
            context,
        ))
    }

    fn concatenate(values: &[Self], axis: i32, context: &Self::Context) -> Result<Self, Error> {
        tensor(concatenate_axis(values, axis, context))
    }

    fn stack(values: &[Self], axis: i32, context: &Self::Context) -> Result<Self, Error> {
        tensor(stack_axis(values, axis, context))
    }

    fn matmul(lhs: &Self, rhs: &Self, context: &Self::Context) -> Result<Self, Error> {
        tensor(matmul(lhs.as_array(), rhs.as_array(), context))
    }

    fn linear_projection(
        input: &Self,
        weight: &Self,
        transpose_weights: bool,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        if transpose_weights {
            return tensor(crate::backend::nn::linear::dense_projection(
                input.as_array(),
                weight.as_array(),
                context,
            ));
        }
        if input.as_array().dtype() == Dtype::Bfloat16
            && weight.as_array().dtype() == Dtype::Bfloat16
        {
            if let Some(output) = backend(crate::backend::nn::matrix::bf16_column_projection(
                input.as_array(),
                &backend(weight.as_array().transpose(context))?,
                context,
            ))? {
                return Ok(Self::from_array(output));
            }
        }
        Self::matmul(input, weight, context)
    }

    fn matmul_cast(
        lhs: &Self,
        rhs: &Self,
        compute: oi_kit_inference_nn::TensorElementType,
        output: oi_kit_inference_nn::TensorElementType,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        // Metal has no FP64 tensor arithmetic. Keep the operands and result at
        // their declared precision across the host computation boundary.
        #[cfg(target_vendor = "apple")]
        let host = if compute == oi_kit_inference_nn::TensorElementType::F64
            && backend(backend(context.get_device())?.get_type())? == safemlx::DeviceType::Gpu
        {
            Some(backend(crate::backend::nn::matrix::host_compute_stream(
                context,
            ))?)
        } else {
            None
        };
        #[cfg(target_vendor = "apple")]
        let context = host.as_ref().unwrap_or(context);
        let lhs = lhs.cast_float(compute, context)?;
        let rhs = rhs.cast_float(compute, context)?;
        Self::matmul(&lhs, &rhs, context)?.cast_float(output, context)
    }

    fn ordered_f32_row_mix(
        values: &Self,
        queries: &Self,
        query_count: i32,
        scale: f32,
        context: &Stream,
    ) -> Result<Self, Error> {
        use oi_kit_inference_nn::arithmetic::ordered_f32;
        let shape = ordered_f32::row_mix_shape(values, queries, query_count, scale)?;
        if let Some(output) = backend(crate::backend::nn::ordered_f32::mix_rows(
            values.as_array(),
            queries.as_array(),
            shape,
            query_count,
            scale,
            context,
        ))? {
            return Ok(Self::from_array(output));
        }
        if shape[0] != 0
            && shape[1] != 0
            && backend(crate::backend::nn::ordered_f32::supported(context))?
        {
            let host = backend(crate::backend::nn::matrix::host_compute_stream(context))?;
            return tensor(safemlx::transforms::host_arithmetic::mix_rows(
                values.as_array(),
                queries.as_array(),
                query_count,
                scale,
                &host,
                context,
            ));
        }
        ordered_f32::mix_rows(values, queries, query_count, scale, context)
    }

    fn scalar_f32_activation(
        input: &Self,
        activation: oi_kit_inference_nn::arithmetic::ScalarF32Activation,
        context: &Stream,
    ) -> Result<Self, Error> {
        use crate::backend::nn::arithmetic::{f32_pointwise, Pointwise};
        use oi_kit_inference_nn::arithmetic::ScalarF32Activation;
        let operation = match activation {
            ScalarF32Activation::Sigmoid => Pointwise::OrderedSigmoid,
            ScalarF32Activation::Tanh => Pointwise::OrderedTanh,
            ScalarF32Activation::PairedTanh => Pointwise::PairedTanh,
        };
        if let Some(output) = backend(f32_pointwise(input.as_array(), operation, context))? {
            return Ok(Self::from_array(output));
        }
        activation.apply(input, context)
    }

    fn ordered_f32_sigmoid_product(
        logits: &Self,
        values: &Self,
        context: &Stream,
    ) -> Result<Self, Error> {
        use crate::backend::nn::arithmetic::{f32_pointwise, Pointwise};
        if let Some(output) = backend(f32_pointwise(
            logits.as_array(),
            Pointwise::SigmoidProduct(values.as_array()),
            context,
        ))? {
            return Ok(Self::from_array(output));
        }
        oi_kit_inference_nn::arithmetic::ordered_f32::sigmoid_product(logits, values, context)
    }

    fn ordered_f32_softcapped_silu(
        gate: &Self,
        up: &Self,
        gate_cap: f32,
        up_cap: f32,
        context: &Stream,
    ) -> Result<Self, Error> {
        if let Some(output) = backend(
            crate::backend::nn::gated_arithmetic::ordered_softcapped_silu(
                gate.as_array(),
                up.as_array(),
                gate_cap,
                up_cap,
                context,
            ),
        )? {
            return Ok(Self::from_array(output));
        }
        if gate.as_array().size() != 0
            && crate::backend::nn::native_quantization::uses_metal_device(backend(
                backend(context.get_device())?.get_type(),
            )?)
        {
            let host = backend(crate::backend::nn::matrix::host_compute_stream(context))?;
            let output = backend(safemlx::transforms::host_arithmetic::softcapped_silu(
                gate.as_array(),
                up.as_array(),
                gate_cap,
                up_cap,
                &host,
            ))?;
            // Finish each routed batch before its intermediates can accumulate
            // in the graph with the remaining layers.
            backend(safemlx::transforms::eval([&output]))?;
            return Ok(Self::from_array(output));
        }
        oi_kit_inference_nn::arithmetic::ordered_f32::softcapped_silu(
            gate, up, gate_cap, up_cap, context,
        )
    }

    fn shared_query_f32_attention(
        queries: &Self,
        key_values: &Self,
        scale: f32,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        if let Some(output) = backend(crate::backend::nn::ordered_f32::shared_query_attention(
            queries.as_array(),
            key_values.as_array(),
            scale,
            context,
        ))? {
            return Ok(Self::from_array(output));
        }
        #[cfg(target_vendor = "apple")]
        let host = backend(crate::backend::nn::matrix::host_compute_stream(context))?;
        #[cfg(target_vendor = "apple")]
        let context = &host;
        #[cfg(target_vendor = "apple")]
        let scores = {
            let [1, 1, query_count, width] = *queries.shape() else {
                return Err(Error::backend("invalid F32 shared query shape"));
            };
            let [batch, positions, key_count, key_width] = *key_values.shape() else {
                return Err(Error::backend("invalid F32 key shape"));
            };
            if width != key_width
                || width <= 0
                || key_count <= 0
                || query_count <= 0
                || queries.element_type() != Some(oi_kit_inference_nn::TensorElementType::F32)
                || key_values.element_type() != Some(oi_kit_inference_nn::TensorElementType::F32)
            {
                return Err(Error::backend(
                    "F32 query and key dimensions or dtypes differ",
                ));
            }
            if query_count == 1 {
                Self::matmul(queries, &key_values.swap_axes(-1, -2, context)?, context)?
            } else {
                // Submit both host-readable operands together. Everything
                // from scores through the value product stays on this stream.
                let operands = backend(Array::into_evaluated_batch(vec![
                    backend(queries.as_array().contiguous(false, context))?,
                    backend(key_values.as_array().contiguous(false, context))?,
                ]))?;
                let scores = backend(safemlx::ops::aligned_f32_query_scores(
                    operands[0].as_slice::<f32>(),
                    operands[1].as_slice::<f32>(),
                    width as usize,
                    key_count as usize,
                ))?;
                Self::from_f32_slice(
                    scores.as_ref(),
                    &[batch, positions, query_count, key_count],
                    context,
                )?
            }
        };
        #[cfg(not(target_vendor = "apple"))]
        let scores = Self::matmul(queries, &key_values.swap_axes(-1, -2, context)?, context)?;
        oi_kit_inference_nn::arithmetic::apply_shared_query_f32_attention(
            &scores, key_values, scale, context,
        )
    }

    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    fn supports_row_mix_replay(
        arithmetic: oi_kit_inference_nn::arithmetic::RowMixArithmetic,
        query_count: i32,
        entries: i32,
        width: i32,
        context: &Stream,
    ) -> bool {
        Self::supports_fixed_shape_replay(context)
            && match arithmetic {
                oi_kit_inference_nn::arithmetic::RowMixArithmetic::SharedQuery => {
                    crate::backend::nn::ordered_f32::shared_query_geometry(
                        query_count,
                        entries,
                        width,
                    )
                }
                oi_kit_inference_nn::arithmetic::RowMixArithmetic::Ordered => {
                    crate::backend::nn::ordered_f32::ordered_row_mix_geometry(
                        query_count,
                        entries,
                        width,
                    )
                }
            }
    }

    fn ordered_f32_sum_last(input: &Self, context: &Stream) -> Result<Self, Error> {
        if let Some(output) = backend(crate::backend::nn::ordered_f32::sum_last(
            input.as_array(),
            context,
        ))? {
            return Ok(Self::from_array(output));
        }
        oi_kit_inference_nn::arithmetic::ordered_f32::sum_last(input, context)
    }

    fn ordered_f32_l2_clip(
        input: &Self,
        gain: Option<&Self>,
        threshold: f32,
        epsilon: f32,
        arithmetic: oi_kit_inference_nn::L2ClipArithmetic,
        output: oi_kit_inference_nn::TensorElementType,
        context: &Stream,
    ) -> Result<Self, Error> {
        if let Some(dtype) = floating_dtype(output) {
            if let Some(result) = backend(crate::backend::nn::ordered_f32::l2_clip(
                input.as_array(),
                gain.map(Self::as_array),
                threshold,
                epsilon,
                arithmetic,
                dtype,
                context,
            ))? {
                return Ok(Self::from_array(result));
            }
        }
        oi_kit_inference_nn::arithmetic::ordered_f32::l2_clip(
            input, gain, threshold, epsilon, arithmetic, output, context,
        )
    }

    fn sum_axis(
        value: &Self,
        axis: i32,
        keep_dims: bool,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        tensor(sum_axis(value.as_array(), axis, keep_dims, context))
    }

    fn mean_axis(
        value: &Self,
        axis: i32,
        keep_dims: bool,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        tensor(safemlx::ops::mean_axis(
            value.as_array(),
            axis,
            keep_dims,
            context,
        ))
    }

    fn argmin_axis(
        value: &Self,
        axis: i32,
        keep_dims: bool,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        let indices = backend(argmin_axis!(
            value.as_array(),
            axis,
            keep_dims = keep_dims,
            stream = context
        ))?;
        // Native argmin emits U32; the source axis has I32 extent, so this
        // exact integer conversion cannot overflow for any selected index.
        tensor(indices.as_dtype(Dtype::Int32, context))
    }

    fn rfft(&self, length: i32, axis: i32, context: &Self::Context) -> Result<(Self, Self), Error> {
        let geometry = oi_kit_inference_nn::operation_geometry::RealFftGeometry::new(
            self.shape(),
            length,
            axis,
        )?;
        if self.as_array().dtype() != Dtype::Float32 {
            return Err(Error::backend("forward real FFT requires F32 input"));
        }
        let spectrum = backend(safemlx::fft::rfft(
            self.as_array(),
            geometry.length(),
            geometry.axis(),
            context,
        ))?;
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        if backend(backend(context.get_device())?.get_type())? == safemlx::DeviceType::Gpu {
            use safemlx::ops::indexing::Ellipsis;
            // Each complex64 element stores two adjacent F32 components. Expose
            // that pair on its own axis so both views retain the FFT backing.
            let pairs = backend(spectrum.expand_dims(-1, context))?;
            let pairs = backend(pairs.view_dtype(Dtype::Float32, context))?;
            return Ok((
                tensor(pairs.try_index_device((Ellipsis, 0), context))?,
                tensor(pairs.try_index_device((Ellipsis, 1), context))?,
            ));
        }
        Ok((
            tensor(spectrum.real(context))?,
            tensor(spectrum.imag(context))?,
        ))
    }

    fn host_rfft(
        &self,
        length: i32,
        axis: i32,
        context: &Self::Context,
    ) -> Result<(Self, Self), Error> {
        if backend(backend(context.get_device())?.get_type())? == safemlx::DeviceType::Cpu {
            return self.rfft(length, axis, context);
        }
        let host = backend(Stream::try_new_with_device(&safemlx::Device::new(
            safemlx::DeviceType::Cpu,
            0,
        )))?;
        let input = tensor(self.0.copy(&host))?;
        let (real, imaginary) = input.rfft(length, axis, &host)?;
        Ok((
            tensor(real.0.copy(context))?,
            tensor(imaginary.0.copy(context))?,
        ))
    }

    fn irfft(
        real: &Self,
        imaginary: &Self,
        length: i32,
        axis: i32,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        let geometry = oi_kit_inference_nn::operation_geometry::InverseRealFftGeometry::new(
            real.shape(),
            imaginary.shape(),
            length,
            axis,
        )?;
        if real.as_array().dtype() != Dtype::Float32
            || imaginary.as_array().dtype() != Dtype::Float32
        {
            return Err(Error::backend(
                "inverse real FFT requires F32 spectral components",
            ));
        }
        let imaginary = backend(imaginary.as_array().multiply(
            Array::from_complex(safemlx::complex64::new(0.0, 1.0)),
            context,
        ))?;
        let spectrum = backend(real.as_array().add(imaginary, context))?;
        tensor(safemlx::fft::irfft(
            &spectrum,
            geometry.length(),
            geometry.axis(),
            context,
        ))
    }

    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    fn try_windowed_overlap_add(
        &self,
        window: &Self,
        hop: i32,
        constrain: bool,
        context: &Self::Context,
    ) -> Result<Option<(Self, Self)>, Error> {
        backend(crate::backend::nn::windowed_overlap_add::apply(
            self.as_array(),
            window.as_array(),
            hop,
            constrain,
            context,
        ))
        .map(|result| result.map(|(audio, envelope)| (audio.into(), envelope.into())))
    }

    fn sin_cos(&self, context: &Self::Context) -> Result<(Self, Self), Error> {
        if self.as_array().dtype() != Dtype::Float32 {
            return Err(Error::backend("sine/cosine requires F32 input"));
        }
        Ok((
            tensor(self.as_array().sin(context))?,
            tensor(self.as_array().cos(context))?,
        ))
    }

    fn pad(
        value: &Self,
        widths: &[(i32, i32)],
        mode: PadMode,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        let mode = match mode {
            PadMode::Constant => MlxPadMode::Constant,
            PadMode::Edge => MlxPadMode::Edge,
        };
        tensor(pad(
            value.as_array(),
            widths,
            None::<Array>,
            Some(mode),
            context,
        ))
    }

    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    fn try_depthwise_f32_sum(
        input: &Self,
        weight: &Self,
        tokens: i32,
        dilation: i32,
        reduction: oi_kit_inference_nn::arithmetic::DepthwiseTapReduction,
        context: &Stream,
    ) -> Result<Option<Self>, Error> {
        backend(crate::backend::nn::gated_convolution::depthwise_f32_sum(
            input.as_array(),
            weight.as_array(),
            tokens,
            dilation,
            reduction,
            context,
        ))
        .map(|value| value.map(Self::from_array))
    }

    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    fn try_residual_depthwise_block(
        input: &Self,
        history: Option<&Self>,
        filter: &oi_kit_inference_nn::arithmetic::ResidualDepthwiseFilter<'_, Self>,
        context: &Stream,
    ) -> Result<Option<(Self, Self)>, Error> {
        backend(
            crate::backend::nn::gated_convolution::residual_depthwise_block(
                input.as_array(),
                history.map(Self::as_array),
                filter.weights.as_array(),
                filter
                    .modulation
                    .map(|(offsets, mode)| (offsets.as_array(), mode)),
                filter.scale,
                context,
            ),
        )
        .map(|result| result.map(|(output, history)| (output.into(), history.into())))
    }

    fn gated_causal_depthwise_step(
        projected: &Self,
        history: &Self,
        weight: &Self,
        context: &Stream,
    ) -> Result<Option<(Self, Self)>, Error> {
        backend(
            crate::backend::nn::gated_convolution::causal_depthwise_step(
                projected.as_array(),
                history.as_array(),
                weight.as_array(),
                context,
            ),
        )
        .map(|result| result.map(|(output, history)| (output.into(), history.into())))
    }

    fn gated_causal_depthwise_block(
        projected: &Self,
        history: Option<&Self>,
        weight: &Self,
        context: &Stream,
    ) -> Result<Option<(Self, Self)>, Error> {
        backend(
            crate::backend::nn::gated_convolution::causal_depthwise_block(
                projected.as_array(),
                history.map(Self::as_array),
                weight.as_array(),
                context,
            ),
        )
        .map(|result| result.map(|(output, history)| (output.into(), history.into())))
    }

    fn conv1d(
        input: &Self,
        weight: &Self,
        stride: i32,
        padding: i32,
        dilation: i32,
        groups: i32,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        tensor(conv1d(
            input.as_array(),
            weight.as_array(),
            stride,
            padding,
            dilation,
            groups,
            context,
        ))
    }

    fn conv2d(
        input: &Self,
        weight: &Self,
        stride: (i32, i32),
        padding: (i32, i32),
        dilation: (i32, i32),
        groups: i32,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        tensor(conv2d(
            input.as_array(),
            weight.as_array(),
            Some(stride),
            Some(padding),
            Some(dilation),
            Some(groups),
            context,
        ))
    }

    fn conv_transpose1d(
        input: &Self,
        weight: &Self,
        stride: i32,
        padding: i32,
        dilation: i32,
        output_padding: i32,
        groups: i32,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        tensor(conv_transpose1d(
            input.as_array(),
            weight.as_array(),
            stride,
            padding,
            dilation,
            output_padding,
            groups,
            context,
        ))
    }

    fn linear(
        input: &Self,
        weight: &Self,
        bias: Option<&Self>,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        let weight = backend(weight.as_array().transpose(context))?;
        match bias {
            Some(bias) => tensor(addmm(
                bias.as_array(),
                input.as_array(),
                &weight,
                None,
                None,
                context,
            )),
            None => tensor(matmul(input.as_array(), &weight, context)),
        }
    }

    fn linear_f16_fused_accumulation(
        input: &Self,
        weight: &Self,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        #[cfg(not(feature = "cuda"))]
        if let Some(output) = crate::backend::nn::arithmetic::binary16_projection(
            input.as_array(),
            weight.as_array(),
            context,
        )
        .map_err(Error::classified)?
        {
            return Ok(Self::from_array(output));
        }
        oi_kit_inference_nn::arithmetic::linear_binary16_lanes(
            input,
            weight,
            context,
            |x, y, lanes, stream| {
                tensor(crate::backend::nn::arithmetic::fused_binary16_lane(
                    x.as_array(),
                    y.as_array(),
                    lanes.as_array(),
                    stream,
                ))
            },
        )
    }

    fn layer_norm(
        input: &Self,
        weight: Option<&Self>,
        bias: Option<&Self>,
        epsilon: f32,
        arithmetic: oi_kit_inference_nn::LayerNormalizationArithmetic,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        if arithmetic != oi_kit_inference_nn::LayerNormalizationArithmetic::Native {
            return tensor(crate::backend::nn::normalization::ordered_layer_norm(
                input.as_array(),
                weight.map(MlxTensor::as_array),
                bias.map(MlxTensor::as_array),
                epsilon,
                arithmetic,
                context,
            ));
        }
        tensor(safemlx::fast::layer_norm(
            input.as_array(),
            weight.map(MlxTensor::as_array),
            bias.map(MlxTensor::as_array),
            epsilon,
            context,
        ))
    }

    fn gelu(input: &Self, context: &Self::Context) -> Result<Self, Error> {
        tensor(nn::gelu(input.as_array(), context))
    }

    fn elu(input: &Self, alpha: f32, context: &Self::Context) -> Result<Self, Error> {
        tensor(nn::elu(input.as_array(), Some(alpha), context))
    }

    fn rope(
        input: &Self,
        dimensions: i32,
        traditional: bool,
        base: f32,
        scale: f32,
        offset: i32,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        tensor(safemlx::fast::rope(
            input.as_array(),
            dimensions,
            traditional,
            base,
            scale,
            offset,
            None,
            context,
        ))
    }

    fn multi_axis_rotary_embeddings(
        position_ids: &Self,
        spec: &MultiAxisRotarySpec,
        context: &Self::Context,
    ) -> Result<(Self, Self), Error> {
        let dimensions = spec.dimensions()?;
        let position_shape = position_ids.shape();
        let axes = spec.axes.len() as i32;
        let rows = position_shape[..position_shape.len() - 1].iter().try_fold(
            1_i32,
            |rows, dimension| {
                rows.checked_mul(*dimension)
                    .ok_or_else(|| Error::backend("multi-axis position dimensions overflowed i32"))
            },
        )?;
        let positions = backend(position_ids.as_array().reshape(&[rows, axes], context))?;
        let (cosine, sine) = backend(rotary::tables(&positions, spec, dimensions, context))?;
        let mut output_shape = position_shape[..position_shape.len() - 1].to_vec();
        output_shape.push(dimensions);
        let cosine = backend(cosine.reshape(&output_shape, context))?;
        let sine = backend(sine.reshape(&output_shape, context))?;
        Ok((MlxTensor::from_array(cosine), MlxTensor::from_array(sine)))
    }

    fn masked_output_projection(
        input: MaskedOutputProjectionInput<'_, Self>,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        let hidden_shape = input.hidden.shape();
        let batch = hidden_shape[0];
        let sequence = hidden_shape[1];
        let vocabulary = input.output_weight.shape()[0];
        let centroids = input.centroid_logits.shape()[2];
        let per_centroid = vocabulary / centroids;
        let top_indices = backend(argpartition_axis(
            input.centroid_logits.as_array(),
            -input.top_centroids,
            -1,
            context,
        ))?;
        let top_indices =
            backend(top_indices.try_index_device((.., .., -input.top_centroids..), context))?;
        let ordering = backend(
            input
                .token_ordering
                .as_array()
                .reshape(&[centroids, per_centroid], context),
        )?;
        let selected_tokens = backend(ordering.try_index_device(&top_indices, context))?;
        let scatter_indices = backend(selected_tokens.reshape(&[batch, sequence, -1], context))?;
        let selected_logits = backend(masked_projection::selected_logits(
            input.hidden.as_array(),
            input.output_weight.as_array(),
            &scatter_indices,
            context,
        ))?;
        let minimum = backend(selected_logits.min(None, context))?;
        let masked_value = backend(minimum.subtract(Array::from_f32(input.mask_margin), context))?;
        let output = backend(full::<f32>(
            &[batch, sequence, vocabulary],
            masked_value,
            context,
        ))?;
        tensor(put_along_axis(
            output,
            scatter_indices,
            selected_logits,
            -1,
            context,
        ))
    }

    fn scaled_dot_product_attention(
        queries: &Self,
        keys: &Self,
        values: &Self,
        scale: f32,
        mask: AttentionMask<'_, Self>,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        let mask = match mask {
            AttentionMask::None => None,
            AttentionMask::Causal => Some(ScaledDotProductAttentionMask::Causal),
            AttentionMask::Tensor(mask) => {
                Some(ScaledDotProductAttentionMask::Array(mask.as_array()))
            }
        };
        tensor(scaled_dot_product_attention(
            queries.as_array(),
            keys.as_array(),
            values.as_array(),
            scale,
            mask,
            None,
            context,
        ))
    }
}
