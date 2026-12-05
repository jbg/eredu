//! Causal depthwise filtering with an FP32 residual and replacement history.

use crate::{Error, Index, PadMode, Tensor, TensorElementType};

use super::{depthwise_f32_sum, DepthwiseTapReduction};

/// How per-group, newest-first tap offsets contribute to the convolution.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum TapModulation {
    /// Add each offset to its channel weight before multiplying the signal.
    AddToWeight,
    /// Sum the static convolution first, then add offset products newest first.
    AddProducts,
}

/// Scaling after the residual addition. The rounding boundary is explicit.
#[derive(Clone, Copy)]
pub enum ResidualScale {
    /// Multiply by the supplied factor.
    Multiply(f32),
    /// Divide by the supplied denominator.
    Divide(f32),
}

/// Parameters and FP32 arithmetic of a residual depthwise filter.
pub struct ResidualDepthwiseFilter<'a, T> {
    /// Per-channel weights in chronological order, shaped `[channels, taps]`.
    pub weights: &'a T,
    /// Optional per-position offsets shaped `[batch, time, groups, taps]`.
    pub modulation: Option<(&'a T, TapModulation)>,
    /// Scale applied before casting the result back to input precision.
    pub scale: ResidualScale,
}

impl<T: Tensor> ResidualDepthwiseFilter<'_, T> {
    /// Filters the input and returns the last `taps - 1` FP32 input rows.
    pub fn apply(
        &self,
        input: &T,
        history: Option<&T>,
        context: &T::Context,
    ) -> Result<(T, Option<T>), Error> {
        let ([batch, rows, channels], [outputs, taps]) = (input.shape(), self.weights.shape())
        else {
            return Err(Error::backend(
                "invalid residual depthwise filter dimensions",
            ));
        };
        let (batch, rows, channels, taps) = (*batch, *rows, *channels, *taps);
        if batch <= 0 || rows <= 0 || channels <= 0 || taps <= 0 || channels != *outputs {
            return Err(Error::backend("invalid residual depthwise filter geometry"));
        }
        let tail = taps - 1;
        let extent = rows
            .checked_add(tail)
            .ok_or_else(|| Error::backend("depthwise history span overflow"))?;
        if history.is_some_and(|h| {
            h.shape() != [batch, tail, channels] || h.element_type() != Some(TensorElementType::F32)
        }) {
            return Err(Error::backend("invalid residual depthwise filter history"));
        }
        if let Some((offsets, _)) = self.modulation {
            if !matches!(offsets.shape(), [b, r, groups, k] if *b == batch && *r == rows && *groups > 0 && channels % *groups == 0 && *k == taps)
            {
                return Err(Error::backend("invalid depthwise tap modulation"));
            }
        }
        let dtype = input
            .element_type()
            .filter(|t| {
                matches!(
                    t,
                    TensorElementType::F16 | TensorElementType::Bf16 | TensorElementType::F32
                )
            })
            .ok_or_else(|| {
                Error::backend("residual depthwise convolution requires floating input")
            })?;
        if tail > 0 {
            let native = match (rows, history) {
                (1, Some(history)) => {
                    T::try_residual_depthwise_step(input, history, self, context)?
                }
                _ => T::try_residual_depthwise_block(input, history, self, context)?,
            };
            if let Some((output, next)) = native {
                return Ok((output, Some(next)));
            }
        }
        let input = input.cast_float(TensorElementType::F32, context)?;
        let padded = if let Some(history) = history {
            T::concatenate(&[history.clone(), input.clone()], 1, context)?
        } else {
            T::pad(
                &input,
                &[(0, 0), (tail, 0), (0, 0)],
                PadMode::Constant,
                context,
            )?
        };
        let weights = self.weights.cast_float(TensorElementType::F32, context)?;
        let static_sum = || {
            depthwise_f32_sum(
                &padded,
                &weights.expand_dims(2, context)?,
                1,
                DepthwiseTapReduction::Sequential,
                context,
            )
        };
        let convolved = if let Some((offsets, mode)) = self.modulation {
            let groups = offsets.dim(2);
            let shape = [batch, rows, groups, channels / groups];
            let offsets = offsets.cast_float(TensorElementType::F32, context)?;
            let mut terms = (0..taps).map(|lag| {
                let t = tail - lag;
                let signal = padded
                    .index(&[Index::Full, Index::Range(t, t + rows)], context)?
                    .reshape(&shape, context)?;
                let offset = offsets
                    .index(
                        &[Index::Full, Index::Full, Index::Full, Index::At(lag)],
                        context,
                    )?
                    .expand_dims(-1, context)?;
                let gain = match mode {
                    TapModulation::AddProducts => offset,
                    TapModulation::AddToWeight => {
                        let weight = weights
                            .index(&[Index::Full, Index::At(t)], context)?
                            .reshape(&[1, 1, groups, channels / groups], context)?;
                        offset.add(&weight, context)?
                    }
                };
                signal.multiply(&gain, context)
            });
            let first = match mode {
                TapModulation::AddProducts => static_sum()?.reshape(&shape, context)?,
                TapModulation::AddToWeight => terms.next().expect("positive tap count")?,
            };
            terms
                .try_fold(first, |sum, term| sum.add(&term?, context))?
                .reshape(input.shape(), context)?
        } else {
            static_sum()?
        };
        let residual = input.add(&convolved, context)?;
        let output = match self.scale {
            ResidualScale::Multiply(factor) => residual.multiply_scalar(factor, context)?,
            ResidualScale::Divide(denominator) => {
                residual.divide(&T::full_f32(denominator, &[1], context)?, context)?
            }
        }
        .cast_float(dtype, context)?;
        let history = (tail > 0)
            .then(|| {
                padded
                    .index(&[Index::Full, Index::Range(rows, extent)], context)?
                    .compact(context)
            })
            .transpose()?;
        Ok((output, history))
    }
}
