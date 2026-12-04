//! CPU cache allocations with an unpublished writable suffix.
use std::{
    ops::{Deref, Range},
    sync::atomic::{AtomicUsize, Ordering},
};

use candle_core::{DType, Device, Result, Tensor};

/// Only a freshly allocated, contiguous CPU cache tensor has a reservation.
/// One handle owns the writer. Publishing a native handle permanently protects
/// its visible range, including any views or clones subsequently made from it.
#[derive(Debug)]
pub(crate) struct CandleValue {
    native: Tensor,
    reservation: Option<Box<Reservation>>,
}

#[derive(Debug)]
struct Reservation {
    axis: usize,
    exposed_end: AtomicUsize,
}

impl From<Tensor> for CandleValue {
    fn from(native: Tensor) -> Self {
        Self {
            native,
            reservation: None,
        }
    }
}

impl Deref for CandleValue {
    type Target = Tensor;

    fn deref(&self) -> &Tensor {
        // An unrestricted native borrow can produce a clone or any tensor view.
        if let Some(reservation) = &self.reservation {
            reservation
                .exposed_end
                .store(self.native.dims()[reservation.axis], Ordering::Relaxed);
        }
        &self.native
    }
}

impl AsRef<Tensor> for CandleValue {
    fn as_ref(&self) -> &Tensor {
        self
    }
}

impl CandleValue {
    pub(crate) fn into_native(self) -> Tensor {
        self.native
    }

    fn fresh(native: Tensor, axis: usize) -> Self {
        let reservation =
            (native.device().is_cpu() && native.is_contiguous() && !native.track_op()).then(|| {
                Box::new(Reservation {
                    axis,
                    exposed_end: AtomicUsize::new(0),
                })
            });
        Self {
            native,
            reservation,
        }
    }

    pub(crate) fn allocate(
        shape: &[usize],
        axis: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self::fresh(Tensor::zeros(shape, dtype, device)?, axis))
    }

    pub(crate) fn concatenate(values: &[&Tensor], axis: usize) -> Result<Self> {
        let native = Tensor::cat(values, axis)?;
        if values.len() == 1 || !native.device().is_cpu() {
            return Ok(native.into());
        }
        // Views can have distinct tensor IDs and the same storage. Keep all
        // operands alive while comparing storage identities, taking one read
        // lock at a time. Only independent output can acquire a writer.
        let storage_id = |tensor: &Tensor| std::ptr::from_ref(&*tensor.storage_and_layout().0);
        let output = storage_id(&native);
        Ok(if values.iter().any(|value| storage_id(value) == output) {
            native.into()
        } else {
            Self::fresh(native, axis)
        })
    }

    pub(crate) fn dims(&self) -> &[usize] {
        self.native.dims()
    }

    pub(crate) fn dtype(&self) -> DType {
        self.native.dtype()
    }

    pub(crate) fn device(&self) -> &Device {
        self.native.device()
    }

    pub(crate) fn elem_count(&self) -> usize {
        self.native.elem_count()
    }

    pub(crate) fn token_view(&self, axis: usize, range: Range<usize>) -> Result<Tensor> {
        let view = self.native.narrow(axis, range.start, range.len())?;
        if let Some(reservation) = &self.reservation {
            let end = if axis == reservation.axis {
                range.end
            } else {
                self.native.dims()[reservation.axis]
            };
            reservation.exposed_end.fetch_max(end, Ordering::Relaxed);
        }
        Ok(view)
    }

    pub(crate) fn try_write(&mut self, axis: usize, start: usize, source: &Self) -> Result<bool> {
        let Some(reservation) = &mut self.reservation else {
            return Ok(false);
        };
        if axis != reservation.axis
            || start < *reservation.exposed_end.get_mut()
            || !source.device().is_cpu()
            || source.native.track_op()
        {
            return Ok(false);
        }
        if source.elem_count() != 0 {
            // The input can itself be a strided or same-allocation view. Stage
            // just the update before taking the destination's storage write lock.
            self.native
                .slice_set(&source.native.force_contiguous()?, axis, start)?;
        }
        Ok(true)
    }
}
