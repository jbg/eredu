//! The workspace binding for a single graph-construction scope on unified Metal.

use crate::backend::submission_recovery::{Recovery, Retention, Status};
use std::{
    cell::{OnceCell, RefCell},
    rc::Rc,
};

use oi_kit_inference_core::{backend::PrefillWorkspace, capability::MemoryDomain};
use safemlx::{error::Exception, transforms, Array, Event, Stream};

struct GrantRetention {
    _grant: Rc<dyn PrefillWorkspace>,
}
impl Retention for GrantRetention {
    fn observe(&self, _: Status) {}
}
struct Binding {
    stream: i32,
    recovery: OnceCell<Option<Recovery<GrantRetention>>>,
    grant: Rc<dyn PrefillWorkspace>,
    pending_panel: RefCell<Option<Event>>,
}
thread_local! {
    static CURRENT: RefCell<Option<Rc<Binding>>> = const { RefCell::new(None) };
}

struct Restore(Option<Rc<Binding>>);
impl Drop for Restore {
    fn drop(&mut self) {
        CURRENT.replace(self.0.take());
    }
}

pub(crate) fn bind(
    stream: &Stream,
    grant: Rc<dyn PrefillWorkspace>,
) -> Option<Box<dyn std::any::Any>> {
    if oi_kit_inference_core::host_memory::apple_metal_semantics()
        != oi_kit_inference_core::PhysicalMemorySemantics::Unified
        || stream.get_device().ok()?.get_type().ok()? != safemlx::DeviceType::Gpu
    {
        return None;
    }
    let binding = Binding {
        stream: stream.get_index().ok()?,
        recovery: OnceCell::new(),
        pending_panel: RefCell::default(),
        grant,
    };
    Some(Box::new(Restore(CURRENT.replace(Some(Rc::new(binding))))))
}

fn current(stream: &Stream) -> Result<Option<Rc<Binding>>, Exception> {
    let Some(binding) = CURRENT.with_borrow(Clone::clone) else {
        return Ok(None);
    };
    Ok((binding.stream == stream.get_index()?).then_some(binding))
}

pub(super) fn reserve_extra(stream: &Stream, requested: usize) -> usize {
    let Some(binding) = current(stream).ok().flatten() else {
        return 0;
    };
    let granted = binding.grant.reserve_extra(
        &MemoryDomain::Unified,
        requested as u64,
        &crate::backend::residency::unified_allocation_headroom,
    );
    if granted == 0 {
        return 0;
    }
    let recovery = binding.recovery.get_or_init(|| {
        Recovery::begin(GrantRetention {
            _grant: binding.grant.clone(),
        })
        .ok()
    });
    if recovery.is_some() {
        granted as usize
    } else {
        0
    }
}

/// Reuse the panel workspace only once the previous consumer is finished.
pub(super) fn await_panel(stream: &Stream) -> Result<(), Exception> {
    if let Some(binding) = current(stream)? {
        if let Some(event) = binding.pending_panel.borrow().as_ref() {
            event.synchronize()?;
        }
        binding.pending_panel.take();
    }
    Ok(())
}

/// Submit the consumer while the binding's recovery scope holds the grant.
/// The host can construct the intervening graph before the next panel uses it.
pub(super) fn submit_panel(output: &Array, stream: &Stream) -> Result<(), Exception> {
    if let Some(binding) =
        current(stream)?.filter(|b| b.recovery.get().is_some_and(Option::is_some))
    {
        let event = transforms::async_eval_with_event([output])?;
        binding.pending_panel.replace(Some(event));
        Ok(())
    } else {
        transforms::eval([output])
    }
}
