//! Process-local admission of additional prefill activation workspace.

use std::{cell::Cell, collections::BTreeMap, sync::Mutex};

use oi_kit_inference_core::{backend::PrefillWorkspace, capability::MemoryDomain};

// Leave headroom for the rest of the decoder, other processes and changes
// since observation. A long prompt cannot claim the whole physical pool.
const MAX_EXTRA_BYTES: u64 = 512 << 20;
static OUTSTANDING: Mutex<BTreeMap<MemoryDomain, u64>> = Mutex::new(BTreeMap::new());

/// Reusable claim on the process-wide extra workspace for an active prefill.
/// The last owner releases the reserved bytes after native work retires.
#[derive(Default)]
pub struct PrefillWorkspaceGrant {
    domain: std::cell::OnceCell<MemoryDomain>,
    requested: Cell<u64>,
    held: Cell<u64>,
}

impl PrefillWorkspace for PrefillWorkspaceGrant {
    fn reserve_extra(
        &self,
        domain: &MemoryDomain,
        requested: u64,
        headroom: &dyn Fn() -> Option<u64>,
    ) -> u64 {
        if self.domain.get_or_init(|| domain.clone()) != domain {
            return 0;
        }
        if requested > self.requested.get() {
            self.requested.set(requested);
            let limit = (headroom().unwrap_or(0) / 32).min(MAX_EXTRA_BYTES);
            let mut pools = OUTSTANDING.lock().unwrap_or_else(|e| e.into_inner());
            let used = pools.get(domain).copied().unwrap_or(0);
            let extra = (requested - self.held.get()).min(limit.saturating_sub(used));
            if extra != 0 {
                pools.insert(domain.clone(), used + extra);
                self.held.set(self.held.get() + extra);
            }
        }
        self.held.get().min(requested)
    }
}

impl Drop for PrefillWorkspaceGrant {
    fn drop(&mut self) {
        if self.held.get() == 0 {
            return;
        }
        let domain = self.domain.get().expect("reserved workspace has a pool");
        let mut pools = OUTSTANDING.lock().unwrap_or_else(|e| e.into_inner());
        let used = pools
            .get_mut(domain)
            .expect("reserved workspace is accounted");
        *used -= self.held.get();
        if *used == 0 {
            pools.remove(domain);
        }
    }
}
