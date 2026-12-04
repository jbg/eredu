//! Eviction order for physically stable pages in one live cache.

use super::{BlockLifecycle, CacheBlockId, CacheEvictionPolicy, CacheStreamId, CacheTier};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Bound::{Excluded, Unbounded};

type Priority = (u64, u64, CacheBlockId);

#[derive(Debug, Default)]
struct TierCandidates {
    // Only unleased, non-prefix pages can be selected.
    order: BTreeSet<Priority>,
    // All physically eligible pages occupy recent slots, including leased and
    // prefix pages. Position ties are resolved by descending block identity.
    streams: BTreeMap<CacheStreamId, BTreeSet<(i64, CacheBlockId)>>,
}

#[derive(Debug, Default)]
pub(super) struct EvictionIndex {
    policy: CacheEvictionPolicy,
    device: TierCandidates,
    host: TierCandidates,
    disk: TierCandidates,
}

impl EvictionIndex {
    pub(super) const fn new(policy: CacheEvictionPolicy) -> Self {
        const EMPTY: TierCandidates = TierCandidates {
            order: BTreeSet::new(),
            streams: BTreeMap::new(),
        };
        Self {
            policy,
            device: EMPTY,
            host: EMPTY,
            disk: EMPTY,
        }
    }

    fn tier_mut(&mut self, tier: CacheTier) -> &mut TierCandidates {
        match tier {
            CacheTier::Device => &mut self.device,
            CacheTier::Host => &mut self.host,
            CacheTier::Disk => &mut self.disk,
        }
    }

    pub(super) fn remove_rank(&mut self, id: &CacheBlockId, block: BlockLifecycle) {
        if let Some(tier) = block.eviction_tier {
            if let Some(key) = block.eviction_key(id, self.policy) {
                self.tier_mut(tier).order.remove(&key);
            }
        }
    }

    pub(super) fn insert_rank(&mut self, id: &CacheBlockId, block: BlockLifecycle) {
        if let Some(tier) = block.eviction_tier {
            if let Some(key) = block.eviction_key(id, self.policy) {
                self.tier_mut(tier).order.insert(key);
            }
        }
    }

    pub(super) fn remove(&mut self, id: &CacheBlockId, block: BlockLifecycle) {
        if let Some(tier) = block.eviction_tier {
            self.remove_rank(id, block);
            let streams = &mut self.tier_mut(tier).streams;
            let stream = CacheStreamId::from(id);
            let pages = streams.get_mut(&stream).expect("indexed page has a stream");
            pages.remove(&(id.start, id.clone()));
            if pages.is_empty() {
                streams.remove(&stream);
            }
        }
    }

    pub(super) fn insert(&mut self, id: &CacheBlockId, block: BlockLifecycle) {
        if let Some(tier) = block.eviction_tier {
            self.insert_rank(id, block);
            self.tier_mut(tier)
                .streams
                .entry(id.into())
                .or_default()
                .insert((id.start, id.clone()));
        }
    }

    pub(super) fn clear(&mut self) {
        *self = Self::new(self.policy);
    }

    pub(super) fn victim(
        &self,
        tier: CacheTier,
        required: Option<&CacheBlockId>,
        recent: usize,
    ) -> Option<CacheBlockId> {
        let tier = match tier {
            CacheTier::Device => &self.device,
            CacheTier::Host => &self.host,
            CacheTier::Disk => &self.disk,
        };
        tier.order
            .iter()
            .map(|(_, _, id)| id)
            .find(|&id| {
                if Some(id) == required {
                    return false;
                }
                if recent == 0 {
                    return true;
                }
                let pages = &tier.streams[&CacheStreamId::from(id)];
                pages.len() > recent
                    && pages
                        .range((Excluded((id.start, id.clone())), Unbounded))
                        .nth(recent - 1)
                        .is_some()
            })
            .cloned()
    }
}
