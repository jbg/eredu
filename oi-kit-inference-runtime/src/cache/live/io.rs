//! Asynchronous host/disk residency operations.

use super::*;

#[derive(Debug, Clone)]
pub(super) struct DiskLocation {
    pub(super) path: PathBuf,
    pub(super) first_name: String,
    pub(super) second_name: String,
    pub(super) persistent: bool,
    pub(super) source: Option<(
        Arc<dyn oi_kit_inference_core::cache::mechanisms::PromptCacheShardPayload>,
        PromptCacheBlock,
    )>,
    pub(super) logical_bytes: u64,
}

impl From<crate::cache::PublishedLiveCacheBlock> for DiskLocation {
    fn from(block: crate::cache::PublishedLiveCacheBlock) -> Self {
        Self {
            path: block.path,
            first_name: block.names.0.into(),
            second_name: block.names.1.into(),
            persistent: false,
            source: None,
            logical_bytes: block.logical_bytes,
        }
    }
}

#[allow(
    clippy::large_enum_variant,
    reason = "Keep native cache I/O requests inline when enqueuing a read or write"
)]
pub(super) enum DiskTask<M: LiveCacheBackend> {
    Write {
        directory: PathBuf,
        block: HostCacheBlock<M>,
        commit: DiskWriteCommit<M>,
        worker_charge: CacheWorkerCharge,
    },
    Read {
        location: DiskLocation,
        representation: CacheRepresentation,
        bytes: u64,
        shapes: [Vec<i32>; 2],
        dtypes: [String; 2],
        host_admission: CachePoolReservation,
        transfer: Arc<CachePoolReservation>,
    },
    #[cfg(test)]
    PauseWrite {
        block: HostCacheBlock<M>,
        started: mpsc::Sender<()>,
        release: mpsc::Receiver<()>,
        commit: DiskWriteCommit<M>,
        staged: crate::cache::StagedLiveCacheBlock,
    },
}

pub(super) struct DiskWriteCommit<M: LiveCacheBackend> {
    pub(super) state: Weak<Mutex<CacheManagerState<M>>>,
    pub(super) key: CacheIoOperationKey,
    pub(super) reservation_id: u64,
    pub(super) armed: bool,
}

#[derive(Debug, Clone)]
pub(super) struct HostWriteReservation<M: LiveCacheBackend> {
    pub(super) reservation_id: u64,
    pub(super) logical_bytes: u64,
    pub(super) host_capacity: u64,
    pub(super) ticket: DiskTicket<M>,
}

#[derive(Debug, Clone)]
pub(super) struct RetiringHostDemotion {
    pub(super) id: CacheBlockId,
    pub(super) device_bytes: u64,
    pub(super) host_bytes: u64,
}

#[derive(Debug, Clone)]
pub(super) enum DiskResult<M: LiveCacheBackend> {
    Write,
    Read(CompletedHostBlock<M>),
}

impl<M: LiveCacheBackend> DiskWriteCommit<M> {
    pub(super) fn complete(
        &self,
        staged: Result<crate::cache::StagedLiveCacheBlock, CacheResidencyError>,
    ) -> CacheTaskResult<DiskResult<M>> {
        let staged = staged.map_err(Arc::new);
        let Some(state) = self.state.upgrade() else {
            return staged.map(|_| DiskResult::Write);
        };
        let mut state = state
            .lock()
            .map_err(|_| Arc::new(CacheResidencyError::ManagerPoisoned))?;
        let generation = state.generation;
        if generation != self.key.generation {
            return staged.map(|_| DiskResult::Write);
        }
        let bytes = state
            .blocks
            .get(&self.key.id)
            .map_or(0, |record| record.bytes);
        let result = staged.and_then(|staged| {
            state
                .blocks
                .edit(&self.key.id, |record| {
                    staged.publish(generation, Some(&mut record.physical))
                })
                .unwrap_or(Ok(false))
                .map_err(|error| Arc::new(error.into()))
        });
        match &result {
            Ok(true) => {
                state.telemetry.report.transfer_bytes += bytes;
                state.telemetry.report.disk_demotions += 1;
                let activity = state.layer_activity_mut(self.key.id.global_layer);
                activity.transfer_bytes += bytes;
                activity.disk_demotions += 1;
            }
            Ok(false) => {}
            Err(error) => {
                state.blocks.edit(&self.key.id, |record| {
                    record.physical.fail_io_if_matches(&self.key)
                });
                state.telemetry.report.failures += 1;
                state.layer_activity_mut(self.key.id.global_layer).failures += 1;
                state.background_disk_error = Some(Arc::clone(error));
            }
        }
        publish_usage(&mut state);
        result.map(|_| DiskResult::Write)
    }
}

impl<M: LiveCacheBackend> Drop for DiskWriteCommit<M> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let Some(state) = self.state.upgrade() else {
            return;
        };
        let Ok(mut state) = state.lock() else {
            return;
        };
        if state
            .host_write_reservations
            .get(&self.key)
            .is_none_or(|reservation| reservation.reservation_id != self.reservation_id)
        {
            return;
        }
        state.blocks.edit(&self.key.id, |record| {
            record.physical.fail_io_if_matches(&self.key)
        });
        if state.host_write_reservations.remove(&self.key).is_some() {
            publish_usage(&mut state);
        }
    }
}

type RuntimeDiskWorker<M> = CacheIoWorker<DiskTask<M>, CacheTaskResult<DiskResult<M>>>;
type RuntimeDiskSubmission<M> = CacheIoSubmission<DiskTask<M>, CacheTaskResult<DiskResult<M>>>;

#[derive(Debug, Clone)]
pub(super) struct DiskTicket<M: LiveCacheBackend> {
    pub(super) inner: CacheIoTicket<CacheTaskResult<DiskResult<M>>>,
}

impl<M: LiveCacheBackend> std::ops::Deref for DiskTicket<M> {
    type Target = CacheIoTicket<CacheTaskResult<DiskResult<M>>>;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<M: LiveCacheBackend> DiskTicket<M> {
    pub(super) fn wait(&self) -> Result<DiskResult<M>, CacheResidencyError> {
        self.inner
            .wait()
            .map_err(disk_worker_error)?
            .map_err(Into::into)
    }

    pub(super) fn cancel(&self) -> bool {
        self.inner.cancel()
    }

    pub(super) fn wait_for_task_resources(&self) -> Result<(), CacheResidencyError> {
        self.inner
            .wait_for_task_resources()
            .map_err(disk_worker_error)
    }
}

pub(super) struct DiskSubmission<M: LiveCacheBackend> {
    pub(super) inner: RuntimeDiskSubmission<M>,
    pub(super) ticket: DiskTicket<M>,
    pub(super) write_reservation_id: Option<u64>,
}

impl<M: LiveCacheBackend> DiskSubmission<M> {
    pub(super) fn enqueue(self) -> Result<CacheIoSubmissionOutcome, CacheResidencyError> {
        self.inner.enqueue().map_err(disk_worker_error)
    }
}

#[derive(Debug)]
pub(super) struct DiskWorker<M: LiveCacheBackend> {
    pub(super) inner: RuntimeDiskWorker<M>,
}

impl<M: LiveCacheBackend> DiskWorker<M> {
    pub(super) fn new(capacity: usize) -> Result<Self, CacheResidencyError> {
        Ok(Self {
            inner: RuntimeDiskWorker::new(
                capacity,
                "oi-kit-inference-cache-disk",
                execute_disk_task,
                drop,
            )
            .map_err(disk_worker_error)?
            .with_nonblocking_drop(),
        })
    }

    pub(super) fn prepare(
        &self,
        key: CacheIoOperationKey,
        task: DiskTask<M>,
    ) -> Result<DiskSubmission<M>, CacheResidencyError> {
        self.prepare_with_write_reservation(key, task, None)
    }

    pub(super) fn prepare_with_write_reservation(
        &self,
        key: CacheIoOperationKey,
        task: DiskTask<M>,
        write_reservation_id: Option<u64>,
    ) -> Result<DiskSubmission<M>, CacheResidencyError> {
        let mut inner = self.inner.prepare(key, task).map_err(disk_worker_error)?;
        let joined = inner.joined;
        if joined {
            if let Some(DiskTask::Write { commit, .. }) = inner.joined_task_mut() {
                commit.armed = false;
            }
        }
        let ticket = DiskTicket {
            inner: inner.ticket.clone(),
        };
        Ok(DiskSubmission {
            inner,
            ticket,
            write_reservation_id: if joined { None } else { write_reservation_id },
        })
    }

    pub(super) fn prepare_write(
        &self,
        generation: u64,
        directory: &Path,
        id: &CacheBlockId,
        block: &HostCacheBlock<M>,
        state: Weak<Mutex<CacheManagerState<M>>>,
        worker_charge: CacheWorkerCharge,
    ) -> Result<DiskSubmission<M>, CacheResidencyError> {
        let reservation_id = NEXT_HOST_WRITE_RESERVATION_ID.fetch_add(1, Ordering::Relaxed);
        self.prepare_with_write_reservation(
            CacheIoOperationKey {
                generation,
                id: id.clone(),
                kind: CacheIoOperationKind::Write,
            },
            DiskTask::Write {
                directory: directory.to_path_buf(),
                block: block.clone(),
                worker_charge,
                commit: DiskWriteCommit {
                    state,
                    key: CacheIoOperationKey {
                        generation,
                        id: id.clone(),
                        kind: CacheIoOperationKind::Write,
                    },
                    reservation_id,
                    armed: true,
                },
            },
            Some(reservation_id),
        )
    }

    pub(super) fn prepare_read(
        &self,
        generation: u64,
        id: &CacheBlockId,
        location: &DiskLocation,
        record: &CacheBlockRecord<M>,
        host_admission: CachePoolReservation,
        transfer: Arc<CachePoolReservation>,
    ) -> Result<DiskSubmission<M>, CacheResidencyError> {
        self.prepare(
            CacheIoOperationKey {
                generation,
                id: id.clone(),
                kind: CacheIoOperationKind::Read,
            },
            DiskTask::Read {
                location: location.clone(),
                representation: id.representation,
                bytes: record.bytes,
                shapes: record.shapes.clone(),
                dtypes: record.dtypes.clone(),
                host_admission,
                transfer,
            },
        )
    }

    pub(super) fn retire(&self, ticket: &DiskTicket<M>) {
        self.inner.retire(&ticket.inner);
    }
}

pub(super) fn execute_disk_task<M: LiveCacheBackend>(
    task: DiskTask<M>,
) -> Result<CacheTaskResult<DiskResult<M>>, String> {
    let result = match task {
        DiskTask::Write {
            directory,
            block,
            commit,
            worker_charge,
        } => {
            let staged = catch_unwind(AssertUnwindSafe(|| {
                let views = host_cache_tensors::<M>(&block)?;
                crate::cache::stage_live_cache_block(&directory, &commit.key, views)
                    .map_err(CacheResidencyError::from)
            }))
            .unwrap_or_else(|_| {
                Err(CacheResidencyError::Runtime(
                    "live cache disk worker operation panicked".into(),
                ))
            });
            drop(block);
            let result = commit.complete(staged);
            drop(commit);
            drop(worker_charge);
            result
        }
        DiskTask::Read {
            location,
            representation,
            bytes,
            shapes,
            dtypes,
            host_admission,
            transfer,
        } => {
            let result =
                load_host_cache_block_direct::<M>(&location, representation, &shapes, &dtypes)
                    .and_then(|block| {
                        if block.shapes()? != shapes
                            || block.dtypes()? != dtypes
                            || block.bytes()? != bytes
                        {
                            return Err(CacheResidencyError::MalformedShard {
                                path: location.path,
                                reason: "array shape or dtype does not match the manifest".into(),
                            });
                        }
                        block.charge(host_admission)
                    })
                    .map(|block| DiskResult::Read(CompletedHostBlock::new(block)))
                    .map_err(Arc::new);
            drop(transfer);
            result
        }
        #[cfg(test)]
        DiskTask::PauseWrite {
            block,
            started,
            release,
            commit,
            staged,
        } => {
            let _ = started.send(());
            let _ = release.recv();
            drop(block);
            commit.complete(Ok(staged))
        }
    };
    Ok(result)
}

pub(super) fn disk_worker_error(error: CacheIoWorkerError) -> CacheResidencyError {
    match error {
        CacheIoWorkerError::Poisoned => CacheResidencyError::ManagerPoisoned,
        CacheIoWorkerError::OperationFailed(message) => CacheResidencyError::Runtime(message),
        CacheIoWorkerError::Cancelled { generation } => {
            CacheResidencyError::DiskOperationCancelled { generation }
        }
        CacheIoWorkerError::Spawn {
            thread_name,
            source,
        } => CacheResidencyError::Io {
            action: "start live cache disk worker",
            path: PathBuf::from(thread_name),
            source,
        },
        CacheIoWorkerError::Execution(error) => error.into(),
    }
}
