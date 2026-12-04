//! Teardown authority held by the execution owner, independently of live cache handles.

use super::*;

struct CacheThreads {
    stop: Box<dyn FnOnce() + Send>,
    disk: JoinHandle<()>,
    demotion: JoinHandle<()>,
}

type Threads = Mutex<Option<Vec<CacheThreads>>>;

/// Joins live-cache disk and host-demotion workers before their execution context retires.
/// Managers, forks and snapshots hold only a registration against this owner.
#[derive(Default)]
pub struct CacheExecutionContext {
    threads: std::sync::OnceLock<Arc<Threads>>,
}

impl std::fmt::Debug for CacheExecutionContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CacheExecutionContext")
            .finish_non_exhaustive()
    }
}

impl CacheExecutionContext {
    /// Opens a standalone catalog whose workers are fenced by this context.
    pub fn open<M: LiveCacheBackend>(
        &self,
        mut options: PagedCacheOptions,
    ) -> Result<CacheResidencyManager<M>, CacheResidencyError> {
        options.bind_workers(self);
        CacheResidencyManager::new(options)
    }

    pub(crate) fn registration(&self) -> CacheWorkerRegistration {
        CacheWorkerRegistration(Arc::downgrade(
            self.threads
                .get_or_init(|| Arc::new(Mutex::new(Some(Vec::new())))),
        ))
    }
}

impl Drop for CacheExecutionContext {
    fn drop(&mut self) {
        let Some(threads) = self.threads.get() else {
            return;
        };
        let workers = threads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .unwrap_or_default();
        let mut handles = Vec::with_capacity(workers.len());
        for worker in workers {
            (worker.stop)();
            handles.push((worker.disk, worker.demotion));
        }
        for (disk, demotion) in handles {
            let _ = disk.join();
            let _ = demotion.join();
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct CacheWorkerRegistration(Weak<Threads>);

impl CacheWorkerRegistration {
    pub(super) fn start<M: LiveCacheBackend>(
        &self,
        capacity: usize,
    ) -> Result<(Arc<DiskWorker<M>>, Arc<HostDemotionWorker<M>>), CacheResidencyError> {
        // Serialize registration with context retirement, including partial startup.
        let threads = self
            .0
            .upgrade()
            .ok_or(CacheResidencyError::ExecutionContextClosed)?;
        let mut registry = threads.lock().unwrap_or_else(|e| e.into_inner());
        let registry = registry
            .as_mut()
            .ok_or(CacheResidencyError::ExecutionContextClosed)?;
        // Join even finished workers: their thread-local destructors can still be running.
        for pair in registry.extract_if(.., |pair| {
            pair.disk.is_finished() && pair.demotion.is_finished()
        }) {
            let _ = pair.disk.join();
            let _ = pair.demotion.join();
        }
        let mut disk = DiskWorker::new(capacity)?;
        let disk_thread = disk.inner.take_thread();
        let (demotion, demotion_thread) = match HostDemotionWorker::new() {
            Ok(worker) => worker,
            Err(error) => {
                drop(disk);
                let _ = disk_thread.join();
                return Err(error);
            }
        };
        let disk = Arc::new(disk);
        let demotion = Arc::new(demotion);
        let disk_stop = Arc::downgrade(&disk);
        let demotion_stop = Arc::downgrade(&demotion);
        registry.push(CacheThreads {
            disk: disk_thread,
            demotion: demotion_thread,
            stop: Box::new(move || {
                if let Some(worker) = demotion_stop.upgrade() {
                    worker.disconnect();
                }
                if let Some(worker) = disk_stop.upgrade() {
                    worker.inner.stop_for_teardown();
                }
            }),
        });
        Ok((disk, demotion))
    }
}
