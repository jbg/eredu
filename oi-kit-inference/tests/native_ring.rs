#![cfg(unix)]

#[path = "support/inkling2_dspark.rs"]
mod inkling2_dspark_case;
#[path = "native_ring/inkling2_mini.rs"]
mod inkling2_mini;
#[path = "support/inkling2_vision.rs"]
mod inkling2_vision_case;
#[path = "native_ring/partition.rs"]
mod partition;
#[path = "native_ring/realtime.rs"]
mod realtime;
#[path = "native_ring/row_parallel.rs"]
mod row_parallel;
#[path = "native_ring/workers.rs"]
mod workers;
