//! Adapters: Postgres, S3, local disk, in-memory stores, configuration.

pub mod config;
pub mod local_storage;
pub mod memory;
pub mod postgres;
pub mod storage;
pub mod system;
