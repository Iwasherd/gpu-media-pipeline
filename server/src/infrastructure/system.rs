//! The real clock, id generator and entropy source.

use chrono::{DateTime, Utc};
use rand::RngCore;
use uuid::Uuid;

use crate::application::ports::{Clock, Entropy, IdGen};

pub struct SystemClock;

impl Clock for SystemClock {
    fn now(&self) -> DateTime<Utc> {
        Utc::now()
    }
}

pub struct UuidGen;

impl IdGen for UuidGen {
    fn new_id(&self) -> Uuid {
        Uuid::new_v4()
    }
}

pub struct OsEntropy;

impl Entropy for OsEntropy {
    fn secret(&self) -> [u8; 32] {
        let mut bytes = [0u8; 32];
        rand::rng().fill_bytes(&mut bytes);
        bytes
    }

    fn seed(&self) -> u32 {
        rand::rng().next_u32()
    }
}
