//! Deterministic ID generation with zero OS entropy.

use std::sync::{Arc, Mutex};

use super::rng::SimRng;

/// Identifier generator injected into stateful components to replace `Uuid::new_v4()`.
pub trait IdGen: Send + Sync {
    fn next_uuid_bytes(&self) -> [u8; 16];

    fn next_uuid_string(&self) -> String {
        format_uuid(self.next_uuid_bytes())
    }

    fn next_u64(&self) -> u64 {
        let b = self.next_uuid_bytes();
        u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
    }
}

impl<G: IdGen + ?Sized> IdGen for Arc<G> {
    fn next_uuid_bytes(&self) -> [u8; 16] {
        (**self).next_uuid_bytes()
    }

    fn next_uuid_string(&self) -> String {
        (**self).next_uuid_string()
    }

    fn next_u64(&self) -> u64 {
        (**self).next_u64()
    }
}

/// Format 16 bytes as canonical lowercase hyphenated RFC-4122 UUID string.
pub fn format_uuid(bytes: [u8; 16]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 36];
    let mut pos = 0usize;
    for (idx, &byte) in bytes.iter().enumerate() {
        if matches!(idx, 4 | 6 | 8 | 10) {
            out[pos] = b'-';
            pos += 1;
        }
        out[pos] = HEX[(byte >> 4) as usize];
        out[pos + 1] = HEX[(byte & 0x0f) as usize];
        pos += 2;
    }
    String::from_utf8(out.to_vec()).expect("hex ASCII is valid UTF-8")
}

/// Deterministic RFC-4122 UUIDv4 generator driven solely by [`SimRng`].
#[derive(Debug, Clone)]
pub struct SimIdGen {
    rng: Arc<Mutex<SimRng>>,
}

impl SimIdGen {
    pub fn from_seed(seed: u64) -> Self {
        Self::from_rng(SimRng::from_seed(seed).fork("basilica-dst-idgen"))
    }

    pub fn from_rng(rng: SimRng) -> Self {
        Self {
            rng: Arc::new(Mutex::new(rng)),
        }
    }
}

impl IdGen for SimIdGen {
    fn next_uuid_bytes(&self) -> [u8; 16] {
        let mut bytes = [0u8; 16];
        {
            let mut guard = self.rng.lock().expect("SimIdGen mutex poisoned");
            guard.fill_bytes(&mut bytes);
        }
        bytes[6] = (bytes[6] & 0x0f) | 0x40;
        bytes[8] = (bytes[8] & 0x3f) | 0x80;
        bytes
    }

    fn next_u64(&self) -> u64 {
        let mut guard = self.rng.lock().expect("SimIdGen mutex poisoned");
        guard.next_u64()
    }
}
