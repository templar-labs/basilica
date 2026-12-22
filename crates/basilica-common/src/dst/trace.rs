//! Deterministic event trace log with FNV-1a and SHA-256 digests and compact failure dumps.

use std::collections::VecDeque;
use std::fmt::Write as _;

const DEFAULT_MAX_RETAINED_EVENTS: usize = 256;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceEvent {
    pub step: u64,
    pub time_ms: u64,
    pub tag: String,
    pub detail: String,
}

#[derive(Debug, Clone)]
struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buffer_len: usize,
    total_bits: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    fn new() -> Self {
        Self {
            state: [
                0x6a09_e667,
                0xbb67_ae85,
                0x3c6e_f372,
                0xa54f_f53a,
                0x510e_527f,
                0x9b05_688c,
                0x1f83_d9ab,
                0x5be0_cd19,
            ],
            buffer: [0u8; 64],
            buffer_len: 0,
            total_bits: 0,
        }
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, chunk) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*chunk);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for (&k_i, &w_i) in Self::K.iter().zip(w.iter()) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k_i)
                .wrapping_add(w_i);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        if self.buffer_len > 0 {
            let take = (64 - self.buffer_len).min(data.len());
            self.buffer[self.buffer_len..self.buffer_len + take].copy_from_slice(&data[..take]);
            self.buffer_len += take;
            data = &data[take..];
            if self.buffer_len == 64 {
                let block = self.buffer;
                Self::compress(&mut self.state, &block);
                self.buffer_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            Self::compress(&mut self.state, &block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buffer[..data.len()].copy_from_slice(data);
            self.buffer_len = data.len();
        }
    }

    fn finalize_hex(&self) -> String {
        let mut clone = self.clone();
        let bit_len = clone.total_bits;
        clone.buffer[clone.buffer_len] = 0x80;
        clone.buffer_len += 1;
        if clone.buffer_len > 56 {
            clone.buffer[clone.buffer_len..64].fill(0);
            let block = clone.buffer;
            Self::compress(&mut clone.state, &block);
            clone.buffer.fill(0);
            clone.buffer_len = 0;
        } else {
            clone.buffer[clone.buffer_len..56].fill(0);
        }
        clone.buffer[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = clone.buffer;
        Self::compress(&mut clone.state, &block);

        let mut out = String::with_capacity(64);
        for word in clone.state {
            let _ = write!(out, "{word:08x}");
        }
        out
    }
}

#[derive(Debug, Clone)]
pub struct TraceLog {
    step_counter: u64,
    max_retained: usize,
    events: VecDeque<TraceEvent>,
    fnv1a: u64,
    sha256: Sha256,
}

impl Default for TraceLog {
    fn default() -> Self {
        Self::new()
    }
}

impl TraceLog {
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_MAX_RETAINED_EVENTS)
    }

    pub fn with_capacity(max_retained: usize) -> Self {
        Self {
            step_counter: 0,
            max_retained: max_retained.max(1),
            events: VecDeque::with_capacity(max_retained.min(1024)),
            fnv1a: 0xcbf2_9ce4_8422_2325,
            sha256: Sha256::new(),
        }
    }

    fn feed_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.fnv1a ^= u64::from(b);
            self.fnv1a = self.fnv1a.wrapping_mul(0x0000_0100_0000_01b3);
        }
        self.sha256.update(bytes);
    }

    pub fn record(&mut self, time_ms: u64, tag: impl Into<String>, detail: impl Into<String>) {
        let step = self.step_counter;
        self.step_counter += 1;
        let tag = tag.into();
        let detail = detail.into();

        self.feed_bytes(&step.to_le_bytes());
        self.feed_bytes(&time_ms.to_le_bytes());
        self.feed_bytes(&(tag.len() as u64).to_le_bytes());
        self.feed_bytes(tag.as_bytes());
        self.feed_bytes(&(detail.len() as u64).to_le_bytes());
        self.feed_bytes(detail.as_bytes());

        if self.events.len() == self.max_retained {
            self.events.pop_front();
        }
        self.events.push_back(TraceEvent {
            step,
            time_ms,
            tag,
            detail,
        });
    }

    pub fn event_count(&self) -> u64 {
        self.step_counter
    }

    pub fn recent_events(&self) -> &VecDeque<TraceEvent> {
        &self.events
    }

    pub fn fnv1a_hash(&self) -> u64 {
        self.fnv1a
    }

    pub fn trace_hash(&self) -> String {
        self.sha256.finalize_hex()
    }

    pub fn format_failure_dump(&self, suite: &str, seed: u64, max_tail: usize) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "=== DST FAILURE DUMP ===");
        let _ = writeln!(out, "suite:       {suite}");
        let _ = writeln!(out, "seed:        {seed}");
        let _ = writeln!(out, "events:      {}", self.step_counter);
        let _ = writeln!(out, "trace_hash:  {}", self.trace_hash());
        let _ = writeln!(out, "fnv1a_hash:  {:016x}", self.fnv1a_hash());
        let _ = writeln!(out, "replay:      BASILICA_DST_SEED={seed}");
        let count = max_tail.min(self.events.len());
        if count > 0 {
            let skip = self.events.len() - count;
            let _ = writeln!(out, "last {count} event(s):");
            for ev in self.events.iter().skip(skip) {
                let _ = writeln!(
                    out,
                    "  [step={:04} t={}ms] {}: {}",
                    ev.step, ev.time_ms, ev.tag, ev.detail
                );
            }
        }
        out
    }
}
