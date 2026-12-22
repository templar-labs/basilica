//! Deterministic ChaCha8 + SplitMix64 PRNG with zero third-party dependencies.
//!
//! Mirrors `basilica_dst::rng` while keeping `public/` 100% self-contained.

use std::ops::Range;

#[inline]
pub(crate) fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn quarter_round(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    s[a] = s[a].wrapping_add(s[b]);
    s[d] ^= s[a];
    s[d] = s[d].rotate_left(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] ^= s[c];
    s[b] = s[b].rotate_left(12);
    s[a] = s[a].wrapping_add(s[b]);
    s[d] ^= s[a];
    s[d] = s[d].rotate_left(8);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] ^= s[c];
    s[b] = s[b].rotate_left(7);
}

/// Deterministic ChaCha8 PRNG seeded via SplitMix64.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimRng {
    seed: u64,
    key: [u32; 8],
    nonce: [u32; 2],
    block_counter: u64,
    buffer: [u32; 16],
    word_idx: usize,
}

impl SimRng {
    /// Construct a deterministic PRNG from a 64-bit seed.
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = seed;
        let mut key = [0u32; 8];
        for chunk in key.as_chunks_mut::<2>().0 {
            let v = splitmix64(&mut sm);
            chunk[0] = v as u32;
            chunk[1] = (v >> 32) as u32;
        }
        let n = splitmix64(&mut sm);
        let nonce = [n as u32, (n >> 32) as u32];
        Self {
            seed,
            key,
            nonce,
            block_counter: 0,
            buffer: [0u32; 16],
            word_idx: 16,
        }
    }

    /// Return the root 64-bit seed used to initialize this stream.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    fn refill(&mut self) {
        const CONSTANTS: [u32; 4] = [0x6170_7865, 0x3320_646e, 0x7962_2d32, 0x6b20_6574];
        let ctr_lo = self.block_counter as u32;
        let ctr_hi = (self.block_counter >> 32) as u32;
        let init: [u32; 16] = [
            CONSTANTS[0],
            CONSTANTS[1],
            CONSTANTS[2],
            CONSTANTS[3],
            self.key[0],
            self.key[1],
            self.key[2],
            self.key[3],
            self.key[4],
            self.key[5],
            self.key[6],
            self.key[7],
            ctr_lo,
            ctr_hi,
            self.nonce[0],
            self.nonce[1],
        ];
        let mut state = init;
        for _ in 0..4 {
            quarter_round(&mut state, 0, 4, 8, 12);
            quarter_round(&mut state, 1, 5, 9, 13);
            quarter_round(&mut state, 2, 6, 10, 14);
            quarter_round(&mut state, 3, 7, 11, 15);
            quarter_round(&mut state, 0, 5, 10, 15);
            quarter_round(&mut state, 1, 6, 11, 12);
            quarter_round(&mut state, 2, 7, 8, 13);
            quarter_round(&mut state, 3, 4, 9, 14);
        }
        for i in 0..16 {
            self.buffer[i] = state[i].wrapping_add(init[i]);
        }
        self.block_counter = self.block_counter.wrapping_add(1);
        self.word_idx = 0;
    }

    /// Generate the next deterministic `u32`.
    pub fn next_u32(&mut self) -> u32 {
        if self.word_idx >= 16 {
            self.refill();
        }
        let val = self.buffer[self.word_idx];
        self.word_idx += 1;
        val
    }

    /// Generate the next deterministic `u64`.
    pub fn next_u64(&mut self) -> u64 {
        let lo = u64::from(self.next_u32());
        let hi = u64::from(self.next_u32());
        lo | (hi << 32)
    }

    /// Fill `dest` with deterministic bytes in little-endian word order.
    pub fn fill_bytes(&mut self, dest: &mut [u8]) {
        let (chunks, rem) = dest.as_chunks_mut::<8>();
        for chunk in chunks {
            *chunk = self.next_u64().to_le_bytes();
        }
        if !rem.is_empty() {
            let bytes = self.next_u64().to_le_bytes();
            rem.copy_from_slice(&bytes[..rem.len()]);
        }
    }

    /// Generate a uniformly distributed `u64` in `range` using rejection sampling.
    pub fn gen_range(&mut self, range: Range<u64>) -> u64 {
        assert!(
            !range.is_empty(),
            "SimRng::gen_range requires a non-empty range, got {range:?}"
        );
        let span = range.end - range.start;
        if span == 1 {
            return range.start;
        }
        let threshold = u64::MAX - (u64::MAX % span);
        loop {
            let candidate = self.next_u64();
            if candidate < threshold {
                return range.start + (candidate % span);
            }
        }
    }

    /// Generate a uniformly distributed `usize` in `range`.
    pub fn gen_range_usize(&mut self, range: Range<usize>) -> usize {
        assert!(
            !range.is_empty(),
            "SimRng::gen_range_usize requires a non-empty range, got {range:?}"
        );
        let start = u64::try_from(range.start).expect("usize fits in u64");
        let end = u64::try_from(range.end).expect("usize fits in u64");
        usize::try_from(self.gen_range(start..end)).expect("range result fits in usize")
    }

    /// Return `true` with probability `p` in `[0.0, 1.0]`.
    pub fn gen_bool(&mut self, p: f64) -> bool {
        assert!(
            (0.0..=1.0).contains(&p),
            "SimRng::gen_bool probability must be in 0.0..=1.0, got {p}"
        );
        if p == 0.0 {
            return false;
        }
        if p == 1.0 {
            return true;
        }
        let unit = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        unit < p
    }

    /// Return `true` with probability `permille / 1000`.
    pub fn chance_permille(&mut self, permille: u16) -> bool {
        if permille == 0 {
            return false;
        }
        if permille >= 1000 {
            return true;
        }
        self.gen_range(0..1000) < u64::from(permille)
    }

    /// Choose a random element from a slice, or `None` if empty.
    pub fn choose<'a, T>(&mut self, slice: &'a [T]) -> Option<&'a T> {
        if slice.is_empty() {
            return None;
        }
        let idx = self.gen_range_usize(0..slice.len());
        Some(&slice[idx])
    }

    /// Choose a mutable random element from a slice, or `None` if empty.
    pub fn choose_mut<'a, T>(&mut self, slice: &'a mut [T]) -> Option<&'a mut T> {
        if slice.is_empty() {
            return None;
        }
        let idx = self.gen_range_usize(0..slice.len());
        Some(&mut slice[idx])
    }

    /// Deterministically shuffle `slice` in place using Fisher-Yates.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        let len = slice.len();
        if len <= 1 {
            return;
        }
        for i in (1..len).rev() {
            let j = self.gen_range_usize(0..(i + 1));
            slice.swap(i, j);
        }
    }

    /// Derive a domain-separated child RNG from this stream's current state and `label`.
    pub fn fork(&self, label: &str) -> Self {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix_u64 = |acc: &mut u64, v: u64| {
            for b in v.to_le_bytes() {
                *acc ^= u64::from(b);
                *acc = acc.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        mix_u64(&mut h, self.seed);
        mix_u64(&mut h, self.block_counter);
        mix_u64(&mut h, self.word_idx as u64);
        mix_u64(&mut h, label.len() as u64);
        for &b in label.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let child_seed = splitmix64(&mut h);
        Self::from_seed(child_seed)
    }
}
