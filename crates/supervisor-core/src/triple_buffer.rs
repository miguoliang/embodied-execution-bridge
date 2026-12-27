//! Wait-free 3-slot triple buffer with Drop-Oldest semantics (SPSC).
//!
//! Ownership protocol: at every instant {write_idx, shared_idx, read_idx} is a
//! permutation of {0, 1, 2}. The producer exclusively owns its write slot, the
//! consumer exclusively owns its read slot, and `shared_state` mediates swaps.
//!
//! `shared_state` layout: bits [0..2] = shared slot index, bit [2] = DIRTY,
//! bits [3..64] = publish generation.
//!
//! `T: Copy` so slots need no drop glue and reads are plain copies.

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

const INDEX_MASK: u64 = 0b11;
const DIRTY_BIT: u64 = 0b100;

struct Inner<T: Copy> {
    slots: [UnsafeCell<T>; 3],
    /// Initial: shared slot = 0, clean.
    shared_state: AtomicU64,
    dropped_chunks_total: AtomicU64,
    published_total: AtomicU64,
    consumed_total: AtomicU64,
}

// SAFETY: each slot is only accessed by the thread that currently owns its
// index; ownership moves only through AcqRel swaps on `shared_state`, which
// establish happens-before between the producer's write and the consumer's read.
unsafe impl<T: Copy + Send> Send for Inner<T> {}
unsafe impl<T: Copy + Send> Sync for Inner<T> {}

/// Producer handle (single producer only).
pub struct Producer<T: Copy> {
    inner: Arc<Inner<T>>,
    write_idx: usize,
    gen: u64,
}

/// Consumer handle (single consumer only).
pub struct Consumer<T: Copy> {
    inner: Arc<Inner<T>>,
    read_idx: usize,
}

// Handles are moved to threads, not shared.
unsafe impl<T: Copy + Send> Send for Producer<T> {}
unsafe impl<T: Copy + Send> Send for Consumer<T> {}

/// Create a triple buffer, returning (producer, consumer).
pub fn triple_buffer<T: Copy + Default>() -> (Producer<T>, Consumer<T>) {
    let inner = Arc::new(Inner {
        slots: [
            UnsafeCell::new(T::default()),
            UnsafeCell::new(T::default()),
            UnsafeCell::new(T::default()),
        ],
        shared_state: AtomicU64::new(0),
        dropped_chunks_total: AtomicU64::new(0),
        published_total: AtomicU64::new(0),
        consumed_total: AtomicU64::new(0),
    });
    (
        Producer { inner: inner.clone(), write_idx: 1, gen: 0 },
        Consumer { inner, read_idx: 2 },
    )
}

impl<T: Copy> Producer<T> {
    /// Publish a value. Wait-free. If the previously published value was never
    /// consumed, it is dropped (Drop-Oldest) and `dropped_chunks_total` grows.
    /// Returns true if a previous unread value was overwritten.
    pub fn publish(&mut self, value: T) -> bool {
        // SAFETY: producer exclusively owns write_idx.
        unsafe {
            *self.inner.slots[self.write_idx].get() = value;
        }
        self.gen = self.gen.wrapping_add(1);
        let new_state = (self.write_idx as u64) | DIRTY_BIT | (self.gen << 3);
        let prev = self.inner.shared_state.swap(new_state, Ordering::AcqRel);
        self.inner.published_total.fetch_add(1, Ordering::Relaxed);
        let dropped = prev & DIRTY_BIT != 0;
        if dropped {
            self.inner.dropped_chunks_total.fetch_add(1, Ordering::Relaxed);
        }
        self.write_idx = (prev & INDEX_MASK) as usize;
        dropped
    }

    pub fn dropped_chunks_total(&self) -> u64 {
        self.inner.dropped_chunks_total.load(Ordering::Relaxed)
    }
}

impl<T: Copy> Consumer<T> {
    /// Try to take the newest published value. Wait-free. Returns None if no
    /// fresh value is available (no RMW performed in that case).
    pub fn try_consume(&mut self) -> Option<T> {
        let s = self.inner.shared_state.load(Ordering::Relaxed);
        if s & DIRTY_BIT == 0 {
            return None;
        }
        // Hand our current read slot to shared, clean.
        let prev = self
            .inner
            .shared_state
            .swap(self.read_idx as u64, Ordering::AcqRel);
        // prev must be dirty: only the consumer clears DIRTY.
        debug_assert!(prev & DIRTY_BIT != 0);
        self.read_idx = (prev & INDEX_MASK) as usize;
        self.inner.consumed_total.fetch_add(1, Ordering::Relaxed);
        // SAFETY: consumer exclusively owns read_idx after the swap, and the
        // producer's write to that slot happens-before this read.
        let v = unsafe { *self.inner.slots[self.read_idx].get() };
        Some(v)
    }

    pub fn dropped_chunks_total(&self) -> u64 {
        self.inner.dropped_chunks_total.load(Ordering::Relaxed)
    }

    pub fn published_total(&self) -> u64 {
        self.inner.published_total.load(Ordering::Relaxed)
    }

    pub fn consumed_total(&self) -> u64 {
        self.inner.consumed_total.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ActionChunk;

    #[test]
    fn single_thread_drop_oldest() {
        let (mut p, mut c) = triple_buffer::<u64>();
        assert_eq!(c.try_consume(), None);
        p.publish(1);
        p.publish(2);
        p.publish(3);
        assert_eq!(p.dropped_chunks_total(), 2);
        assert_eq!(c.try_consume(), Some(3));
        assert_eq!(c.try_consume(), None);
        p.publish(4);
        assert_eq!(c.try_consume(), Some(4));
        assert_eq!(c.dropped_chunks_total(), 2);
    }

    #[test]
    fn alternating() {
        let (mut p, mut c) = triple_buffer::<u64>();
        for i in 1..1000u64 {
            p.publish(i);
            assert_eq!(c.try_consume(), Some(i));
        }
        assert_eq!(c.dropped_chunks_total(), 0);
    }

    /// Payload whose every word is derived from seq, so any torn read is detected.
    #[derive(Clone, Copy)]
    struct Frame {
        seq: u64,
        words: [u64; 64],
        checksum: u64,
    }
    impl Default for Frame {
        fn default() -> Self {
            Frame { seq: 0, words: [0; 64], checksum: 0 }
        }
    }
    fn mix(seq: u64, i: u64) -> u64 {
        let mut x = seq.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ i.wrapping_mul(0xD1B5_4A32_D192_ED03);
        x ^= x >> 29;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^ (x >> 32)
    }
    fn make(seq: u64) -> Frame {
        let mut f = Frame { seq, words: [0; 64], checksum: 0 };
        let mut ck = seq;
        for i in 0..64 {
            f.words[i] = mix(seq, i as u64);
            ck = ck.rotate_left(7) ^ f.words[i];
        }
        f.checksum = ck;
        f
    }
    fn check(f: &Frame) -> bool {
        let mut ck = f.seq;
        for i in 0..64 {
            if f.words[i] != mix(f.seq, i as u64) {
                return false;
            }
            ck = ck.rotate_left(7) ^ f.words[i];
        }
        ck == f.checksum
    }

    #[test]
    fn concurrent_million_transfers_no_torn_reads() {
        const N: u64 = 1_000_000;
        let (mut p, mut c) = triple_buffer::<Frame>();
        let prod = std::thread::spawn(move || {
            for seq in 1..=N {
                p.publish(make(seq));
            }
        });
        let mut consumed = 0u64;
        let mut torn = 0u64;
        let mut non_monotonic = 0u64;
        let mut last = 0u64;
        let mut done_seen_idle = 0u64;
        loop {
            match c.try_consume() {
                Some(f) => {
                    consumed += 1;
                    if !check(&f) {
                        torn += 1;
                    }
                    if f.seq <= last {
                        non_monotonic += 1;
                    }
                    last = f.seq;
                    if f.seq == N {
                        break;
                    }
                }
                None => {
                    if prod.is_finished() {
                        // producer finished; drain once more then stop if nothing new
                        done_seen_idle += 1;
                        if done_seen_idle > 2 {
                            if let Some(f) = c.try_consume() {
                                consumed += 1;
                                if !check(&f) {
                                    torn += 1;
                                }
                                if f.seq <= last {
                                    non_monotonic += 1;
                                }
                                last = f.seq;
                            }
                            break;
                        }
                    }
                    std::hint::spin_loop();
                }
            }
        }
        prod.join().unwrap();
        let dropped = c.dropped_chunks_total();
        println!(
            "triple buffer: published={} consumed={} dropped={} last_seq={} torn={} non_monotonic={}",
            N, consumed, dropped, last, torn, non_monotonic
        );
        assert_eq!(torn, 0, "torn reads detected");
        assert_eq!(non_monotonic, 0);
        assert_eq!(consumed + dropped, N, "conservation: consumed + dropped == published");
        assert!(consumed > 0);
    }

    #[test]
    fn concurrent_action_chunk_payload() {
        const N: u64 = 200_000;
        let (mut p, mut c) = triple_buffer::<ActionChunk>();
        let prod = std::thread::spawn(move || {
            for seq in 1..=N {
                let mut ch = ActionChunk::default();
                ch.sequence = seq;
                let v = f64::from_bits(mix(seq, 999));
                for h in 0..crate::types::MAX_HORIZON {
                    for d in 0..crate::types::MAX_DOF {
                        ch.q_des[h][d] = v;
                        ch.qd_des[h][d] = -v;
                    }
                }
                ch.kp[0] = v;
                p.publish(ch);
                if seq % 3 == 0 {
                    std::thread::yield_now();
                }
            }
        });
        let mut consumed = 0u64;
        let mut torn = 0u64;
        let mut last = 0u64;
        let mut idle_after_done = 0;
        loop {
            if let Some(ch) = c.try_consume() {
                consumed += 1;
                let v = f64::from_bits(mix(ch.sequence, 999));
                let ok = ch.sequence > last
                    && ch.kp[0].to_bits() == v.to_bits()
                    && ch.q_des.iter().all(|r| r.iter().all(|x| x.to_bits() == v.to_bits()))
                    && ch.qd_des.iter().all(|r| r.iter().all(|x| x.to_bits() == (-v).to_bits()));
                if !ok {
                    torn += 1;
                }
                last = ch.sequence;
                if ch.sequence == N {
                    break;
                }
            } else if prod.is_finished() {
                idle_after_done += 1;
                if idle_after_done > 1000 {
                    break;
                }
            }
        }
        prod.join().unwrap();
        while let Some(ch) = c.try_consume() {
            consumed += 1;
            last = ch.sequence;
        }
        let dropped = c.dropped_chunks_total();
        println!("action chunk tb: consumed={} dropped={} last={}", consumed, dropped, last);
        assert_eq!(torn, 0);
        assert_eq!(consumed + dropped, N);
    }
}
