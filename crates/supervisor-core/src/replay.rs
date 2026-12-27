//! Offline deterministic replay of a black-box event timeline on a fresh Supervisor.

use crate::blackbox::{decode_record, hash_outputs, BlackBox, Reader};
use crate::sha256;
use crate::supervisor::Supervisor;
use crate::types::SupervisorConfig;

#[derive(Clone, Debug)]
pub struct ReplayReport {
    pub records: u64,
    pub live_output_hash: [u8; 32],
    pub replay_output_hash: [u8; 32],
    pub bit_exact: bool,
    pub mismatches: u64,
}

/// Replay `bytes` (a black-box recording) through a fresh supervisor built from
/// `cfg` and compare output streams bit-exactly (SHA-256 + per-record equality).
pub fn replay_and_verify(cfg: SupervisorConfig, bytes: &[u8]) -> ReplayReport {
    let mut sup = Supervisor::with_blackbox(cfg, bytes.len() + 4096, true);
    let mut r = Reader::new(bytes);
    let mut records = 0u64;
    let mut mismatches = 0u64;
    while r.pos < r.b.len() {
        match decode_record(&mut r) {
            Some(rec) => {
                let out = sup.step_event(&rec.obs, rec.now_ns, rec.chunk.as_ref(), rec.recovery);
                if !command_bits_equal(&out, &rec.output) {
                    mismatches += 1;
                }
                records += 1;
            }
            None => {
                mismatches += 1;
                break;
            }
        }
    }
    let live = hash_outputs(bytes);
    let rep = sup.blackbox.output_hash();
    ReplayReport {
        records,
        live_output_hash: live,
        replay_output_hash: rep,
        bit_exact: live == rep && mismatches == 0 && records > 0,
        mismatches,
    }
}

fn command_bits_equal(a: &crate::types::ControlCommand, b: &crate::types::ControlCommand) -> bool {
    let mut va = Vec::new();
    let mut vb = Vec::new();
    crate::blackbox::encode_command(a, &mut va);
    crate::blackbox::encode_command(b, &mut vb);
    va == vb
}

pub fn hash_hex(h: &[u8; 32]) -> String {
    sha256::hex(h)
}

#[allow(dead_code)]
fn _unused(_: &BlackBox) {}
