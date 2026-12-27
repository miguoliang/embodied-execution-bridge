//! Chunk validation. Order (spec §4):
//! 1. structural invariants, 2. temporal & monotonic checks.
//! Continuity / rejoin checks live in the supervisor; `last_accepted_seq` is
//! advanced only on commit.

use crate::types::*;

#[inline]
fn finite_slice(s: &[f64]) -> bool {
    s.iter().all(|x| x.is_finite())
}

/// Structural invariants only.
pub fn check_structural(c: &ActionChunk, active_dof: u8) -> Result<(), RejectReason> {
    if c.horizon < 1 || (c.horizon as usize) > MAX_HORIZON {
        return Err(RejectReason::BadHorizon);
    }
    if c.dt_ns == 0 {
        return Err(RejectReason::BadDt);
    }
    if c.dof != active_dof || c.dof == 0 || (c.dof as usize) > MAX_DOF {
        return Err(RejectReason::DofMismatch);
    }
    if c.valid_until_ns < c.valid_from_ns {
        return Err(RejectReason::BadValidityWindow);
    }
    // horizon span must not overflow
    match c.dt_ns.checked_mul(c.horizon as u64) {
        Some(span) => {
            if c.execute_at_ns.checked_add(span).is_none() {
                return Err(RejectReason::TimestampOverflow);
            }
        }
        None => return Err(RejectReason::TimestampOverflow),
    }
    let h = c.horizon as usize;
    let d = c.dof as usize;
    for k in 0..h {
        if !finite_slice(&c.q_des[k][..d]) || !finite_slice(&c.qd_des[k][..d]) || !finite_slice(&c.tau_ff[k][..d]) {
            return Err(RejectReason::NonFinite);
        }
    }
    if c.has_gains && (!finite_slice(&c.kp[..d]) || !finite_slice(&c.kd[..d])) {
        return Err(RejectReason::NonFinite);
    }
    Ok(())
}

/// Temporal & monotonic checks.
pub fn check_temporal(c: &ActionChunk, now_ns: u64, last_accepted_seq: u64, has_accepted: bool, state_version: u64) -> Result<(), RejectReason> {
    if c.state_version != state_version {
        return Err(RejectReason::StateVersionMismatch);
    }
    if has_accepted && c.sequence <= last_accepted_seq {
        return Err(RejectReason::StaleSequence);
    }
    if c.obs_timestamp_ns > c.generated_at_ns {
        return Err(RejectReason::TimestampOrder);
    }
    if now_ns > c.valid_until_ns {
        return Err(RejectReason::Expired);
    }
    if now_ns < c.valid_from_ns {
        return Err(RejectReason::NotYetValid);
    }
    Ok(())
}

/// Chunk internal limits: positions within hard joint limits, |qd| within v_max,
/// finite-difference acceleration within a_max (with 10% tolerance).
pub fn check_chunk_limits(c: &ActionChunk, cfg: &SupervisorConfig) -> Result<(), RejectReason> {
    let h = c.horizon as usize;
    let d = c.dof as usize;
    let dt = c.dt_ns as f64 * 1e-9;
    for k in 0..h {
        for j in 0..d {
            let q = c.q_des[k][j];
            if q < cfg.q_min[j] || q > cfg.q_max[j] {
                return Err(RejectReason::ChunkLimitViolation);
            }
            if c.qd_des[k][j].abs() > cfg.v_max[j] * 1.001 {
                return Err(RejectReason::ChunkLimitViolation);
            }
            if k > 0 {
                let a = (c.qd_des[k][j] - c.qd_des[k - 1][j]) / dt;
                if a.abs() > cfg.a_max[j] * 1.10 {
                    return Err(RejectReason::ChunkLimitViolation);
                }
            }
        }
    }
    Ok(())
}

/// Sample a chunk at time `t_ns` with linear interpolation. Holds the last
/// step after the horizon end. `q`, `qd`, `tau` outputs.
pub fn sample_chunk(c: &ActionChunk, t_ns: u64, q: &mut [f64; MAX_DOF], qd: &mut [f64; MAX_DOF], tau: &mut [f64; MAX_DOF]) {
    let h = c.horizon as usize;
    let d = c.dof as usize;
    let t0 = c.execute_at_ns;
    let (k, frac) = if t_ns <= t0 || h == 1 {
        (0usize, 0.0f64)
    } else {
        let rel = t_ns - t0;
        let k = (rel / c.dt_ns) as usize;
        if k >= h - 1 {
            (h - 1, 0.0)
        } else {
            let f = (rel % c.dt_ns) as f64 / c.dt_ns as f64;
            (k, f)
        }
    };
    let k1 = if frac > 0.0 { k + 1 } else { k };
    for j in 0..d {
        q[j] = c.q_des[k][j] + frac * (c.q_des[k1][j] - c.q_des[k][j]);
        qd[j] = c.qd_des[k][j] + frac * (c.qd_des[k1][j] - c.qd_des[k][j]);
        tau[j] = c.tau_ff[k][j] + frac * (c.tau_ff[k1][j] - c.tau_ff[k][j]);
    }
}

/// Time at which the chunk's horizon ends.
pub fn chunk_end_ns(c: &ActionChunk) -> u64 {
    let span = c.dt_ns.saturating_mul(c.horizon as u64);
    let end = c.execute_at_ns.saturating_add(span);
    end.min(c.valid_until_ns)
}
