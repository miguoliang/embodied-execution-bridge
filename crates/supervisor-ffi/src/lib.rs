//! C-ABI for the Deterministic Execution Supervisor.
//!
//! Threading contract: `supervisor_push_chunk` is the single-producer side;
//! `supervisor_step` is the single-consumer (RT) side. They may run on two
//! different threads concurrently (wait-free triple buffer). All other calls
//! on the same handle must not overlap with `supervisor_step`.
//!
//! All functions are panic-safe at the boundary only in the sense that the
//! core does not panic on valid pointers; null pointers return error codes.

use std::panic::{catch_unwind, AssertUnwindSafe};
use supervisor_core::triple_buffer::{triple_buffer, Producer};
use supervisor_core::*;

pub const SV_MAX_DOF: usize = MAX_DOF;
pub const SV_MAX_HORIZON: usize = MAX_HORIZON;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SvObservation {
    pub timestamp_ns: u64,
    pub state_version: u64,
    pub dof: u8,
    pub _pad: [u8; 7],
    pub q_meas: [f64; MAX_DOF],
    pub qd_meas: [f64; MAX_DOF],
    pub qdd_meas: [f64; MAX_DOF],
    pub tau_meas: [f64; MAX_DOF],
    pub gravity: [f64; MAX_DOF],
    pub contact_force: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SvActionChunk {
    pub obs_timestamp_ns: u64,
    pub generated_at_ns: u64,
    pub received_at_ns: u64,
    pub execute_at_ns: u64,
    pub state_version: u64,
    pub sequence: u64,
    pub valid_from_ns: u64,
    pub valid_until_ns: u64,
    pub dt_ns: u64,
    pub horizon: u16,
    pub dof: u8,
    pub has_gains: u8,
    pub _pad: [u8; 4],
    pub q_des: [[f64; MAX_DOF]; MAX_HORIZON],
    pub qd_des: [[f64; MAX_DOF]; MAX_HORIZON],
    pub tau_ff: [[f64; MAX_DOF]; MAX_HORIZON],
    pub kp: [f64; MAX_DOF],
    pub kd: [f64; MAX_DOF],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SvControlCommand {
    pub cycle: u64,
    pub now_ns: u64,
    pub mode: u8,
    pub state: u8,
    pub fault_reason: u8,
    pub last_reject: u8,
    pub _pad: [u8; 4],
    pub fault_generation: u64,
    pub replan_count: u32,
    pub _pad2: [u8; 4],
    pub q_cmd: [f64; MAX_DOF],
    pub qd_cmd: [f64; MAX_DOF],
    pub qdd_cmd: [f64; MAX_DOF],
    pub tau_cmd: [f64; MAX_DOF],
    pub kp: [f64; MAX_DOF],
    pub kd: [f64; MAX_DOF],
}

/// Configuration override block. `use_defaults != 0` starts from generic
/// defaults for (mode, dof); otherwise every field is taken from this struct.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SvConfig {
    pub mode: u8,
    pub dof: u8,
    pub use_defaults: u8,
    pub enable_collision_trip: u8,
    pub enable_rejoin_breaker: u8,
    pub _pad: [u8; 3],
    pub control_dt_ns: u64,
    pub q_min: [f64; MAX_DOF],
    pub q_max: [f64; MAX_DOF],
    pub soft_margin: f64,
    pub v_max: [f64; MAX_DOF],
    pub a_max: [f64; MAX_DOF],
    pub j_max: [f64; MAX_DOF],
    pub kp_min: [f64; MAX_DOF],
    pub kp_max: [f64; MAX_DOF],
    pub kd_min: [f64; MAX_DOF],
    pub kd_max: [f64; MAX_DOF],
    pub kp_default: [f64; MAX_DOF],
    pub kd_default: [f64; MAX_DOF],
    pub tau_max: [f64; MAX_DOF],
    pub dtau_max: [f64; MAX_DOF],
    pub dkp_max: f64,
    pub dkd_max: f64,
    pub power_max: f64,
    pub kd_safe: [f64; MAX_DOF],
    pub contact_trip: f64,
    pub residual_trip: f64,
    pub jump_pos: f64,
    pub rejoin_pos_tol: f64,
    pub rejoin_vel_tol: f64,
    pub handover_ns: u64,
    pub settle_ns: u64,
    pub clearance_ns: u64,
    pub max_degraded_ns: u64,
    pub recover_ns: u64,
    pub decay_tau_s: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct SvFeedback {
    pub cycle: u64,
    pub state: u8,
    pub fault_reason: u8,
    pub _pad: [u8; 6],
    pub fault_generation: u64,
    pub last_accepted_seq: u64,
    pub replan_count: u32,
    pub _pad2: [u8; 4],
    pub chunks_committed: u64,
    pub chunks_rejected: u64,
    pub dropped_chunks_total: u64,
    pub recovery_count: u64,
    pub first_recovery_cmd_jump: f64,
    pub filtered_contact_force: f64,
    pub filtered_residual: f64,
    pub blackbox_records: u64,
    pub blackbox_overflow: u8,
    pub _pad3: [u8; 7],
}

pub struct Handle {
    sup: Supervisor,
    producer: Producer<ActionChunk>,
    cfg: SupervisorConfig,
}

fn cfg_from_c(c: &SvConfig) -> Option<SupervisorConfig> {
    let mode = ControlMode::from_u8(c.mode)?;
    if c.dof == 0 || c.dof as usize > MAX_DOF {
        return None;
    }
    let mut cfg = SupervisorConfig::generic(mode, c.dof);
    cfg.enable_collision_trip = c.enable_collision_trip != 0;
    cfg.enable_rejoin_breaker = c.enable_rejoin_breaker != 0;
    if c.use_defaults == 0 {
        cfg.control_dt_ns = c.control_dt_ns;
        cfg.q_min = c.q_min;
        cfg.q_max = c.q_max;
        cfg.soft_margin = c.soft_margin;
        cfg.v_max = c.v_max;
        cfg.a_max = c.a_max;
        cfg.j_max = c.j_max;
        cfg.kp_min = c.kp_min;
        cfg.kp_max = c.kp_max;
        cfg.kd_min = c.kd_min;
        cfg.kd_max = c.kd_max;
        cfg.kp_default = c.kp_default;
        cfg.kd_default = c.kd_default;
        cfg.tau_max = c.tau_max;
        cfg.dtau_max = c.dtau_max;
        cfg.dkp_max = c.dkp_max;
        cfg.dkd_max = c.dkd_max;
        cfg.power_max = c.power_max;
        cfg.kd_safe = c.kd_safe;
        cfg.contact_trip = c.contact_trip;
        cfg.residual_trip = c.residual_trip;
        cfg.jump_pos = c.jump_pos;
        cfg.rejoin_pos_tol = c.rejoin_pos_tol;
        cfg.rejoin_vel_tol = c.rejoin_vel_tol;
        cfg.handover_ns = c.handover_ns;
        cfg.settle_ns = c.settle_ns;
        cfg.clearance_ns = c.clearance_ns;
        cfg.max_degraded_ns = c.max_degraded_ns;
        cfg.recover_ns = c.recover_ns;
        cfg.decay_tau_s = c.decay_tau_s;
    }
    Some(cfg)
}

fn obs_from_c(o: &SvObservation) -> Observation {
    Observation {
        timestamp_ns: o.timestamp_ns,
        state_version: o.state_version,
        dof: o.dof,
        q_meas: o.q_meas,
        qd_meas: o.qd_meas,
        qdd_meas: o.qdd_meas,
        tau_meas: o.tau_meas,
        gravity: o.gravity,
        contact_force: o.contact_force,
    }
}

fn chunk_from_c(c: &SvActionChunk) -> ActionChunk {
    ActionChunk {
        obs_timestamp_ns: c.obs_timestamp_ns,
        generated_at_ns: c.generated_at_ns,
        received_at_ns: c.received_at_ns,
        execute_at_ns: c.execute_at_ns,
        state_version: c.state_version,
        sequence: c.sequence,
        valid_from_ns: c.valid_from_ns,
        valid_until_ns: c.valid_until_ns,
        dt_ns: c.dt_ns,
        horizon: c.horizon,
        dof: c.dof,
        has_gains: c.has_gains != 0,
        q_des: c.q_des,
        qd_des: c.qd_des,
        tau_ff: c.tau_ff,
        kp: c.kp,
        kd: c.kd,
    }
}

fn cmd_to_c(c: &ControlCommand) -> SvControlCommand {
    SvControlCommand {
        cycle: c.cycle,
        now_ns: c.now_ns,
        mode: c.mode as u8,
        state: c.state as u8,
        fault_reason: c.fault_reason as u8,
        last_reject: c.last_reject as u8,
        _pad: [0; 4],
        fault_generation: c.fault_generation,
        replan_count: c.replan_count,
        _pad2: [0; 4],
        q_cmd: c.q_cmd,
        qd_cmd: c.qd_cmd,
        qdd_cmd: c.qdd_cmd,
        tau_cmd: c.tau_cmd,
        kp: c.kp,
        kd: c.kd,
    }
}

fn make_handle(cfg: SupervisorConfig, blackbox_capacity_bytes: usize) -> *mut Handle {
    let (producer, consumer) = triple_buffer::<ActionChunk>();
    let mut sup = Supervisor::with_blackbox(cfg, blackbox_capacity_bytes, blackbox_capacity_bytes > 0);
    sup.attach_consumer(consumer);
    Box::into_raw(Box::new(Handle { sup, producer, cfg }))
}

/// Create with generic defaults. mode: 0 = Position, 1 = Torque. Returns NULL on bad args.
#[no_mangle]
pub extern "C" fn supervisor_create(mode: u8, dof: u8, blackbox_capacity_bytes: u64) -> *mut Handle {
    catch_unwind(|| {
        let mode = match ControlMode::from_u8(mode) {
            Some(m) => m,
            None => return std::ptr::null_mut(),
        };
        if dof == 0 || dof as usize > MAX_DOF {
            return std::ptr::null_mut();
        }
        make_handle(SupervisorConfig::generic(mode, dof), blackbox_capacity_bytes as usize)
    })
    .unwrap_or(std::ptr::null_mut())
}

/// Create with explicit config. Returns NULL on bad args.
///
/// # Safety
/// `cfg` must be NULL or point to a valid `SvConfig`.
#[no_mangle]
pub unsafe extern "C" fn supervisor_create_with_config(cfg: *const SvConfig, blackbox_capacity_bytes: u64) -> *mut Handle {
    if cfg.is_null() {
        return std::ptr::null_mut();
    }
    catch_unwind(AssertUnwindSafe(|| {
        let c = unsafe { &*cfg };
        match cfg_from_c(c) {
            Some(cfg) => make_handle(cfg, blackbox_capacity_bytes as usize),
            None => std::ptr::null_mut(),
        }
    }))
    .unwrap_or(std::ptr::null_mut())
}

/// # Safety
/// `h` must be NULL or a handle returned by a create function, not yet destroyed.
#[no_mangle]
pub unsafe extern "C" fn supervisor_destroy(h: *mut Handle) {
    if !h.is_null() {
        drop(unsafe { Box::from_raw(h) });
    }
}

/// Publish a chunk (producer side, wait-free). Returns 1 if a previous unread
/// chunk was dropped (Drop-Oldest), 0 if not, -1 on null pointer.
///
/// # Safety
/// Pointers must be valid.
#[no_mangle]
pub unsafe extern "C" fn supervisor_push_chunk(h: *mut Handle, chunk: *const SvActionChunk) -> i32 {
    if h.is_null() || chunk.is_null() {
        return -1;
    }
    let h = unsafe { &mut *h };
    let c = chunk_from_c(unsafe { &*chunk });
    if h.producer.publish(c) {
        1
    } else {
        0
    }
}

/// One RT cycle. Returns 0 on success, -1 on null pointer.
///
/// # Safety
/// Pointers must be valid.
#[no_mangle]
pub unsafe extern "C" fn supervisor_step(
    h: *mut Handle,
    obs: *const SvObservation,
    now_ns: u64,
    out: *mut SvControlCommand,
) -> i32 {
    if h.is_null() || obs.is_null() || out.is_null() {
        return -1;
    }
    let h = unsafe { &mut *h };
    let o = obs_from_c(unsafe { &*obs });
    let c = h.sup.step(&o, now_ns);
    unsafe { *out = cmd_to_c(&c) };
    0
}

/// Queue a recovery request evaluated atomically in the next step.
///
/// # Safety
/// `h` must be valid.
#[no_mangle]
pub unsafe extern "C" fn supervisor_request_recovery(h: *mut Handle, expected_fault_gen: u64) -> i32 {
    if h.is_null() {
        return -1;
    }
    unsafe { &mut *h }.sup.request_recovery(expected_fault_gen);
    0
}

/// Copy feedback. Returns 0 on success.
///
/// # Safety
/// Pointers must be valid.
#[no_mangle]
pub unsafe extern "C" fn supervisor_get_feedback(h: *const Handle, out: *mut SvFeedback) -> i32 {
    if h.is_null() || out.is_null() {
        return -1;
    }
    let h = unsafe { &*h };
    let f = h.sup.feedback();
    unsafe {
        *out = SvFeedback {
            cycle: f.cycle,
            state: f.state,
            fault_reason: f.fault_reason,
            _pad: [0; 6],
            fault_generation: f.fault_generation,
            last_accepted_seq: f.last_accepted_seq,
            replan_count: f.replan_count,
            _pad2: [0; 4],
            chunks_committed: f.chunks_committed,
            chunks_rejected: f.chunks_rejected,
            dropped_chunks_total: f.dropped_chunks_total,
            recovery_count: f.recovery_count,
            first_recovery_cmd_jump: f.first_recovery_cmd_jump,
            filtered_contact_force: f.filtered_contact_force,
            filtered_residual: f.filtered_residual,
            blackbox_records: h.sup.blackbox.records,
            blackbox_overflow: h.sup.blackbox.overflow as u8,
            _pad3: [0; 7],
        }
    };
    0
}

/// Number of recorded black-box bytes.
///
/// # Safety
/// `h` must be valid.
#[no_mangle]
pub unsafe extern "C" fn supervisor_blackbox_len(h: *const Handle) -> u64 {
    if h.is_null() {
        return 0;
    }
    unsafe { &*h }.sup.blackbox.bytes().len() as u64
}

/// Copy black-box bytes into caller buffer. Returns bytes copied, or required
/// length if `cap` is too small (nothing copied), or u64::MAX on null handle.
///
/// # Safety
/// `buf` must point to at least `cap` writable bytes (or be NULL if cap == 0).
#[no_mangle]
pub unsafe extern "C" fn supervisor_blackbox_copy(h: *const Handle, buf: *mut u8, cap: u64) -> u64 {
    if h.is_null() {
        return u64::MAX;
    }
    let b = unsafe { &*h }.sup.blackbox.bytes();
    if (cap as usize) < b.len() || (buf.is_null() && !b.is_empty()) {
        return b.len() as u64;
    }
    if !b.is_empty() {
        unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), buf, b.len()) };
    }
    b.len() as u64
}

/// Replay the handle's black box on a fresh supervisor. Returns 1 if bit-exact,
/// 0 if mismatch, -1 on error. Writes live/replay output SHA-256 if non-NULL.
///
/// # Safety
/// Hash pointers must be NULL or point to 32 writable bytes.
#[no_mangle]
pub unsafe extern "C" fn supervisor_verify_replay(
    h: *const Handle,
    live_hash_out: *mut u8,
    replay_hash_out: *mut u8,
) -> i32 {
    if h.is_null() {
        return -1;
    }
    let h = unsafe { &*h };
    if h.sup.blackbox.overflow {
        return -1;
    }
    let rep = replay_and_verify(h.cfg, h.sup.blackbox.bytes());
    if !live_hash_out.is_null() {
        unsafe { std::ptr::copy_nonoverlapping(rep.live_output_hash.as_ptr(), live_hash_out, 32) };
    }
    if !replay_hash_out.is_null() {
        unsafe { std::ptr::copy_nonoverlapping(rep.replay_output_hash.as_ptr(), replay_hash_out, 32) };
    }
    if rep.bit_exact {
        1
    } else {
        0
    }
}

/// Replay an external recording. Returns 1 bit-exact, 0 mismatch, -1 error.
///
/// # Safety
/// Pointers must be valid.
#[no_mangle]
pub unsafe extern "C" fn supervisor_replay_buffer(
    mode: u8,
    dof: u8,
    bytes: *const u8,
    len: u64,
    live_hash_out: *mut u8,
    replay_hash_out: *mut u8,
) -> i32 {
    let mode = match ControlMode::from_u8(mode) {
        Some(m) => m,
        None => return -1,
    };
    if bytes.is_null() || dof == 0 || dof as usize > MAX_DOF {
        return -1;
    }
    let b = unsafe { std::slice::from_raw_parts(bytes, len as usize) };
    let rep = replay_and_verify(SupervisorConfig::generic(mode, dof), b);
    if !live_hash_out.is_null() {
        unsafe { std::ptr::copy_nonoverlapping(rep.live_output_hash.as_ptr(), live_hash_out, 32) };
    }
    if !replay_hash_out.is_null() {
        unsafe { std::ptr::copy_nonoverlapping(rep.replay_output_hash.as_ptr(), replay_hash_out, 32) };
    }
    if rep.bit_exact { 1 } else { 0 }
}

#[no_mangle]
pub extern "C" fn supervisor_sizeof_observation() -> u64 {
    std::mem::size_of::<SvObservation>() as u64
}
#[no_mangle]
pub extern "C" fn supervisor_sizeof_chunk() -> u64 {
    std::mem::size_of::<SvActionChunk>() as u64
}
#[no_mangle]
pub extern "C" fn supervisor_sizeof_command() -> u64 {
    std::mem::size_of::<SvControlCommand>() as u64
}
#[no_mangle]
pub extern "C" fn supervisor_sizeof_config() -> u64 {
    std::mem::size_of::<SvConfig>() as u64
}
#[no_mangle]
pub extern "C" fn supervisor_sizeof_feedback() -> u64 {
    std::mem::size_of::<SvFeedback>() as u64
}
#[no_mangle]
pub extern "C" fn supervisor_abi_version() -> u32 {
    1
}
