//! Fixed-size protocol types. Every control vector is a stack array:
//! `MAX_DOF = 16`, `MAX_HORIZON = 32`. No heap allocation anywhere.

pub const MAX_DOF: usize = 16;
pub const MAX_HORIZON: usize = 32;

/// Nanoseconds in one second / millisecond.
pub const NS_PER_MS: u64 = 1_000_000;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlMode {
    Position = 0,
    Torque = 1,
}

impl ControlMode {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(ControlMode::Position),
            1 => Some(ControlMode::Torque),
            _ => None,
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Init = 0,
    Tracking = 1,
    DegradedExtrapolate = 2,
    RejoinValidation = 3,
    SafeHold = 4,
    Recovering = 5,
    Fault = 6,
}

impl State {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(State::Init),
            1 => Some(State::Tracking),
            2 => Some(State::DegradedExtrapolate),
            3 => Some(State::RejoinValidation),
            4 => Some(State::SafeHold),
            5 => Some(State::Recovering),
            6 => Some(State::Fault),
            _ => None,
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultReason {
    None = 0,
    ContactForceOverload = 1,
    TorqueResidualTrip = 2,
    HardLimitViolation = 3,
    UpstreamInstability = 4,
    InvalidChunkJump = 5,
    InternalError = 6,
}

impl FaultReason {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(FaultReason::None),
            1 => Some(FaultReason::ContactForceOverload),
            2 => Some(FaultReason::TorqueResidualTrip),
            3 => Some(FaultReason::HardLimitViolation),
            4 => Some(FaultReason::UpstreamInstability),
            5 => Some(FaultReason::InvalidChunkJump),
            6 => Some(FaultReason::InternalError),
            _ => None,
        }
    }
}

/// Why a received chunk was not committed (diagnostic, recorded in black box).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RejectReason {
    None = 0,
    BadHorizon = 1,
    BadDt = 2,
    DofMismatch = 3,
    NonFinite = 4,
    BadValidityWindow = 5,
    TimestampOrder = 6,
    TimestampOverflow = 7,
    StateVersionMismatch = 8,
    StaleSequence = 9,
    Expired = 10,
    NotYetValid = 11,
    ChunkLimitViolation = 12,
    RejoinUnreachable = 13,
    SevereJump = 14,
    BreakerTripped = 15,
    NotAccepting = 16,
}

/// Robot feedback for one control cycle (measured state + model gravity feed-forward).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Observation {
    pub timestamp_ns: u64,
    pub state_version: u64,
    pub dof: u8,
    pub q_meas: [f64; MAX_DOF],
    pub qd_meas: [f64; MAX_DOF],
    /// Estimated / measured joint acceleration (may be zero if unavailable).
    pub qdd_meas: [f64; MAX_DOF],
    /// Measured joint torque (used by the external-torque residual observer).
    pub tau_meas: [f64; MAX_DOF],
    /// Model gravity torque g(q). Must be computed at zero velocity (shadow model),
    /// NOT raw qfrc_bias which includes Coriolis terms.
    pub gravity: [f64; MAX_DOF],
    /// Contact force magnitude (N), e.g. from a wrist F/T sensor or sim contact.
    pub contact_force: f64,
}

impl Default for Observation {
    fn default() -> Self {
        Observation {
            timestamp_ns: 0,
            state_version: 0,
            dof: 0,
            q_meas: [0.0; MAX_DOF],
            qd_meas: [0.0; MAX_DOF],
            qdd_meas: [0.0; MAX_DOF],
            tau_meas: [0.0; MAX_DOF],
            gravity: [0.0; MAX_DOF],
            contact_force: 0.0,
        }
    }
}

/// Asynchronous action chunk produced by the upstream policy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActionChunk {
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
    pub has_gains: bool,
    pub q_des: [[f64; MAX_DOF]; MAX_HORIZON],
    pub qd_des: [[f64; MAX_DOF]; MAX_HORIZON],
    pub tau_ff: [[f64; MAX_DOF]; MAX_HORIZON],
    pub kp: [f64; MAX_DOF],
    pub kd: [f64; MAX_DOF],
}

impl Default for ActionChunk {
    fn default() -> Self {
        ActionChunk {
            obs_timestamp_ns: 0,
            generated_at_ns: 0,
            received_at_ns: 0,
            execute_at_ns: 0,
            state_version: 0,
            sequence: 0,
            valid_from_ns: 0,
            valid_until_ns: 0,
            dt_ns: 0,
            horizon: 0,
            dof: 0,
            has_gains: false,
            q_des: [[0.0; MAX_DOF]; MAX_HORIZON],
            qd_des: [[0.0; MAX_DOF]; MAX_HORIZON],
            tau_ff: [[0.0; MAX_DOF]; MAX_HORIZON],
            kp: [0.0; MAX_DOF],
            kd: [0.0; MAX_DOF],
        }
    }
}

/// Output of one supervisor cycle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ControlCommand {
    pub cycle: u64,
    pub now_ns: u64,
    pub mode: ControlMode,
    pub state: State,
    pub fault_reason: FaultReason,
    pub fault_generation: u64,
    pub replan_count: u32,
    pub last_reject: RejectReason,
    pub q_cmd: [f64; MAX_DOF],
    pub qd_cmd: [f64; MAX_DOF],
    pub qdd_cmd: [f64; MAX_DOF],
    pub tau_cmd: [f64; MAX_DOF],
    pub kp: [f64; MAX_DOF],
    pub kd: [f64; MAX_DOF],
}

impl Default for ControlCommand {
    fn default() -> Self {
        ControlCommand {
            cycle: 0,
            now_ns: 0,
            mode: ControlMode::Position,
            state: State::Init,
            fault_reason: FaultReason::None,
            fault_generation: 0,
            replan_count: 0,
            last_reject: RejectReason::None,
            q_cmd: [0.0; MAX_DOF],
            qd_cmd: [0.0; MAX_DOF],
            qdd_cmd: [0.0; MAX_DOF],
            tau_cmd: [0.0; MAX_DOF],
            kp: [0.0; MAX_DOF],
            kd: [0.0; MAX_DOF],
        }
    }
}

/// Execution feedback summary (diagnostics for the non-RT side).
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct ExecutionFeedback {
    pub cycle: u64,
    pub state: u8,
    pub fault_reason: u8,
    pub fault_generation: u64,
    pub last_accepted_seq: u64,
    pub replan_count: u32,
    pub chunks_committed: u64,
    pub chunks_rejected: u64,
    pub dropped_chunks_total: u64,
    pub first_recovery_cmd_jump: f64,
    pub recovery_count: u64,
    pub filtered_contact_force: f64,
    pub filtered_residual: f64,
    pub q_cmd: [f64; MAX_DOF],
}

/// Per-joint and scalar limits / timing parameters. Plain `Copy` struct.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SupervisorConfig {
    pub mode: ControlMode,
    pub dof: u8,
    /// Nominal control period (ns), used for the first cycle.
    pub control_dt_ns: u64,
    pub q_min: [f64; MAX_DOF],
    pub q_max: [f64; MAX_DOF],
    /// Soft-limit margin inside the hard limits (rad).
    pub soft_margin: f64,
    pub v_max: [f64; MAX_DOF],
    pub a_max: [f64; MAX_DOF],
    pub j_max: [f64; MAX_DOF],
    pub kp_min: [f64; MAX_DOF],
    pub kp_max: [f64; MAX_DOF],
    pub kd_min: [f64; MAX_DOF],
    pub kd_max: [f64; MAX_DOF],
    /// Gains used when a chunk carries no gains (locked safe envelope).
    pub kp_default: [f64; MAX_DOF],
    pub kd_default: [f64; MAX_DOF],
    pub tau_max: [f64; MAX_DOF],
    /// Max torque rate (N·m/s).
    pub dtau_max: [f64; MAX_DOF],
    pub dkp_max: f64,
    pub dkd_max: f64,
    /// Per-cycle mechanical power limit (W), sum |tau_i * qd_i|.
    pub power_max: f64,
    pub kd_safe: [f64; MAX_DOF],
    pub contact_trip: f64,
    pub residual_trip: f64,
    /// Contact/residual observer low-pass time constant (s).
    pub lp_tau_s: f64,
    /// Residual observer low-pass time constant (s) for momentum observer.
    pub obs_k: f64,
    /// Severe jump threshold while tracking (rad).
    pub jump_pos: f64,
    pub rejoin_pos_tol: f64,
    pub rejoin_vel_tol: f64,
    pub handover_ns: u64,
    pub settle_ns: u64,
    pub clearance_ns: u64,
    pub max_degraded_ns: u64,
    pub recover_ns: u64,
    /// Velocity decay time constant during degraded extrapolation (s).
    pub decay_tau_s: f64,
    /// Consecutive valid chunks required to clear upstream faults.
    pub recovery_valid_chunks: u32,
    /// Enable contact/residual collision trip (G4b+). Disable for G4a ablation.
    pub enable_collision_trip: bool,
    /// Enable rejoin validation + replan breaker (G4c). Disable for G4a/G4b ablation.
    pub enable_rejoin_breaker: bool,
}

impl SupervisorConfig {
    /// Generic default for `dof` joints in the given mode. Callers should
    /// override with robot-specific limits.
    pub fn generic(mode: ControlMode, dof: u8) -> Self {
        SupervisorConfig {
            mode,
            dof,
            control_dt_ns: 1_000_000,
            q_min: [-2.9; MAX_DOF],
            q_max: [2.9; MAX_DOF],
            soft_margin: 0.05,
            v_max: [2.5; MAX_DOF],
            a_max: [15.0; MAX_DOF],
            j_max: [500.0; MAX_DOF],
            kp_min: [0.0; MAX_DOF],
            kp_max: [600.0; MAX_DOF],
            kd_min: [0.0; MAX_DOF],
            kd_max: [60.0; MAX_DOF],
            kp_default: [150.0; MAX_DOF],
            kd_default: [20.0; MAX_DOF],
            tau_max: [87.0; MAX_DOF],
            dtau_max: [1000.0; MAX_DOF],
            dkp_max: 2000.0,
            dkd_max: 200.0,
            power_max: 300.0,
            kd_safe: [8.0; MAX_DOF],
            contact_trip: 40.0,
            residual_trip: 12.0,
            lp_tau_s: 0.01,
            obs_k: 30.0,
            jump_pos: 0.8,
            rejoin_pos_tol: 0.35,
            rejoin_vel_tol: 2.0,
            handover_ns: 50_000_000,
            settle_ns: 50_000_000,
            clearance_ns: 200_000_000,
            max_degraded_ns: 1_000_000_000,
            recover_ns: 200_000_000,
            decay_tau_s: 0.08,
            recovery_valid_chunks: 2,
            enable_collision_trip: true,
            enable_rejoin_breaker: true,
        }
    }
}

impl RejectReason {
    pub fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            0 => RejectReason::None,
            1 => RejectReason::BadHorizon,
            2 => RejectReason::BadDt,
            3 => RejectReason::DofMismatch,
            4 => RejectReason::NonFinite,
            5 => RejectReason::BadValidityWindow,
            6 => RejectReason::TimestampOrder,
            7 => RejectReason::TimestampOverflow,
            8 => RejectReason::StateVersionMismatch,
            9 => RejectReason::StaleSequence,
            10 => RejectReason::Expired,
            11 => RejectReason::NotYetValid,
            12 => RejectReason::ChunkLimitViolation,
            13 => RejectReason::RejoinUnreachable,
            14 => RejectReason::SevereJump,
            15 => RejectReason::BreakerTripped,
            16 => RejectReason::NotAccepting,
            _ => return None,
        })
    }
}
