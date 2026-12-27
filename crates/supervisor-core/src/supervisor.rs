//! Deterministic Execution Supervisor: state machine + adapters + black box.
//!
//! `step()` is the 1 kHz hot path: no heap allocation, no locks, no I/O.

use crate::adapters::*;
use crate::blackbox::BlackBox;
use crate::triple_buffer::Consumer;
use crate::types::*;
use crate::validation::*;

pub struct Supervisor {
    pub cfg: SupervisorConfig,
    state: State,
    fault_reason: FaultReason,
    fault_generation: u64,
    replan_count: u32,
    last_accepted_seq: u64,
    has_accepted: bool,
    cycle: u64,
    last_now_ns: u64,
    started: bool,

    consumer: Option<Consumer<ActionChunk>>,
    /// Chunk staged by `submit_chunk` (used when no triple buffer / replay).
    staged: Option<ActionChunk>,

    active: ActionChunk,
    has_active: bool,
    active_kp: [f64; MAX_DOF],
    active_kd: [f64; MAX_DOF],

    handover: Quintic,
    stop_traj: Quintic,
    stop_planned: bool,
    cmd: KinematicState,
    initialized_cmd: bool,

    pos_adapter: PositionAdapter,
    tau_adapter: TorqueAdapter,

    pending_recovery: Option<u64>,
    clearance_ns: u64,
    consecutive_valid_chunks: u32,
    degraded_since_ns: u64,
    tracking_stable_ns: u64,
    recover_elapsed_ns: u64,
    recovery_from_tau: [f64; MAX_DOF],
    just_recovered_flag: bool,
    staged_recovery_chunk: Option<ActionChunk>,

    pub first_recovery_cmd_jump: f64,
    pub recovery_count: u64,
    pub chunks_committed: u64,
    pub chunks_rejected: u64,
    last_reject: RejectReason,
    last_output: ControlCommand,

    pub blackbox: BlackBox,
}

impl Supervisor {
    pub fn new(cfg: SupervisorConfig) -> Self {
        Self::with_blackbox(cfg, 0, false)
    }

    pub fn with_blackbox(cfg: SupervisorConfig, capacity_bytes: usize, enabled: bool) -> Self {
        let mut s = Supervisor {
            cfg,
            state: State::Init,
            fault_reason: FaultReason::None,
            fault_generation: 0,
            replan_count: 0,
            last_accepted_seq: 0,
            has_accepted: false,
            cycle: 0,
            last_now_ns: 0,
            started: false,
            consumer: None,
            staged: None,
            active: ActionChunk::default(),
            has_active: false,
            active_kp: [0.0; MAX_DOF],
            active_kd: [0.0; MAX_DOF],
            handover: Quintic::default(),
            stop_traj: Quintic::default(),
            stop_planned: false,
            cmd: KinematicState::default(),
            initialized_cmd: false,
            pos_adapter: PositionAdapter::default(),
            tau_adapter: TorqueAdapter::default(),
            pending_recovery: None,
            clearance_ns: 0,
            consecutive_valid_chunks: 0,
            degraded_since_ns: 0,
            tracking_stable_ns: 0,
            recover_elapsed_ns: 0,
            recovery_from_tau: [0.0; MAX_DOF],
            just_recovered_flag: false,
            staged_recovery_chunk: None,
            first_recovery_cmd_jump: 0.0,
            recovery_count: 0,
            chunks_committed: 0,
            chunks_rejected: 0,
            last_reject: RejectReason::None,
            last_output: ControlCommand::default(),
            blackbox: BlackBox::new(capacity_bytes, enabled),
        };
        if cfg.dof == 0 || cfg.dof as usize > MAX_DOF {
            s.state = State::Fault;
            s.fault_reason = FaultReason::InternalError;
        }
        resolve_gains(None, &cfg, &mut s.active_kp, &mut s.active_kd);
        s
    }

    pub fn attach_consumer(&mut self, c: Consumer<ActionChunk>) {
        self.consumer = Some(c);
    }

    /// Stage a chunk directly (single-threaded use / tests). Overwrites any
    /// previously staged, unconsumed chunk (Drop-Oldest).
    pub fn submit_chunk(&mut self, c: ActionChunk) {
        self.staged = Some(c);
    }

    /// Non-RT side requests recovery with the fault generation it observed.
    /// Evaluated atomically inside the next `step()`.
    pub fn request_recovery(&mut self, expected_fault_gen: u64) {
        self.pending_recovery = Some(expected_fault_gen);
    }

    pub fn state(&self) -> State {
        self.state
    }
    pub fn fault_reason(&self) -> FaultReason {
        self.fault_reason
    }
    pub fn fault_generation(&self) -> u64 {
        self.fault_generation
    }
    pub fn replan_count(&self) -> u32 {
        self.replan_count
    }
    pub fn last_accepted_seq(&self) -> u64 {
        self.last_accepted_seq
    }
    pub fn dropped_chunks_total(&self) -> u64 {
        self.consumer.as_ref().map(|c| c.dropped_chunks_total()).unwrap_or(0)
    }

    pub fn feedback(&self) -> ExecutionFeedback {
        ExecutionFeedback {
            cycle: self.cycle,
            state: self.state as u8,
            fault_reason: self.fault_reason as u8,
            fault_generation: self.fault_generation,
            last_accepted_seq: self.last_accepted_seq,
            replan_count: self.replan_count,
            chunks_committed: self.chunks_committed,
            chunks_rejected: self.chunks_rejected,
            dropped_chunks_total: self.dropped_chunks_total(),
            first_recovery_cmd_jump: self.first_recovery_cmd_jump,
            recovery_count: self.recovery_count,
            filtered_contact_force: self.tau_adapter.f_lp,
            filtered_residual: self.tau_adapter.residual_lp,
            q_cmd: self.cmd.q,
        }
    }

    /// Live 1 kHz step. Pulls the newest chunk from the triple buffer (if
    /// attached) or the staged slot, and applies any pending recovery request.
    pub fn step(&mut self, obs: &Observation, now_ns: u64) -> ControlCommand {
        let mut chunk: Option<ActionChunk> = None;
        if let Some(c) = self.consumer.as_mut() {
            chunk = c.try_consume();
        }
        if chunk.is_none() {
            chunk = self.staged.take();
        } else {
            self.staged = None;
        }
        let rec = self.pending_recovery.take();
        self.step_event(obs, now_ns, chunk.as_ref(), rec)
    }

    /// Deterministic step with explicit input events (used by replay).
    pub fn step_event(
        &mut self,
        obs: &Observation,
        now_ns: u64,
        chunk: Option<&ActionChunk>,
        recovery: Option<u64>,
    ) -> ControlCommand {
        let dof = self.cfg.dof as usize;
        let dt_ns = if self.started { now_ns.saturating_sub(self.last_now_ns) } else { self.cfg.control_dt_ns };
        let dt = (dt_ns.max(1) as f64) * 1e-9;
        self.last_now_ns = now_ns;
        self.started = true;
        self.cycle += 1;
        self.last_reject = RejectReason::None;

        if !self.initialized_cmd {
            for j in 0..dof {
                self.cmd.q[j] = obs.q_meas[j];
            }
            self.initialized_cmd = true;
            self.pos_adapter.cmd = self.cmd;
        }

        // Observers run every cycle (torque adapter; also used for contact trip in position mode if sensed).
        self.tau_adapter.update_observers(obs, &self.cfg, dt);

        // ---- 1. Hard-fault predicates first (outrank recovery) ----
        let hard = self.detect_hard_fault(obs);
        if let Some(reason) = hard {
            if self.state != State::Fault {
                if self.state != State::SafeHold || self.fault_reason != reason {
                    self.latch(reason);
                }
            }
        }

        let mut committed_this_cycle = false;

        match self.state {
            State::Fault => {}
            State::SafeHold => {
                self.update_clearance(obs, chunk, now_ns, dt_ns);
                if let Some(expected) = recovery {
                    self.try_recovery(expected, hard.is_some());
                }
                if self.state == State::SafeHold {
                    // a chunk arriving while latched is not committed
                    if chunk.is_some() && self.last_reject == RejectReason::None {
                        // counted for clearance above
                    }
                }
            }
            State::Recovering => {
                if let Some(c) = chunk {
                    if self.validate_basic(c, obs, now_ns).is_ok() && check_chunk_limits(c, &self.cfg).is_ok() {
                        self.commit(c);
                    }
                }
                self.recover_elapsed_ns += dt_ns;
                if self.recover_elapsed_ns >= self.cfg.recover_ns {
                    self.fault_reason = FaultReason::None;
                    if self.has_active && now_ns <= chunk_end_ns(&self.active) {
                        self.state = State::Tracking;
                        self.tracking_stable_ns = 0;
                    } else {
                        self.state = State::Init;
                    }
                }
            }
            _ => {
                if let Some(c) = chunk {
                    committed_this_cycle = self.handle_chunk(c, obs, now_ns);
                }
                // expiry check
                if self.state == State::Tracking && self.has_active && now_ns > chunk_end_ns(&self.active) {
                    self.state = State::DegradedExtrapolate;
                    self.degraded_since_ns = now_ns;
                }
                if self.state == State::DegradedExtrapolate
                    && self.cfg.enable_rejoin_breaker
                    && now_ns.saturating_sub(self.degraded_since_ns) > self.cfg.max_degraded_ns
                {
                    self.latch(FaultReason::UpstreamInstability);
                }
                if self.state == State::Tracking {
                    if committed_this_cycle {
                        self.tracking_stable_ns = 0;
                    } else {
                        self.tracking_stable_ns += dt_ns;
                        if self.tracking_stable_ns >= self.cfg.settle_ns {
                            self.replan_count = 0;
                        }
                    }
                }
            }
        }

        // recovery request outside SAFE_HOLD is ignored (consumed above only in SAFE_HOLD)

        // ---- command generation ----
        let mut out = ControlCommand::default();
        out.cycle = self.cycle;
        out.now_ns = now_ns;
        out.mode = self.cfg.mode;
        self.generate_command(obs, now_ns, dt, &mut out);

        // record first recovery jump
        if self.just_recovered_flag {
            let mut jump: f64 = 0.0;
            for j in 0..dof {
                let d = if self.cfg.mode == ControlMode::Position {
                    (out.q_cmd[j] - self.last_output.q_cmd[j]).abs()
                } else {
                    (out.tau_cmd[j] - self.last_output.tau_cmd[j]).abs()
                };
                if d > jump {
                    jump = d;
                }
            }
            self.first_recovery_cmd_jump = jump;
            self.just_recovered_flag = false;
        }

        out.state = self.state;
        out.fault_reason = self.fault_reason;
        out.fault_generation = self.fault_generation;
        out.replan_count = self.replan_count;
        out.last_reject = self.last_reject;

        self.blackbox.record(now_ns, obs, chunk, recovery, &out);
        self.last_output = out;
        out
    }

    fn detect_hard_fault(&self, obs: &Observation) -> Option<FaultReason> {
        let dof = self.cfg.dof as usize;
        if self.state == State::Fault {
            return Some(FaultReason::InternalError);
        }
        for j in 0..dof {
            if !obs.q_meas[j].is_finite() || !obs.qd_meas[j].is_finite() {
                return Some(FaultReason::InternalError);
            }
            if obs.q_meas[j] < self.cfg.q_min[j] || obs.q_meas[j] > self.cfg.q_max[j] {
                return Some(FaultReason::HardLimitViolation);
            }
            if obs.qd_meas[j].abs() > self.cfg.v_max[j] * 1.5 {
                return Some(FaultReason::HardLimitViolation);
            }
        }
        if self.cfg.enable_collision_trip && self.state != State::Init {
            if self.tau_adapter.f_lp > self.cfg.contact_trip {
                return Some(FaultReason::ContactForceOverload);
            }
            if self.cfg.mode == ControlMode::Torque && self.tau_adapter.residual_lp > self.cfg.residual_trip {
                return Some(FaultReason::TorqueResidualTrip);
            }
        }
        None
    }

    fn latch(&mut self, reason: FaultReason) {
        self.fault_generation += 1;
        self.fault_reason = reason;
        self.state = State::SafeHold;
        self.clearance_ns = 0;
        self.consecutive_valid_chunks = 0;
        self.pending_recovery = None;
        self.handover.active = false;
        self.stop_planned = false;
        self.recover_elapsed_ns = 0;
    }

    fn validate_basic(&self, c: &ActionChunk, obs: &Observation, now_ns: u64) -> Result<(), RejectReason> {
        check_structural(c, self.cfg.dof)?;
        check_temporal(c, now_ns, self.last_accepted_seq, self.has_accepted, obs.state_version)?;
        Ok(())
    }

    fn reject(&mut self, r: RejectReason) {
        self.last_reject = r;
        self.chunks_rejected += 1;
    }

    fn commit(&mut self, c: &ActionChunk) {
        self.active = *c;
        self.has_active = true;
        self.last_accepted_seq = c.sequence;
        self.has_accepted = true;
        self.chunks_committed += 1;
        resolve_gains(Some(c), &self.cfg, &mut self.active_kp, &mut self.active_kd);
    }

    /// Max |q_chunk(now) - q_meas|.
    fn continuity_error(&self, c: &ActionChunk, obs: &Observation, now_ns: u64) -> (f64, f64) {
        let mut q = [0.0; MAX_DOF];
        let mut qd = [0.0; MAX_DOF];
        let mut tau = [0.0; MAX_DOF];
        sample_chunk(c, now_ns.max(c.execute_at_ns), &mut q, &mut qd, &mut tau);
        let mut ep: f64 = 0.0;
        let mut ev: f64 = 0.0;
        for j in 0..self.cfg.dof as usize {
            ep = ep.max((q[j] - obs.q_meas[j]).abs());
            ev = ev.max((qd[j] - obs.qd_meas[j]).abs());
        }
        (ep, ev)
    }

    fn start_handover(&mut self, now_ns: u64) {
        let dof = self.cfg.dof as usize;
        let t_h = self.cfg.handover_ns;
        let mut q = [0.0; MAX_DOF];
        let mut qd = [0.0; MAX_DOF];
        let mut tau = [0.0; MAX_DOF];
        sample_chunk(&self.active, now_ns + t_h, &mut q, &mut qd, &mut tau);
        let zero = [0.0; MAX_DOF];
        // target accel unknown -> 0
        self.handover = Quintic::plan(&self.cmd.q, &self.cmd.qd, &self.cmd.qdd, &q, &qd, &zero, dof, t_h as f64 * 1e-9);
    }

    /// Returns true if committed.
    fn handle_chunk(&mut self, c: &ActionChunk, obs: &Observation, now_ns: u64) -> bool {
        if let Err(r) = self.validate_basic(c, obs, now_ns) {
            self.reject(r);
            return false;
        }
        match self.state {
            State::Init => {
                if let Err(r) = check_chunk_limits(c, &self.cfg) {
                    self.reject(r);
                    return false;
                }
                let (ep, _) = self.continuity_error(c, obs, now_ns);
                if ep > self.cfg.jump_pos {
                    self.reject(RejectReason::SevereJump);
                    return false;
                }
                self.commit(c);
                self.start_handover(now_ns);
                self.state = State::Tracking;
                self.tracking_stable_ns = 0;
                true
            }
            State::Tracking => {
                if let Err(r) = check_chunk_limits(c, &self.cfg) {
                    self.reject(r);
                    return false;
                }
                let (ep, _) = self.continuity_error(c, obs, now_ns);
                if ep > self.cfg.jump_pos {
                    self.reject(RejectReason::SevereJump);
                    self.latch(FaultReason::InvalidChunkJump);
                    return false;
                }
                self.commit(c);
                self.start_handover(now_ns);
                true
            }
            State::DegradedExtrapolate => {
                if !self.cfg.enable_rejoin_breaker {
                    if let Err(r) = check_chunk_limits(c, &self.cfg) {
                        self.reject(r);
                        return false;
                    }
                    self.commit(c);
                    self.start_handover(now_ns);
                    self.state = State::Tracking;
                    return true;
                }
                // replan circuit breaker: 3rd attempt without settling latches
                if self.replan_count + 1 >= 3 {
                    self.replan_count += 1;
                    self.reject(RejectReason::BreakerTripped);
                    self.latch(FaultReason::UpstreamInstability);
                    return false;
                }
                self.replan_count += 1;
                // REJOIN_VALIDATION (transient, evaluated this cycle)
                let limits_ok = check_chunk_limits(c, &self.cfg).is_ok();
                let (ep, ev) = self.continuity_error(c, obs, now_ns);
                let reachable = ep <= self.cfg.rejoin_pos_tol && ev <= self.cfg.rejoin_vel_tol;
                if limits_ok && reachable {
                    self.commit(c);
                    self.start_handover(now_ns);
                    self.state = State::Tracking;
                    self.tracking_stable_ns = 0;
                    true
                } else {
                    self.reject(if limits_ok { RejectReason::RejoinUnreachable } else { RejectReason::ChunkLimitViolation });
                    self.state = State::DegradedExtrapolate;
                    false
                }
            }
            _ => {
                self.reject(RejectReason::NotAccepting);
                false
            }
        }
    }

    fn update_clearance(&mut self, obs: &Observation, chunk: Option<&ActionChunk>, now_ns: u64, dt_ns: u64) {
        let dof = self.cfg.dof as usize;
        match self.fault_reason {
            FaultReason::ContactForceOverload | FaultReason::TorqueResidualTrip => {
                let ok = self.tau_adapter.f_lp < 0.6 * self.cfg.contact_trip
                    && self.tau_adapter.residual_lp < 0.6 * self.cfg.residual_trip;
                if ok {
                    self.clearance_ns += dt_ns;
                } else {
                    self.clearance_ns = 0;
                }
            }
            FaultReason::HardLimitViolation => {
                let mut ok = true;
                for j in 0..dof {
                    let m = self.cfg.soft_margin;
                    if obs.q_meas[j] < self.cfg.q_min[j] + m || obs.q_meas[j] > self.cfg.q_max[j] - m {
                        ok = false;
                    }
                    if obs.qd_meas[j].abs() > self.cfg.v_max[j] {
                        ok = false;
                    }
                }
                if ok {
                    self.clearance_ns += dt_ns;
                } else {
                    self.clearance_ns = 0;
                }
            }
            FaultReason::UpstreamInstability | FaultReason::InvalidChunkJump => {
                if let Some(c) = chunk {
                    let ok = self.validate_basic(c, obs, now_ns).is_ok()
                        && check_chunk_limits(c, &self.cfg).is_ok()
                        && {
                            let (ep, ev) = self.continuity_error(c, obs, now_ns);
                            ep <= self.cfg.rejoin_pos_tol.max(self.cfg.jump_pos) && ev <= self.cfg.rejoin_vel_tol.max(self.cfg.v_max[0])
                        };
                    if ok {
                        self.consecutive_valid_chunks += 1;
                        self.staged_recovery_chunk = Some(*c);
                    } else {
                        self.consecutive_valid_chunks = 0;
                    }
                }
            }
            _ => {}
        }
    }

    fn clearance_met(&self) -> bool {
        match self.fault_reason {
            FaultReason::ContactForceOverload | FaultReason::TorqueResidualTrip | FaultReason::HardLimitViolation => {
                self.clearance_ns >= self.cfg.clearance_ns
            }
            FaultReason::UpstreamInstability | FaultReason::InvalidChunkJump => {
                self.consecutive_valid_chunks >= self.cfg.recovery_valid_chunks
            }
            _ => false,
        }
    }

    fn try_recovery(&mut self, expected: u64, hard_active: bool) {
        if hard_active {
            return;
        }
        if expected != self.fault_generation {
            return;
        }
        if !self.clearance_met() {
            return;
        }
        // atomic commit
        self.state = State::Recovering;
        self.recover_elapsed_ns = 0;
        self.replan_count = 0;
        self.recovery_count += 1;
        self.just_recovered_flag = true;
        self.stop_planned = false;
        self.recovery_from_tau = self.last_output.tau_cmd;
        // For upstream faults, adopt the last validated chunk if still fresh.
        if matches!(self.fault_reason, FaultReason::UpstreamInstability | FaultReason::InvalidChunkJump) {
            if let Some(c) = self.staged_recovery_chunk {
                self.active = c;
                self.has_active = true;
                self.last_accepted_seq = c.sequence;
                self.has_accepted = true;
                resolve_gains(Some(&c), &self.cfg, &mut self.active_kp, &mut self.active_kd);
            }
        }
        self.consecutive_valid_chunks = 0;
    }

    fn generate_command(&mut self, obs: &Observation, now_ns: u64, dt: f64, out: &mut ControlCommand) {
        let dof = self.cfg.dof as usize;
        let safe = matches!(self.state, State::SafeHold | State::Fault | State::Init);
        match self.cfg.mode {
            ControlMode::Position => {
                if safe {
                    self.position_safe_step(dt);
                } else {
                    self.tracking_kinematics(now_ns, dt);
                }
                self.pos_adapter.cmd = self.cmd;
                self.pos_adapter.hold(dof, out);
            }
            ControlMode::Torque => {
                if safe {
                    // command follows measured for continuity reporting
                    for j in 0..dof {
                        self.cmd.q[j] = obs.q_meas[j];
                        self.cmd.qd[j] = 0.0;
                        self.cmd.qdd[j] = 0.0;
                    }
                    self.tau_adapter.safe(obs, &self.cfg, dt, out);
                } else {
                    self.tracking_kinematics(now_ns, dt);
                    let mut reference = Reference::default();
                    let mut tq = [0.0; MAX_DOF];
                    if self.has_active {
                        sample_chunk(&self.active, now_ns, &mut reference.q, &mut reference.qd, &mut tq);
                        reference.tau_ff = tq;
                    }
                    // use the supervised (handover/extrapolated) kinematic command as reference
                    reference.q = self.cmd.q;
                    reference.qd = self.cmd.qd;
                    let kp = self.active_kp;
                    let kd = self.active_kd;
                    self.tau_adapter.compute(obs, &reference, &kp, &kd, &self.cfg, dt, out);
                    if self.state == State::Recovering {
                        // ramp from safe torque to tracking torque
                        let a = (self.recover_elapsed_ns as f64 / self.cfg.recover_ns.max(1) as f64).min(1.0);
                        for j in 0..dof {
                            let safe_t = obs.gravity[j] - self.cfg.kd_safe[j] * obs.qd_meas[j];
                            let from = if self.recovery_count > 0 { self.recovery_from_tau[j] } else { safe_t };
                            out.tau_cmd[j] = from + a * (out.tau_cmd[j] - from);
                        }
                    }
                }
                for j in 0..dof {
                    out.q_cmd[j] = self.cmd.q[j];
                    out.qd_cmd[j] = self.cmd.qd[j];
                    out.qdd_cmd[j] = self.cmd.qdd[j];
                }
            }
        }
        if self.cfg.mode == ControlMode::Position {
            for j in 0..dof {
                out.kp[j] = self.active_kp[j];
                out.kd[j] = self.active_kd[j];
            }
        }
    }

    fn position_safe_step(&mut self, dt: f64) {
        let dof = self.cfg.dof as usize;
        if self.state == State::Init {
            // hold initial measured position
            for j in 0..dof {
                self.cmd.qd[j] = 0.0;
                self.cmd.qdd[j] = 0.0;
            }
            return;
        }
        if !self.stop_planned {
            // plan jerk-limited stop: stop pose = q + v * T / 2
            let t_stop = 0.15f64;
            let mut target = self.cmd.q;
            for j in 0..dof {
                target[j] = clamp(self.cmd.q[j] + 0.5 * self.cmd.qd[j] * t_stop, self.cfg.q_min[j], self.cfg.q_max[j]);
            }
            let zero = [0.0; MAX_DOF];
            self.stop_traj = Quintic::plan(&self.cmd.q, &self.cmd.qd, &self.cmd.qdd, &target, &zero, &zero, dof, t_stop);
            self.stop_planned = true;
        }
        if self.stop_traj.active {
            let (mut p, mut v, mut a) = ([0.0; MAX_DOF], [0.0; MAX_DOF], [0.0; MAX_DOF]);
            self.stop_traj.advance(dt, dof, &mut p, &mut v, &mut a);
            self.cmd.q = p;
            self.cmd.qd = v;
            self.cmd.qdd = a;
        } else {
            for j in 0..dof {
                self.cmd.qd[j] = 0.0;
                self.cmd.qdd[j] = 0.0;
            }
        }
    }

    fn tracking_kinematics(&mut self, now_ns: u64, dt: f64) {
        let dof = self.cfg.dof as usize;
        let prev = self.cmd;
        let mut cand = self.cmd;
        match self.state {
            State::DegradedExtrapolate => {
                let tau = self.cfg.decay_tau_s;
                let e = libm_exp(-dt / tau);
                for j in 0..dof {
                    let v0 = prev.qd[j];
                    cand.q[j] = prev.q[j] + v0 * tau * (1.0 - e);
                    cand.qd[j] = v0 * e;
                    cand.qdd[j] = -cand.qd[j] / tau;
                    // keep inside soft limits
                    let m = self.cfg.soft_margin;
                    cand.q[j] = clamp(cand.q[j], self.cfg.q_min[j] + m, self.cfg.q_max[j] - m);
                }
            }
            _ => {
                if self.handover.active {
                    let (mut p, mut v, mut a) = ([0.0; MAX_DOF], [0.0; MAX_DOF], [0.0; MAX_DOF]);
                    self.handover.advance(dt, dof, &mut p, &mut v, &mut a);
                    cand.q = p;
                    cand.qd = v;
                    cand.qdd = a;
                    if !self.handover.active {
                        // finished; next cycle follows chunk
                    }
                } else if self.has_active {
                    let mut q = [0.0; MAX_DOF];
                    let mut qd = [0.0; MAX_DOF];
                    let mut tq = [0.0; MAX_DOF];
                    sample_chunk(&self.active, now_ns, &mut q, &mut qd, &mut tq);
                    for j in 0..dof {
                        cand.qdd[j] = (qd[j] - prev.qd[j]) / dt;
                        cand.q[j] = q[j];
                        cand.qd[j] = qd[j];
                    }
                }
            }
        }
        self.cmd = limit_kinematics(&prev, &cand, &self.cfg, dt, dof);
    }
}

#[inline]
fn libm_exp(x: f64) -> f64 {
    x.exp()
}
