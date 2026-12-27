//! Dual control-mode adapters and trajectory primitives.
//!
//! * `PositionAdapter`: kinematic limits, jerk-limited quintic handover,
//!   safe state = jerk-limited stop-in-place + position hold.
//! * `TorqueAdapter`: impedance law with kp/kd bounds and rates, |tau_max|,
//!   |dtau/dt|, per-cycle power limit; safe state = g(q) - Kd_safe * qd;
//!   low-pass filtered contact force + momentum-based external torque residual.

use crate::types::*;

/// Reference sample (desired position/velocity/accel/feed-forward torque).
#[derive(Clone, Copy, Debug, Default)]
pub struct Reference {
    pub q: [f64; MAX_DOF],
    pub qd: [f64; MAX_DOF],
    pub qdd: [f64; MAX_DOF],
    pub tau_ff: [f64; MAX_DOF],
}

/// Per-joint quintic polynomial p(t) = sum c_k t^k, t in [0, T].
#[derive(Clone, Copy, Debug, Default)]
pub struct Quintic {
    pub c: [[f64; 6]; MAX_DOF],
    pub t: f64,
    pub duration: f64,
    pub active: bool,
}

impl Quintic {
    /// Plan from (p0, v0, a0) to (p1, v1, a1) over duration T.
    pub fn plan(
        p0: &[f64; MAX_DOF],
        v0: &[f64; MAX_DOF],
        a0: &[f64; MAX_DOF],
        p1: &[f64; MAX_DOF],
        v1: &[f64; MAX_DOF],
        a1: &[f64; MAX_DOF],
        dof: usize,
        duration: f64,
    ) -> Self {
        let t = duration.max(1e-4);
        let t2 = t * t;
        let t3 = t2 * t;
        let t4 = t3 * t;
        let t5 = t4 * t;
        let mut q = Quintic { c: [[0.0; 6]; MAX_DOF], t: 0.0, duration: t, active: true };
        for j in 0..dof {
            let dp = p1[j] - p0[j];
            let c0 = p0[j];
            let c1 = v0[j];
            let c2 = a0[j] / 2.0;
            let c3 = (20.0 * dp - (8.0 * v1[j] + 12.0 * v0[j]) * t - (3.0 * a0[j] - a1[j]) * t2) / (2.0 * t3);
            let c4 = (30.0 * (p0[j] - p1[j]) + (14.0 * v1[j] + 16.0 * v0[j]) * t + (3.0 * a0[j] - 2.0 * a1[j]) * t2) / (2.0 * t4);
            let c5 = (12.0 * dp - (6.0 * v1[j] + 6.0 * v0[j]) * t - (a0[j] - a1[j]) * t2) / (2.0 * t5);
            q.c[j] = [c0, c1, c2, c3, c4, c5];
        }
        q
    }

    /// Advance by dt and evaluate (p, v, a). Sets active=false when finished.
    pub fn advance(&mut self, dt: f64, dof: usize, p: &mut [f64; MAX_DOF], v: &mut [f64; MAX_DOF], a: &mut [f64; MAX_DOF]) {
        self.t += dt;
        let t = self.t.min(self.duration);
        for j in 0..dof {
            let c = &self.c[j];
            p[j] = c[0] + t * (c[1] + t * (c[2] + t * (c[3] + t * (c[4] + t * c[5]))));
            v[j] = c[1] + t * (2.0 * c[2] + t * (3.0 * c[3] + t * (4.0 * c[4] + t * 5.0 * c[5])));
            a[j] = 2.0 * c[2] + t * (6.0 * c[3] + t * (12.0 * c[4] + t * 20.0 * c[5]));
        }
        if self.t >= self.duration {
            self.active = false;
        }
    }
}

#[inline]
pub fn clamp(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

/// Output kinematic state of the command generator.
#[derive(Clone, Copy, Debug)]
pub struct KinematicState {
    pub q: [f64; MAX_DOF],
    pub qd: [f64; MAX_DOF],
    pub qdd: [f64; MAX_DOF],
}

impl Default for KinematicState {
    fn default() -> Self {
        KinematicState { q: [0.0; MAX_DOF], qd: [0.0; MAX_DOF], qdd: [0.0; MAX_DOF] }
    }
}

/// Apply velocity / acceleration / jerk limits to a candidate next kinematic
/// state, relative to the previous command. Returns limited state.
pub fn limit_kinematics(prev: &KinematicState, cand: &KinematicState, cfg: &SupervisorConfig, dt: f64, dof: usize) -> KinematicState {
    let mut out = *cand;
    for j in 0..dof {
        // jerk limit on acceleration
        let dj = cfg.j_max[j] * dt;
        let mut a = clamp(cand.qdd[j], prev.qdd[j] - dj, prev.qdd[j] + dj);
        a = clamp(a, -cfg.a_max[j], cfg.a_max[j]);
        // velocity from limited accel, then velocity limit
        let mut v = prev.qd[j] + a * dt;
        let vc = clamp(v, -cfg.v_max[j], cfg.v_max[j]);
        if vc != v {
            v = vc;
            a = (v - prev.qd[j]) / dt;
        }
        // integrate position; if candidate is consistent use it but bound step by v_max
        let mut q = cand.q[j];
        let max_step = cfg.v_max[j] * dt;
        q = clamp(q, prev.q[j] - max_step, prev.q[j] + max_step);
        // soft clamp to hard limits
        q = clamp(q, cfg.q_min[j], cfg.q_max[j]);
        out.q[j] = q;
        out.qd[j] = v;
        out.qdd[j] = a;
    }
    out
}

/// Position adapter state.
#[derive(Clone, Copy, Debug, Default)]
pub struct PositionAdapter {
    pub cmd: KinematicState,
}

/// Torque adapter state.
#[derive(Clone, Copy, Debug)]
pub struct TorqueAdapter {
    pub cmd: KinematicState,
    pub tau_prev: [f64; MAX_DOF],
    pub kp_prev: [f64; MAX_DOF],
    pub kd_prev: [f64; MAX_DOF],
    pub initialized_gains: bool,
    /// Low-pass filtered contact force.
    pub f_lp: f64,
    /// Momentum observer state: integral term and residual.
    pub obs_int: [f64; MAX_DOF],
    pub residual: [f64; MAX_DOF],
    pub residual_lp: f64,
    pub obs_init: bool,
}

impl Default for TorqueAdapter {
    fn default() -> Self {
        TorqueAdapter {
            cmd: KinematicState::default(),
            tau_prev: [0.0; MAX_DOF],
            kp_prev: [0.0; MAX_DOF],
            kd_prev: [0.0; MAX_DOF],
            initialized_gains: false,
            f_lp: 0.0,
            obs_int: [0.0; MAX_DOF],
            residual: [0.0; MAX_DOF],
            residual_lp: 0.0,
            obs_init: false,
        }
    }
}

/// Clamp gains to [min, max]; if chunk has no gains use defaults (safe envelope).
pub fn resolve_gains(chunk: Option<&ActionChunk>, cfg: &SupervisorConfig, kp: &mut [f64; MAX_DOF], kd: &mut [f64; MAX_DOF]) {
    let d = cfg.dof as usize;
    for j in 0..d {
        let (p, dd) = match chunk {
            Some(c) if c.has_gains => (c.kp[j], c.kd[j]),
            _ => (cfg.kp_default[j], cfg.kd_default[j]),
        };
        kp[j] = clamp(p, cfg.kp_min[j], cfg.kp_max[j]);
        kd[j] = clamp(dd, cfg.kd_min[j], cfg.kd_max[j]);
    }
}

impl TorqueAdapter {
    /// Update contact LP filter and momentum-based residual observer.
    /// Observer: r = K * (p - ∫(tau_meas - g + r) dt), using measured qd as momentum proxy
    /// via p = qd (unit inertia approximation; residual is in velocity-scaled units,
    /// threshold configured accordingly). This avoids needing the mass matrix in core.
    pub fn update_observers(&mut self, obs: &Observation, cfg: &SupervisorConfig, dt: f64) {
        let d = cfg.dof as usize;
        let alpha = dt / (cfg.lp_tau_s + dt);
        let f = if obs.contact_force.is_finite() { obs.contact_force.abs() } else { 0.0 };
        self.f_lp += alpha * (f - self.f_lp);
        let k = cfg.obs_k;
        let mut max_r: f64 = 0.0;
        for j in 0..d {
            let p = obs.qd_meas[j];
            if !self.obs_init {
                self.obs_int[j] = p;
            }
            let r = k * (p - self.obs_int[j]);
            self.residual[j] = r;
            // integrate
            let drive = obs.tau_meas[j] - obs.gravity[j] + r;
            self.obs_int[j] += drive * dt;
            if r.abs() > max_r {
                max_r = r.abs();
            }
        }
        self.obs_init = true;
        self.residual_lp += alpha * (max_r - self.residual_lp);
    }

    /// Compute torque command from reference and gains with all envelopes.
    pub fn compute(
        &mut self,
        obs: &Observation,
        reference: &Reference,
        kp_t: &[f64; MAX_DOF],
        kd_t: &[f64; MAX_DOF],
        cfg: &SupervisorConfig,
        dt: f64,
        out: &mut ControlCommand,
    ) {
        let d = cfg.dof as usize;
        if !self.initialized_gains {
            for j in 0..d {
                self.kp_prev[j] = kp_t[j];
                self.kd_prev[j] = kd_t[j];
            }
            self.initialized_gains = true;
        }
        let mut tau = [0.0f64; MAX_DOF];
        for j in 0..d {
            // gain rate limits
            let dkp = cfg.dkp_max * dt;
            let dkd = cfg.dkd_max * dt;
            let kp = clamp(kp_t[j], self.kp_prev[j] - dkp, self.kp_prev[j] + dkp);
            let kd = clamp(kd_t[j], self.kd_prev[j] - dkd, self.kd_prev[j] + dkd);
            self.kp_prev[j] = kp;
            self.kd_prev[j] = kd;
            out.kp[j] = kp;
            out.kd[j] = kd;
            let t = obs.gravity[j]
                + reference.tau_ff[j]
                + kp * (reference.q[j] - obs.q_meas[j])
                + kd * (reference.qd[j] - obs.qd_meas[j]);
            tau[j] = t;
        }
        self.apply_limits(&mut tau, obs, cfg, dt);
        for j in 0..d {
            out.tau_cmd[j] = tau[j];
            self.tau_prev[j] = tau[j];
        }
    }

    /// Safe state: pure gravity + active damping.
    pub fn safe(&mut self, obs: &Observation, cfg: &SupervisorConfig, dt: f64, out: &mut ControlCommand) {
        let d = cfg.dof as usize;
        let mut tau = [0.0f64; MAX_DOF];
        for j in 0..d {
            tau[j] = obs.gravity[j] - cfg.kd_safe[j] * obs.qd_meas[j];
            out.kp[j] = 0.0;
            out.kd[j] = cfg.kd_safe[j];
            self.kp_prev[j] = 0.0;
            self.kd_prev[j] = cfg.kd_safe[j];
        }
        self.initialized_gains = true;
        self.apply_limits(&mut tau, obs, cfg, dt);
        for j in 0..d {
            out.tau_cmd[j] = tau[j];
            self.tau_prev[j] = tau[j];
        }
    }

    fn apply_limits(&self, tau: &mut [f64; MAX_DOF], obs: &Observation, cfg: &SupervisorConfig, dt: f64) {
        let d = cfg.dof as usize;
        for j in 0..d {
            let mut t = if tau[j].is_finite() { tau[j] } else { obs.gravity[j] };
            t = clamp(t, -cfg.tau_max[j], cfg.tau_max[j]);
            let dmax = cfg.dtau_max[j] * dt;
            t = clamp(t, self.tau_prev[j] - dmax, self.tau_prev[j] + dmax);
            tau[j] = t;
        }
        // per-cycle mechanical power limit
        let mut p = 0.0;
        for j in 0..d {
            p += (tau[j] * obs.qd_meas[j]).abs();
        }
        if p > cfg.power_max && p > 0.0 {
            let s = cfg.power_max / p;
            for j in 0..d {
                // scale only the non-gravity part would be ideal; scale whole command conservatively
                tau[j] *= s;
            }
        }
    }
}

impl PositionAdapter {
    /// Position-mode safe state: jerk-limited stop-in-place. The stop trajectory
    /// is planned by the supervisor via quintic; here we just hold.
    pub fn hold(&mut self, dof: usize, out: &mut ControlCommand) {
        for j in 0..dof {
            out.q_cmd[j] = self.cmd.q[j];
            out.qd_cmd[j] = self.cmd.qd[j];
            out.qdd_cmd[j] = self.cmd.qdd[j];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quintic_boundary_conditions() {
        let mut p0 = [0.0; MAX_DOF];
        let v0 = [0.5; MAX_DOF];
        let a0 = [0.0; MAX_DOF];
        let p1 = [1.0; MAX_DOF];
        let v1 = [0.0; MAX_DOF];
        let a1 = [0.0; MAX_DOF];
        p0[0] = 0.2;
        let mut qn = Quintic::plan(&p0, &v0, &a0, &p1, &v1, &a1, 2, 0.5);
        let (mut p, mut v, mut a) = ([0.0; MAX_DOF], [0.0; MAX_DOF], [0.0; MAX_DOF]);
        let mut steps = 0;
        while qn.active {
            qn.advance(0.001, 2, &mut p, &mut v, &mut a);
            steps += 1;
        }
        assert_eq!(steps, 500);
        assert!((p[0] - 1.0).abs() < 1e-9);
        assert!((p[1] - 1.0).abs() < 1e-9);
        assert!(v[0].abs() < 1e-9);
        assert!(a[0].abs() < 1e-9);
    }

    #[test]
    fn gains_clamped_and_default() {
        let cfg = SupervisorConfig::generic(ControlMode::Torque, 3);
        let mut c = ActionChunk::default();
        c.has_gains = true;
        c.kp = [1e6; MAX_DOF];
        c.kd = [-5.0; MAX_DOF];
        let (mut kp, mut kd) = ([0.0; MAX_DOF], [0.0; MAX_DOF]);
        resolve_gains(Some(&c), &cfg, &mut kp, &mut kd);
        assert_eq!(kp[0], cfg.kp_max[0]);
        assert_eq!(kd[0], cfg.kd_min[0]);
        c.has_gains = false;
        resolve_gains(Some(&c), &cfg, &mut kp, &mut kd);
        assert_eq!(kp[0], cfg.kp_default[0]);
        assert_eq!(kd[0], cfg.kd_default[0]);
    }
}
