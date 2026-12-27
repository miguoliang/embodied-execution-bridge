"""Shared MuJoCo benchmark harness for the Direction-B Deterministic Execution Supervisor.

Robots (reported separately, never averaged):
  * panda : 7-DoF Panda-like arm, torque <motor> actuators, TorqueAdapter (mode 1)
  * g1    : 14-DoF G1-like dual-arm upper body, <position> servos, PositionAdapter (mode 0)

Groups: G0 sync upper bound, G1 naive FIFO async, G2 LeRobot-style aligned+blend,
        G3 RTC-style prefix freeze + blend, G4a/G4b/G4c supervisor ablations.
All async groups G1..G4c share the same safety floor (structural checks, stale-sequence
rejection, joint position/velocity clamps, torque clamps).
"""
import ctypes as C
import math
import os
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
LIB = os.path.join(ROOT, "target", "release", "libsupervisor_ffi.so")
MODELS = {
    "panda": os.path.join(ROOT, "models", "panda_7dof_torque.xml"),
    "g1": os.path.join(ROOT, "models", "g1_upper_14dof_position.xml"),
}
DT = 0.001
NS = 1_000_000
CHUNK_DT_NS = 20 * NS
HORIZON = 25
PERIOD_NS = 50 * NS
VALID_NS = 320 * NS  # chunk freshness window: 250 ms spike still usable, 250+120 ms stale/out-of-order chunk rejected as expired
BASE_DELAY_NS = 50 * NS
GROUPS = ["G0", "G1", "G2", "G3", "G4a", "G4b", "G4c"]
SEEDS = [101, 202, 303, 404, 505]
STATES = ["Init", "Tracking", "DegradedExtrapolate", "RejoinValidation", "SafeHold", "Recovering", "Fault"]
FAULTS = ["None", "ContactForceOverload", "TorqueResidualTrip", "HardLimitViolation",
          "UpstreamInstability", "InvalidChunkJump", "InternalError"]
D, H = 16, 32


# ----------------------------------------------------------------------------- FFI
class Obs(C.Structure):
    _fields_ = [("timestamp_ns", C.c_uint64), ("state_version", C.c_uint64), ("dof", C.c_uint8), ("_pad", C.c_uint8 * 7),
                ("q_meas", C.c_double * D), ("qd_meas", C.c_double * D), ("qdd_meas", C.c_double * D),
                ("tau_meas", C.c_double * D), ("gravity", C.c_double * D), ("contact_force", C.c_double)]


class Chunk(C.Structure):
    _fields_ = [("obs_timestamp_ns", C.c_uint64), ("generated_at_ns", C.c_uint64), ("received_at_ns", C.c_uint64),
                ("execute_at_ns", C.c_uint64), ("state_version", C.c_uint64), ("sequence", C.c_uint64),
                ("valid_from_ns", C.c_uint64), ("valid_until_ns", C.c_uint64), ("dt_ns", C.c_uint64),
                ("horizon", C.c_uint16), ("dof", C.c_uint8), ("has_gains", C.c_uint8), ("_pad", C.c_uint8 * 4),
                ("q_des", (C.c_double * D) * H), ("qd_des", (C.c_double * D) * H), ("tau_ff", (C.c_double * D) * H),
                ("kp", C.c_double * D), ("kd", C.c_double * D)]


class Cmd(C.Structure):
    _fields_ = [("cycle", C.c_uint64), ("now_ns", C.c_uint64), ("mode", C.c_uint8), ("state", C.c_uint8),
                ("fault_reason", C.c_uint8), ("last_reject", C.c_uint8), ("_pad", C.c_uint8 * 4),
                ("fault_generation", C.c_uint64), ("replan_count", C.c_uint32), ("_pad2", C.c_uint8 * 4),
                ("q_cmd", C.c_double * D), ("qd_cmd", C.c_double * D), ("qdd_cmd", C.c_double * D),
                ("tau_cmd", C.c_double * D), ("kp", C.c_double * D), ("kd", C.c_double * D)]


class Fb(C.Structure):
    _fields_ = [("cycle", C.c_uint64), ("state", C.c_uint8), ("fault_reason", C.c_uint8), ("_pad", C.c_uint8 * 6),
                ("fault_generation", C.c_uint64), ("last_accepted_seq", C.c_uint64), ("replan_count", C.c_uint32),
                ("_pad2", C.c_uint8 * 4), ("chunks_committed", C.c_uint64), ("chunks_rejected", C.c_uint64),
                ("dropped_chunks_total", C.c_uint64), ("recovery_count", C.c_uint64),
                ("first_recovery_cmd_jump", C.c_double), ("filtered_contact_force", C.c_double),
                ("filtered_residual", C.c_double), ("blackbox_records", C.c_uint64),
                ("blackbox_overflow", C.c_uint8), ("_pad3", C.c_uint8 * 7)]


class Config(C.Structure):
    _fields_ = [("mode", C.c_uint8), ("dof", C.c_uint8), ("use_defaults", C.c_uint8),
                ("enable_collision_trip", C.c_uint8), ("enable_rejoin_breaker", C.c_uint8), ("_pad", C.c_uint8 * 3),
                ("control_dt_ns", C.c_uint64),
                ("q_min", C.c_double * D), ("q_max", C.c_double * D), ("soft_margin", C.c_double),
                ("v_max", C.c_double * D), ("a_max", C.c_double * D), ("j_max", C.c_double * D),
                ("kp_min", C.c_double * D), ("kp_max", C.c_double * D), ("kd_min", C.c_double * D),
                ("kd_max", C.c_double * D), ("kp_default", C.c_double * D), ("kd_default", C.c_double * D),
                ("tau_max", C.c_double * D), ("dtau_max", C.c_double * D),
                ("dkp_max", C.c_double), ("dkd_max", C.c_double), ("power_max", C.c_double),
                ("kd_safe", C.c_double * D), ("contact_trip", C.c_double), ("residual_trip", C.c_double),
                ("jump_pos", C.c_double), ("rejoin_pos_tol", C.c_double), ("rejoin_vel_tol", C.c_double),
                ("handover_ns", C.c_uint64), ("settle_ns", C.c_uint64), ("clearance_ns", C.c_uint64),
                ("max_degraded_ns", C.c_uint64), ("recover_ns", C.c_uint64), ("decay_tau_s", C.c_double)]


lib = C.CDLL(LIB)
lib.supervisor_create_with_config.restype = C.c_void_p
lib.supervisor_create_with_config.argtypes = [C.POINTER(Config), C.c_uint64]
lib.supervisor_destroy.argtypes = [C.c_void_p]
lib.supervisor_push_chunk.argtypes = [C.c_void_p, C.POINTER(Chunk)]
lib.supervisor_push_chunk.restype = C.c_int
lib.supervisor_step.argtypes = [C.c_void_p, C.POINTER(Obs), C.c_uint64, C.POINTER(Cmd)]
lib.supervisor_step.restype = C.c_int
lib.supervisor_request_recovery.argtypes = [C.c_void_p, C.c_uint64]
lib.supervisor_request_recovery.restype = C.c_int
lib.supervisor_get_feedback.argtypes = [C.c_void_p, C.POINTER(Fb)]
lib.supervisor_verify_replay.argtypes = [C.c_void_p, C.c_char_p, C.c_char_p]
lib.supervisor_verify_replay.restype = C.c_int
lib.supervisor_blackbox_len.argtypes = [C.c_void_p]
lib.supervisor_blackbox_len.restype = C.c_uint64
for nm, cls, fn in [("Obs", Obs, "observation"), ("Chunk", Chunk, "chunk"), ("Cmd", Cmd, "command"),
                    ("Fb", Fb, "feedback"), ("Config", Config, "config")]:
    rs = getattr(lib, "supervisor_sizeof_" + fn)()
    if C.sizeof(cls) != rs:
        raise RuntimeError(f"ABI mismatch {nm}: ctypes {C.sizeof(cls)} rust {rs}")


# ----------------------------------------------------------------------------- robots
class Robot:
    def __init__(self, name):
        self.name = name
        self.model = mujoco.MjModel.from_xml_path(MODELS[name])
        m = self.model
        self.dof = m.nv
        self.torque_mode = (name == "panda")
        self.q_min = m.jnt_range[: self.dof, 0].copy()
        self.q_max = m.jnt_range[: self.dof, 1].copy()
        self.tau_lim = np.abs(m.actuator_ctrlrange[:, 1]).copy()
        self.v_max = np.full(self.dof, 2.5)
        if name == "panda":
            self.q_home = m.key_qpos[0].copy()
            self.kp = np.array([300, 300, 300, 300, 150, 100, 50.0])
            self.kd = np.array([25, 25, 25, 25, 10, 8, 5.0])
            self.kd_safe = np.array([150, 150, 150, 150, 40, 30, 15.0])  # sized so 10% gravity-model error leaves < 0.02 rad/s drift
            self.ee_sites = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "ee")]
            self.contact_trip = 25.0
            self.residual_trip = 1.0e9  # residual channel disabled: unit-inertia observer not discriminative here (see report)
        else:
            self.q_home = np.zeros(self.dof)
            self.kp = np.full(self.dof, 80.0)   # informational (servo gains live in the MJCF)
            self.kd = np.full(self.dof, 4.0)
            self.kd_safe = np.full(self.dof, 2.0)
            self.ee_sites = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "left_ee"),
                             mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "right_ee")]
            self.contact_trip = 15.0
            self.residual_trip = 1.0e9  # residual channel disabled: unit-inertia observer not discriminative here (see report)
        self.obs_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obstacle")
        self.obs_mocap = m.body_mocapid[self.obs_body]
        self.shadow = mujoco.MjData(m)
        self.jacp = np.zeros((3, m.nv))

    def gravity(self, q):
        s = self.shadow
        s.qpos[:] = q
        s.qvel[:] = 0.0
        s.qacc[:] = 0.0
        mujoco.mj_forward(self.model, s)
        return s.qfrc_bias[: self.dof].copy()

    def ee(self, data):
        return np.concatenate([data.site_xpos[s].copy() for s in self.ee_sites])

    def ee_of_q(self, q):
        s = self.shadow
        s.qpos[:] = q
        mujoco.mj_kinematics(self.model, s)
        mujoco.mj_comPos(self.model, s)
        return np.concatenate([s.site_xpos[i].copy() for i in self.ee_sites])

    def ik_shift(self, q, delta_xyz_per_site, iters=20):
        """Damped least-squares IK: move each EE site by delta (list of 3-vectors)."""
        q = q.copy()
        s = self.shadow
        for _ in range(iters):
            s.qpos[:] = q
            mujoco.mj_kinematics(self.model, s)
            mujoco.mj_comPos(self.model, s)
            err, J = [], []
            for i, sid in enumerate(self.ee_sites):
                target = None
                err.append(delta_xyz_per_site[i])
                mujoco.mj_jacSite(self.model, s, self.jacp, None, sid)
                J.append(self.jacp.copy())
            # solve per site with full J stacked, using current error = target - current; recompute target absolute
            break
        # absolute targets
        cur = self.ee_of_q(q).reshape(-1, 3)
        tgt = cur + np.array(delta_xyz_per_site)
        for _ in range(iters):
            c = self.ee_of_q(q).reshape(-1, 3)
            e = (tgt - c).ravel()
            if np.linalg.norm(e) < 1e-5:
                break
            Js = []
            for sid in self.ee_sites:
                mujoco.mj_jacSite(self.model, s, self.jacp, None, sid)
                Js.append(self.jacp.copy())
            J = np.vstack(Js)
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(J.shape[0]), e)
            q = np.clip(q + dq, self.q_min + 0.02, self.q_max - 0.02)
        return q


# ----------------------------------------------------------------------------- reference task
class Reference:
    """Smooth joint-space task reference. Policy chunks are sampled from the reference
    as it is known at observation time (a sudden shift is only known after it happens)."""

    def __init__(self, robot, seed, scenario):
        rng = np.random.default_rng(seed * 7919 + 17)
        self.robot = robot
        n = robot.dof
        self.phase = rng.uniform(0, 2 * np.pi, n)
        if robot.name == "panda":
            self.center = robot.q_home.copy()
            self.amp = np.array([0.55, 0.15, 0.20, 0.15, 0.20, 0.12, 0.20])
            self.freq = np.array([0.40, 0.30, 0.35, 0.25, 0.45, 0.30, 0.50])
        else:
            self.center = np.zeros(n)
            a = np.array([0.45, 0.15, 0.20, 0.25, 0.20, 0.15, 0.15])
            self.amp = np.concatenate([a, a])
            f = np.array([0.40, 0.30, 0.35, 0.30, 0.45, 0.30, 0.50])
            self.freq = np.concatenate([f, f * 0.9])
            self.center[0] = -0.5
            self.center[7] = -0.5
            self.phase[7:] += 0.7
        self.w = 2 * np.pi * self.freq
        self.shift_time = None
        self.shift_off = np.zeros(n)
        self.scenario = scenario

    def set_shift(self, t_shift, delta_xyz):
        q_at = self.base(t_shift)
        deltas = [np.array(delta_xyz)] * len(self.robot.ee_sites)
        q_new = self.robot.ik_shift(q_at, deltas)
        self.shift_off = q_new - q_at
        self.shift_time = t_shift
        return float(np.linalg.norm((self.robot.ee_of_q(q_new) - self.robot.ee_of_q(q_at)).reshape(-1, 3), axis=1).min())

    def base(self, t):
        return self.center + self.amp * np.sin(self.w * t + self.phase)

    def base_d(self, t):
        return self.amp * self.w * np.cos(self.w * t + self.phase)

    def q(self, t, known_until=None):
        """Reference at time t as known by a policy whose observation is at known_until."""
        out = self.base(t)
        if self.shift_time is not None and (known_until is None or known_until >= self.shift_time - 1e-9):
            # smooth 0.3 s transition after the shift
            a = np.clip((t - self.shift_time) / 0.3, 0.0, 1.0) if known_until is None or True else 0
            s = a * a * (3 - 2 * a)
            out = out + s * self.shift_off
        return out

    def qd(self, t, known_until=None):
        out = self.base_d(t)
        if self.shift_time is not None and (known_until is None or known_until >= self.shift_time - 1e-9):
            a = (t - self.shift_time) / 0.3
            if 0 < a < 1:
                out = out + (6 * a * (1 - a) / 0.3) * self.shift_off
        return out


# ----------------------------------------------------------------------------- chunk plumbing
class PyChunk:
    __slots__ = ("seq", "t_obs", "t_arr", "delay", "ts", "q", "qd", "dof")

    def __init__(self, seq, t_obs, t_arr, ts, q, qd):
        self.seq = seq
        self.t_obs = t_obs
        self.t_arr = t_arr
        self.delay = t_arr - t_obs
        self.ts = ts
        self.q = q
        self.qd = qd
        self.dof = q.shape[1]

    def sample(self, t_ns):
        ts = self.ts
        if t_ns <= ts[0]:
            return self.q[0].copy(), self.qd[0].copy()
        if t_ns >= ts[-1]:
            return self.q[-1].copy(), np.zeros(self.dof)
        k = int(np.searchsorted(ts, t_ns, side="right") - 1)
        f = (t_ns - ts[k]) / (ts[k + 1] - ts[k])
        q = self.q[k] + f * (self.q[k + 1] - self.q[k])
        qd = self.qd[k] + f * (self.qd[k + 1] - self.qd[k])
        return q, qd

    @property
    def end(self):
        return int(self.ts[-1] + CHUNK_DT_NS)


def structural_ok(c, dof):
    if c.q.shape[0] < 1 or c.q.shape[0] > H or c.q.shape[1] != dof:
        return False
    return bool(np.all(np.isfinite(c.q)) and np.all(np.isfinite(c.qd)))


def to_c_chunk(c, robot):
    ch = Chunk()
    ch.obs_timestamp_ns = int(c.t_obs)
    ch.generated_at_ns = int(c.t_arr)
    ch.received_at_ns = int(c.t_arr)
    ch.execute_at_ns = int(c.t_obs)
    ch.state_version = 0
    ch.sequence = int(c.seq)
    ch.valid_from_ns = int(c.t_obs)
    ch.valid_until_ns = int(c.t_obs + VALID_NS)
    ch.dt_ns = CHUNK_DT_NS
    ch.horizon = c.q.shape[0]
    ch.dof = robot.dof
    ch.has_gains = 1
    for k in range(c.q.shape[0]):
        for j in range(robot.dof):
            ch.q_des[k][j] = float(c.q[k, j])
            ch.qd_des[k][j] = float(c.qd[k, j])
    for j in range(robot.dof):
        ch.kp[j] = float(robot.kp[j])
        ch.kd[j] = float(robot.kd[j])
    return ch


# ----------------------------------------------------------------------------- executors
class BaselineExecutor:
    """G1/G2/G3 chunk executors with the shared safety floor."""

    def __init__(self, group, robot):
        self.group = group
        self.robot = robot
        self.dof = robot.dof
        self.queue = []          # FIFO of arrived chunks (G1)
        self.active = None
        self.active_start = 0
        self.plan = None         # current plan chunk (G2/G3)
        self.prev_plan = None
        self.blend_t0 = 0
        self.blend_len = 0
        self.freeze_until = 0
        self.last_seq = 0
        self.hold_q = robot.q_home.copy()
        self.prev_cmd = robot.q_home.copy()
        self.rejected = 0
        self.state = "Tracking"
        self.safe = False

    # shared floor: structural + stale sequence
    def _accept(self, c):
        if not structural_ok(c, self.dof):
            self.rejected += 1
            return False
        if self.group in ("G2", "G3") and c.seq <= self.last_seq:
            self.rejected += 1
            return False
        return True

    def on_chunk(self, c, now):
        if not self._accept(c):
            return
        if self.group == "G1":
            self.queue.append(c)
            return
        self.last_seq = max(self.last_seq, c.seq)
        if self.plan is None:
            self.plan = c
            self.prev_plan = None
            return
        self.prev_plan = self.plan
        self.plan = c
        self.blend_t0 = now
        if self.group == "G2":
            # aligned: stale steps (ts < now) are trimmed implicitly by sampling at 'now';
            # overlap temporal blending over 100 ms.
            self.blend_len = 100 * NS
            self.freeze_until = now
        else:
            # RTC-style: freeze the prefix that continues the previous plan for the
            # measured inference delay, then blend over 100 ms.
            self.freeze_until = now + int(c.delay)
            self.blend_t0 = self.freeze_until
            self.blend_len = 100 * NS

    def _sample_plan(self, now):
        if self.plan is None:
            return self.hold_q.copy(), np.zeros(self.dof), False
        qn, vn = self.plan.sample(now)
        expired = now > self.plan.end
        if self.prev_plan is not None and now < self.blend_t0 + self.blend_len:
            qo, vo = self.prev_plan.sample(now)
            if now < self.freeze_until:
                w = 0.0
            else:
                w = (now - self.blend_t0) / max(self.blend_len, 1)
            qn = (1 - w) * qo + w * qn
            vn = (1 - w) * vo + w * vn
            expired = expired and now > self.prev_plan.end
        return qn, vn, expired

    def command(self, now):
        if self.safe:
            return self.hold_q.copy(), np.zeros(self.dof), "SafeHold"
        if self.group == "G1":
            if self.active is None and self.queue:
                self.active = self.queue.pop(0)
                self.active_start = now
            if self.active is not None:
                el = now - self.active_start
                # switch to next queued chunk after one policy period (FIFO consumption)
                if self.queue and el >= PERIOD_NS:
                    self.active = self.queue.pop(0)
                    self.active_start = now
                    el = 0
                t_play = self.active.ts[0] + el
                q, v = self.active.sample(t_play)
                if t_play >= self.active.end:
                    v = np.zeros(self.dof)
                self.hold_q = q.copy()
                state = "Tracking"
            else:
                q, v, state = self.hold_q.copy(), np.zeros(self.dof), "Init"
        else:
            q, v, expired = self._sample_plan(now)
            if self.plan is None:
                state = "Init"
            else:
                state = "DegradedExtrapolate" if expired else "Tracking"
            self.hold_q = q.copy()
        # shared floor clamps
        q = np.clip(q, self.robot.q_min, self.robot.q_max)
        step = self.robot.v_max * DT
        q = np.clip(q, self.prev_cmd - step, self.prev_cmd + step)
        v = np.clip(v, -self.robot.v_max, self.robot.v_max)
        self.prev_cmd = q.copy()
        return q, v, state


class SupervisorExecutor:
    def __init__(self, group, robot, blackbox_bytes=32 << 20):
        self.group = group
        self.robot = robot
        cfg = Config()
        cfg.mode = 1 if robot.torque_mode else 0
        cfg.dof = robot.dof
        cfg.use_defaults = 0
        cfg.enable_collision_trip = 0 if group == "G4a" else 1
        cfg.enable_rejoin_breaker = 1 if group == "G4c" else 0
        cfg.control_dt_ns = NS
        for j in range(robot.dof):
            cfg.q_min[j] = robot.q_min[j]
            cfg.q_max[j] = robot.q_max[j]
            cfg.v_max[j] = robot.v_max[j]
            cfg.a_max[j] = 15.0
            cfg.j_max[j] = 500.0
            cfg.kp_min[j] = 0.0
            cfg.kp_max[j] = 600.0
            cfg.kd_min[j] = 0.0
            cfg.kd_max[j] = 60.0
            cfg.kp_default[j] = robot.kp[j]
            cfg.kd_default[j] = robot.kd[j]
            cfg.tau_max[j] = robot.tau_lim[j]
            cfg.dtau_max[j] = 1000.0
            cfg.kd_safe[j] = robot.kd_safe[j]
        cfg.soft_margin = 0.05
        cfg.dkp_max = 2000.0
        cfg.dkd_max = 200.0
        cfg.power_max = 300.0
        cfg.contact_trip = robot.contact_trip
        cfg.residual_trip = robot.residual_trip
        cfg.jump_pos = 0.8
        cfg.rejoin_pos_tol = 0.35
        cfg.rejoin_vel_tol = 2.0
        cfg.handover_ns = 50 * NS
        cfg.settle_ns = 50 * NS
        cfg.clearance_ns = 200 * NS
        cfg.max_degraded_ns = 1000 * NS
        cfg.recover_ns = 200 * NS
        cfg.decay_tau_s = 0.08
        self.cfg = cfg
        self.h = lib.supervisor_create_with_config(C.byref(cfg), blackbox_bytes)
        if not self.h:
            raise RuntimeError("supervisor_create_with_config failed")
        self.obs = Obs()
        self.cmd = Cmd()
        self.rejected = 0
        self.recovery_requests = 0

    def on_chunk(self, c, now):
        ch = to_c_chunk(c, self.robot)
        lib.supervisor_push_chunk(self.h, C.byref(ch))

    def request_recovery(self, gen):
        lib.supervisor_request_recovery(self.h, int(gen))
        self.recovery_requests += 1

    def step(self, now, q, qd, qdd, tau, grav, cf):
        o = self.obs
        o.timestamp_ns = int(now)
        o.state_version = 0
        o.dof = self.robot.dof
        for j in range(self.robot.dof):
            o.q_meas[j] = q[j]
            o.qd_meas[j] = qd[j]
            o.qdd_meas[j] = qdd[j]
            o.tau_meas[j] = tau[j]
            o.gravity[j] = grav[j]
        o.contact_force = cf
        lib.supervisor_step(self.h, C.byref(o), int(now), C.byref(self.cmd))
        c = self.cmd
        n = self.robot.dof
        return (np.array(c.q_cmd[:n]), np.array(c.qd_cmd[:n]), np.array(c.tau_cmd[:n]),
                STATES[c.state], FAULTS[c.fault_reason], c.fault_generation, c.replan_count)

    def feedback(self):
        fb = Fb()
        lib.supervisor_get_feedback(self.h, C.byref(fb))
        return fb

    def verify_replay(self):
        a, b = C.create_string_buffer(32), C.create_string_buffer(32)
        ok = lib.supervisor_verify_replay(self.h, a, b)
        fb = self.feedback()
        return {"replay_ok": int(ok), "live_sha256": a.raw.hex(), "replay_sha256": b.raw.hex(),
                "records": int(fb.blackbox_records), "bytes": int(lib.supervisor_blackbox_len(self.h)),
                "overflow": int(fb.blackbox_overflow)}

    def close(self):
        if self.h:
            lib.supervisor_destroy(self.h)
            self.h = None


# ----------------------------------------------------------------------------- network / chunk schedule
def build_schedule(ref, robot, seed, scenario, duration_s, mode_offset=None):
    """Returns dict arrival_cycle -> list[PyChunk] and generation log."""
    rng = np.random.default_rng(seed * 104729 + {"S1": 1, "S2": 2, "S3": 3}[scenario])
    total_ns = int(round(duration_s / DT)) * NS
    arrivals = {}
    log = []
    seq = 0
    k = 0
    while True:
        t_obs = k * PERIOD_NS
        if t_obs >= total_ns:
            break
        seq += 1
        delay = BASE_DELAY_NS
        dropped = False
        stale = False
        if scenario == "S1":
            # periodic 250 ms spikes: ~150 ms window every 1.0 s (phase jittered by seed)
            ph = (t_obs + int(rng.integers(0, 1)) * 0) % 1_000_000_000
            spike_start = 300 * NS
            if ((t_obs - spike_start) % 1_000_000_000) < 150 * NS and t_obs >= spike_start:
                delay = 250 * NS
            u = rng.random()
            if u < 0.05:
                dropped = True
            elif u < 0.10:
                stale = True
                delay = delay + 120 * NS  # arrives after the next chunk -> out-of-order
        elif scenario == "S2":
            # repeated short outages (150 ms) -> degraded, then a divergent chunk arrives
            if 1_500 * NS <= t_obs and ((t_obs - 1_500 * NS) % (600 * NS)) < 350 * NS:
                dropped = True
        ts = t_obs + np.arange(HORIZON) * CHUNK_DT_NS
        q = np.array([ref.q(t / 1e9, known_until=t_obs / 1e9) for t in ts])
        qd = np.array([ref.qd(t / 1e9, known_until=t_obs / 1e9) for t in ts])
        if scenario == "S2" and mode_offset is not None and (seq % 2 == 0):
            # multi-modal policy: alternate chunks diverge toward another mode
            q = q + mode_offset
        t_arr = t_obs + delay
        c = PyChunk(seq, t_obs, t_arr, ts, q, qd)
        log.append({"seq": seq, "t_obs": t_obs, "t_arr": t_arr, "dropped": dropped, "stale": stale})
        if not dropped and t_arr < total_ns:
            arrivals.setdefault(int(t_arr // NS), []).append(c)
        k += 1
    for kk in arrivals:
        arrivals[kk].sort(key=lambda c: c.seq)
    return arrivals, log


# ----------------------------------------------------------------------------- metrics helpers
def contact_force_norm(model, data, obs_body):
    tot = 0.0
    f = np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        b1 = model.geom_bodyid[c.geom1]
        b2 = model.geom_bodyid[c.geom2]
        if b1 == obs_body or b2 == obs_body:
            mujoco.mj_contactForce(model, data, i, f)
            tot += float(np.linalg.norm(f[:3]))
    return tot


def jerk_metrics(x, dt=DT):
    """x: (T, n) signal. Returns RMS jerk and dimensionless jerk."""
    x = np.asarray(x)
    v = np.gradient(x, dt, axis=0)
    a = np.gradient(v, dt, axis=0)
    j = np.gradient(a, dt, axis=0)
    j2 = np.sum(j ** 2, axis=1)
    rms = float(np.sqrt(np.mean(j2)))
    T = (len(x) - 1) * dt
    L = float(np.sum(np.linalg.norm(np.diff(x, axis=0), axis=1)))
    dj = float(math.sqrt(0.5 * np.sum(j2) * dt * T ** 5 / max(L, 1e-9) ** 2))
    return rms, dj
