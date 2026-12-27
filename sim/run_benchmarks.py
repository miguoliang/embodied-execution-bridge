"""Run the 7-group x 3-scenario x 5-seed dual-morphology MuJoCo benchmark."""
import json
import os
import sys
import time
import numpy as np
import mujoco

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_common import *  # noqa

RESULTS = os.path.join(ROOT, "results")
DUR = {"S1": 6.0, "S2": 6.0, "S3": 6.0}
WARMUP_S = 0.5
STOP_QD = 0.02


def _geom_clearance(robot, d, q, pos, og):
    d.qpos[:robot.dof] = q
    d.mocap_pos[robot.obs_mocap] = pos
    mujoco.mj_kinematics(robot.model, d)
    best = 1.0
    for g in range(robot.model.ngeom):
        if g == og or robot.model.geom_bodyid[g] == 0:
            continue
        best = min(best, mujoco.mj_geomDistance(robot.model, d, og, g, 1.0, None))
    return best


def place_obstacle(robot, ref):
    """Put the obstacle sphere centred on a future EE reference point (2.55-3.9 s) chosen so
    that the whole arm stays clear of it at every reference pose before 2.5 s,
    i.e. inserting it at 2.5 s never spawns it inside the robot."""
    d = mujoco.MjData(robot.model)
    og = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_GEOM, "obstacle_geom")
    qs = {k: ref.q(k * DT) for k in range(0, 6000, 25)}
    best = None
    for kc in range(2550, 3900, 25):
        c = robot.ee_of_q(ref.q(kc * DT)).reshape(-1, 3)[0]
        clr = min(_geom_clearance(robot, d, qs[k], c, og) for k in range(0, 2500, 25))
        if best is None or clr > best[1]:
            best = (kc, clr, c)
    d.mocap_pos[robot.obs_mocap] = [3, 3, 3]
    return best[2], best[0] * DT


def make_ref(robot, seed, scenario):
    ref = Reference(robot, seed, scenario)
    shift_mm = None
    if scenario == "S2":
        if robot.name == "panda":
            delta = [0.0, 0.15, 0.0]
        else:
            delta = [0.0, 0.0, 0.15]
        t_shift = 3.0
        shift_mm = ref.set_shift(t_shift, delta) * 1000
    return ref, shift_mm


def mode_offset_for(robot):
    off = np.zeros(robot.dof)
    if robot.name == "panda":
        off[0] = 0.45
        off[2] = -0.20
    else:
        off[1] = 0.20
        off[8] = -0.20
    return off


def run_one(robot_name, group, scenario, seed, record=False):
    robot = Robot(robot_name)
    m = robot.model
    d = mujoco.MjData(m)
    n = robot.dof
    ref, shift_mm = make_ref(robot, seed, scenario)
    q_start = np.clip(ref.q(0.0), robot.q_min + 0.05, robot.q_max - 0.05)
    robot.q_home = q_start.copy()  # executors hold the start pose until the first chunk
    d.qpos[:n] = q_start
    if not robot.torque_mode:
        d.ctrl[:n] = q_start
    mujoco.mj_forward(m, d)
    arrivals, netlog = build_schedule(ref, robot, seed, scenario, DUR[scenario],
                                      mode_offset_for(robot) if scenario == "S2" else None)
    # gravity model error for torque mode: per-joint +/-10%
    grng = np.random.default_rng(seed * 31 + 5)
    gscale = 1.0 + grng.choice([-0.10, 0.10], size=n)

    if group.startswith("G4"):
        ex = SupervisorExecutor(group, robot)
    elif group == "G0":
        ex = None
    else:
        ex = BaselineExecutor(group, robot)

    N = int(round(DUR[scenario] / DT))
    log = {k: [] for k in ["t", "q", "qd", "qref", "eeref", "ee", "cmd_q", "cmd_tau", "state", "fault",
                           "contact", "replan"]}
    prev_qd = d.qvel[:n].copy()
    base_prev_cmd = robot.q_home.copy()
    base_safe = False
    base_safe_q = None
    # S3 timing
    t_obs_in = 2.5
    t_obs_clear = 4.0
    obstacle_pos = None
    if scenario == "S3":
        obstacle_pos, obstacle_cand_t = place_obstacle(robot, ref)
    first_contact_k = None
    detect_k = None
    safe_since = None
    recovery_issued = []
    cleared = False
    fault_gen_seen = 0
    stop_k = None
    abort_k = None

    for k in range(N):
        now = k * NS
        t = k * DT
        # obstacle schedule
        if scenario == "S3":
            if t_obs_in <= t < t_obs_clear:
                d.mocap_pos[robot.obs_mocap] = obstacle_pos
            else:
                d.mocap_pos[robot.obs_mocap] = [3, 3, 3]
            if t >= t_obs_clear:
                cleared = True
        # deliver chunks
        for c in arrivals.get(k, []):
            if ex is not None:
                ex.on_chunk(c, now)
        q = d.qpos[:n].copy()
        qd = d.qvel[:n].copy()
        qdd = (qd - prev_qd) / DT
        prev_qd = qd.copy()
        cf = contact_force_norm(m, d, robot.obs_body)
        g_true = robot.gravity(q) if robot.torque_mode else np.zeros(n)
        g_est = g_true * gscale

        if scenario == "S3" and cf > 1.0 and first_contact_k is None and t >= t_obs_in:
            first_contact_k = k

        if group == "G0":
            qc = ref.q(t)
            vc = ref.qd(t)
            step = robot.v_max * DT
            qc = np.clip(qc, base_prev_cmd - step, base_prev_cmd + step)
            base_prev_cmd = qc.copy()
            state, fault, gen, replan = "Tracking", "None", 0, 0
            if robot.torque_mode:
                tau = g_est + robot.kp * (qc - q) + robot.kd * (vc - qd)
                tau = np.clip(tau, -robot.tau_lim, robot.tau_lim)
                d.ctrl[:n] = tau
            else:
                d.ctrl[:n] = qc
                tau = d.qfrc_actuator[:n].copy()
        elif group.startswith("G4"):
            # recovery: after obstacle cleared (S3) or after upstream latch (S2), keep requesting
            if ex.cmd.fault_generation != fault_gen_seen:
                fault_gen_seen = ex.cmd.fault_generation
            if scenario in ("S2", "S3") and STATES[ex.cmd.state] == "SafeHold":
                if scenario == "S3" and cleared and t >= t_obs_clear + 0.3:
                    ex.request_recovery(ex.cmd.fault_generation)
                    recovery_issued.append(k)
                elif scenario == "S2":
                    ex.request_recovery(ex.cmd.fault_generation)
                    recovery_issued.append(k)
            qc, vc, tau_cmd, state, fault, gen, replan = ex.step(now, q, qd, qdd, d.qfrc_actuator[:n].copy(), g_est, cf)
            if state == "SafeHold" and detect_k is None and scenario == "S3" and first_contact_k is not None:
                detect_k = k
            if robot.torque_mode:
                tau = np.clip(tau_cmd, -robot.tau_lim, robot.tau_lim)
                d.ctrl[:n] = tau
            else:
                d.ctrl[:n] = np.clip(qc, robot.q_min, robot.q_max)
                tau = None
        else:
            # baselines: shared floor only. In S3 baselines have no collision reaction.
            qc, vc, state = ex.command(now)
            fault, gen, replan = "None", 0, 0
            if robot.torque_mode:
                tau = g_est + robot.kp * (qc - q) + robot.kd * (vc - qd)
                tau = np.clip(tau, -robot.tau_lim, robot.tau_lim)
                d.ctrl[:n] = tau
            else:
                d.ctrl[:n] = qc
                tau = None
        mujoco.mj_step(m, d)
        if tau is None or not robot.torque_mode:
            tau_log = d.qfrc_actuator[:n].copy()
        else:
            tau_log = np.array(d.ctrl[:n])
        log["t"].append(t)
        log["q"].append(d.qpos[:n].copy())
        log["qd"].append(d.qvel[:n].copy())
        log["qref"].append(ref.q(t))
        log["eeref"].append(robot.ee_of_q(ref.q(t)))
        log["ee"].append(robot.ee(d))
        log["cmd_q"].append(np.array(qc))
        log["cmd_tau"].append(tau_log)
        log["state"].append(state)
        log["fault"].append(fault)
        log["contact"].append(contact_force_norm(m, d, robot.obs_body))
        log["replan"].append(int(replan))

    L = {k: np.array(v) for k, v in log.items() if k not in ("state", "fault")}
    states = log["state"]
    faults = log["fault"]
    w = int(WARMUP_S / DT)
    err = L["q"][w:] - L["qref"][w:]
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ee_err = (L["ee"][w:] - L["eeref"][w:]).reshape(len(L["ee"]) - w, -1, 3)
    ee_rmse = float(np.sqrt(np.mean(np.sum(ee_err ** 2, axis=2))))
    jrms, dj = jerk_metrics(L["ee"][w:])
    # command jerk (joint command)
    cj, _ = jerk_metrics(L["cmd_q"][w:])
    qd_inf_max = float(np.max(np.abs(L["qd"][w:])))
    out = {
        "robot": robot_name, "group": group, "scenario": scenario, "seed": seed,
        "tracking_rmse_rad": rmse, "ee_rmse_m": ee_rmse,
        "ee_jerk_rms": jrms, "ee_dimensionless_jerk": dj, "cmd_joint_jerk_rms": cj,
        "max_abs_qd": qd_inf_max,
        "peak_contact_force_N": float(np.max(L["contact"])),
        "gravity_scale": gscale.tolist() if robot.torque_mode else None,
        "shift_mm": shift_mm,
        "states_seen": sorted(set(states)),
        "faults_seen": sorted(set(faults) - {"None"}),
        "safehold_entries": int(sum(1 for i in range(1, N) if states[i] == "SafeHold" and states[i - 1] != "SafeHold")),
        "max_replan_count": int(np.max(L["replan"])),
    }
    if ex is not None and not group.startswith("G4"):
        out["baseline_rejected_chunks"] = ex.rejected
    if group.startswith("G4"):
        fb = ex.feedback()
        out["chunks_committed"] = int(fb.chunks_committed)
        out["chunks_rejected"] = int(fb.chunks_rejected)
        out["recovery_count"] = int(fb.recovery_count)
        out["first_recovery_cmd_jump"] = float(fb.first_recovery_cmd_jump)
        out["replay"] = ex.verify_replay()
        ex.close()

    if scenario == "S3":
        contact = L["contact"]
        qdinf = np.max(np.abs(L["qd"]), axis=1)
        if first_contact_k is not None:
            out["first_contact_ms"] = first_contact_k * DT * 1000
            # detection: first SafeHold at/after contact (supervisor) ; baselines never detect
            det = None
            for i in range(first_contact_k, N):
                if states[i] == "SafeHold":
                    det = i
                    break
            out["detection_latency_ms"] = None if det is None else (det - first_contact_k) * DT * 1000
            # time to stop: first time after contact where |qd|inf < 0.02 and stays below for 50 ms,
            # before obstacle clears
            stop = None
            kend = int(t_obs_clear / DT)
            for i in range(first_contact_k, kend):
                if np.all(qdinf[i:i + 50] < STOP_QD):
                    stop = i
                    break
            if stop is not None:
                out["time_to_stop_ms"] = (stop - first_contact_k) * DT * 1000
                out["stop_distance_rad"] = float(np.linalg.norm(L["q"][stop] - L["q"][first_contact_k]))
                ee_a = L["ee"][first_contact_k].reshape(-1, 3)
                ee_b = L["ee"][stop].reshape(-1, 3)
                out["stop_distance_mm"] = float(np.max(np.linalg.norm(ee_b - ee_a, axis=1)) * 1000)
            else:
                out["time_to_stop_ms"] = None
                out["stop_distance_rad"] = None
                out["stop_distance_mm"] = None
                out["qd_inf_at_clear"] = float(qdinf[kend - 1])
            # safe-state peak torque after detection (or after contact for baselines) until clear
            s0 = det if det is not None else first_contact_k
            out["safe_state_peak_torque_Nm"] = float(np.max(np.abs(L["cmd_tau"][s0:kend])))
            out["peak_contact_after_contact_N"] = float(np.max(contact[first_contact_k:kend]))
            # oscillation check: count sign changes of contact-force slope after peak, and
            # number of contact loss/regain events
            seg = contact[first_contact_k:kend]
            pk = int(np.argmax(seg))
            after = seg[pk:]
            if len(after) > 20:
                sm = np.convolve(after, np.ones(20) / 20, mode="valid")
                dsl = np.diff(sm)
                sign_changes = int(np.sum(np.diff(np.sign(dsl[np.abs(dsl) > 1e-3])) != 0))
            else:
                sign_changes = 0
            out["contact_force_slope_sign_changes_after_peak"] = sign_changes
            out["contact_lost_events_after_peak"] = int(np.sum((after[:-1] > 1.0) & (after[1:] <= 1.0)))
            # recovery jump: measured from logs as well
            rec = None
            for i in range(1, N):
                if states[i] == "Recovering" and states[i - 1] == "SafeHold":
                    rec = i
                    break
            if rec is not None:
                if robot.torque_mode:
                    out["first_recovery_cmd_jump_measured"] = float(np.max(np.abs(L["cmd_tau"][rec] - L["cmd_tau"][rec - 1])))
                else:
                    out["first_recovery_cmd_jump_measured"] = float(np.max(np.abs(L["cmd_q"][rec] - L["cmd_q"][rec - 1])))
                out["recovered_to_tracking"] = bool("Tracking" in states[rec:])
        else:
            out["first_contact_ms"] = None
    if record:
        out["_log"] = {k: v.tolist() for k, v in L.items()}
        out["_states"] = states
        out["_faults"] = faults
    return out


if __name__ == "__main__":
    r = run_one(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]))
    print(json.dumps({k: v for k, v in r.items() if not k.startswith("_")}, indent=1, default=str))
