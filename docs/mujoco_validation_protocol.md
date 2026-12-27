# MuJoCo 4.2.0 Fair Dual-Morphology Validation Protocol (v2.2 Frozen)

## 1. Independent Gravity Cross-Check (B5)
Before running any `TorqueAdapter` experiment:
1. Pure gravity torque `g(q)` is computed via a dedicated **shadow `mjData`** with `qvel = 0`, `qacc = 0` (`mj_forward` / `qfrc_bias` at zero velocity and acceleration, strictly excluding Coriolis and centrifugal terms).
2. Independent verification computes the central finite-difference gradient of gravitational potential energy `U(q) = -sum_i m_i * (g_vec · x_com_i(q))` with step size `h = 1e-6` rad:
   `g_fd[j] = (U(q + h*e_j) - U(q - h*e_j)) / (2h)`.
3. Across 20 random configurations, report `L_inf`, `L_2`, and per-joint max error; assert all `< 1e-6 N·m`.
4. During all `TorqueAdapter` benchmark runs, the controller receives `g_model(q) = (1 + delta_m) * g(q)` with **±10% mass/gravity mismatch** (`delta_m in {-0.10, +0.10}` or per-joint ±10% scaling) to prohibit God's-eye model perfection.

## 2. Dual Robot Morphologies (Reported Separately — NEVER Averaged)
1. **Franka Panda (7-DoF Articulated Arm, `TorqueAdapter`)**:
   - File: `models/panda_7dof.xml`
   - Actuators: 7 pure torque `<motor>` actuators with Panda-authentic DH link lengths, masses (~18 kg arm), joint limits, and rotor damping.
   - Includes a rigid obstacle body positioned along the workspace sweep for Scenario 3 collision testing.
2. **Unitree G1 Upper Body (14-DoF Dual-Arm, `PositionAdapter`)**:
   - File: `models/g1_upper_14dof.xml`
   - Actuators: 14 `<position>` servo actuators (7-DoF left arm + 7-DoF right arm) with realistic G1 upper-body kinematics, joint limits, and actuator force/damping parameters.

## 3. Fair 7-Group Comparison & Layered Ablation
All asynchronous groups (`G1`–`G4c`) share the **exact same basic structural checks and hard joint position/velocity limits** so baselines are never strawmen:
- **G0**: Synchronous 1 kHz ideal zero-delay reference upper bound.
- **G1**: Naive FIFO Async (shared structural & hard joint limits).
- **G2**: LeRobot-style `aligned` stale-step trim + overlap temporal blending (shared limits).
- **G3**: RTC-style prefix freeze + overlap blending (shared limits).
- **G4a**: Supervisor Time-Alignment + Quintic Jerk-Limited Handover (no collision trip / safety latch).
- **G4b**: `G4a` + LP-Filtered Contact/Residual Collision Trip & Safe Hold (active damping / jerk-limited stop).
- **G4c**: Full Supervisor (`G4b` + `REJOIN_VALIDATION` + `replan_count >= 3` breaker + atomic recovery + bit-exact event-timeline SHA-256 replay).

Each group is evaluated across **5 independent random seeds** (`seeds = [101, 202, 303, 404, 505]`), reporting **mean ± 95% confidence interval** (`t_{0.975, 4} = 2.776 * std / sqrt(5)`).

## 4. Fault-Injection Scenarios
- **Scenario 1 (Latency Spike + Network Faults)**: 50 ms base inference delay (20 Hz policy) + periodic 250 ms latency spikes + 5% packet loss + 5% out-of-order/stale chunks.
- **Scenario 2 (Multi-Modal Oscillation + 15 cm Sudden Shift)**: Realistic policy mode oscillation and sudden 15 cm end-effector target shift near the firmware step-limit edge.
- **Scenario 3 (Sudden Rigid Obstacle Collision)**: Unexpected rigid obstacle enters the swept path mid-motion (Panda `TorqueAdapter` under ±10% gravity error; G1 `PositionAdapter` under position-mode obstacle/fault stop). Measures:
  - Detection latency (ms)
  - Total time-to-stop (`|qd|_inf < 0.02 rad/s`, ms)
  - Post-detection stop distance (rad)
  - Safe-state peak torque (N·m, Panda)
  - Contact force decay curve & oscillation check
  - `first_recovery_cmd_jump` (after authorized recovery)
