# Supervisor State Machine Specification (v2.2 Frozen)

## 1. States
1. `INIT`: Awaiting initial valid observation and first valid chunk. Outputs safe hold command (position hold / gravity + active damping).
2. `TRACKING`: Executing committed `ActionChunk` with smooth quintic jerk-limited handover on new chunk commits.
3. `DEGRADED_EXTRAPOLATE`: Active chunk expired (latency spike / packet loss). Executes smooth exponential velocity-decay extrapolation within `(max_vel, max_acc, max_jerk)` and soft joint limits. **Not fault-latched.**
4. `REJOIN_VALIDATION`: Transient validation gate entered when a fresh chunk arrives during `DEGRADED_EXTRAPOLATE`. Verifies chunk internal limits AND reachability/continuity from measured `(q_meas, qd_meas, qdd_est)` within `T_rejoin_max`.
5. `SAFE_HOLD`: Fault-latched protective state. Increments `fault_generation: u64`, latches `FaultReason`, executes adapter-specific safe state (jerk-limited stop-in-place for `PositionAdapter`; pure `g(q) - Kd_safe * qd` for `TorqueAdapter`).
6. `RECOVERING`: Controlled ramp back to normal operation after atomic recovery commit; tracks `first_recovery_cmd_jump`.
7. `FAULT`: Unrecoverable configuration/internal error state (latched safe hold; requires full reset).

## 2. Complete Transition Table

| From | Event / Condition | Guard | Action | To |
|---|---|---|---|---|
| `INIT` | Valid chunk committed | Structural + continuity OK | `last_accepted_seq = seq`, start handover | `TRACKING` |
| `TRACKING` | New valid chunk arrives | Structural + freshness + jump OK | Commit `last_accepted_seq`, start quintic blend, `tracking_stable_ns = 0` | `TRACKING` |
| `TRACKING` | Stable for `>= T_settle (50ms)` | No handover replan during window | `replan_count = 0` | `TRACKING` |
| `TRACKING` | Active chunk expires (`now_ns > valid_until_ns`) | No valid replacement | Begin velocity-decay extrapolation | `DEGRADED_EXTRAPOLATE` |
| `DEGRADED_EXTRAPOLATE` | Fresh chunk arrives | `replan_count + 1 < 3` | `replan_count += 1`, evaluate reachability | `REJOIN_VALIDATION` |
| `DEGRADED_EXTRAPOLATE` | Fresh chunk arrives | `replan_count + 1 >= 3` | Latch `UpstreamInstability`, `fault_generation += 1` | `SAFE_HOLD` |
| `DEGRADED_EXTRAPOLATE` | Outage exceeds `max_degraded_ns` | Prolonged starvation | Latch `UpstreamInstability`, `fault_generation += 1` | `SAFE_HOLD` |
| `REJOIN_VALIDATION` | Reachability & limits PASS | `replan_count < 3` | Commit `last_accepted_seq`, start quintic rejoin, `tracking_stable_ns = 0` | `TRACKING` |
| `REJOIN_VALIDATION` | Reachability FAILS | `replan_count < 3` | Reject chunk (do NOT advance `last_accepted_seq`) | `DEGRADED_EXTRAPOLATE` |
| `REJOIN_VALIDATION` | Replan breaker tripped | `replan_count >= 3` | Latch `UpstreamInstability`, `fault_generation += 1` | `SAFE_HOLD` |
| **ANY** | Hard fault detected | Contact / Residual / HardLimit / SevereJump | Latch `FaultReason`, `fault_generation += 1`, clear recovery timers | `SAFE_HOLD` |
| `SAFE_HOLD` | `request_recovery(expected_gen)` | **Atomic commit**: `expected_gen == fault_generation` AND no active hard fault AND per-fault clearance met | Record `first_recovery_cmd_jump`, `replan_count = 0` | `RECOVERING` |
| `RECOVERING` | Hard fault detected | Any hard fault active | Abort recovery, latch new fault, `fault_generation += 1` | `SAFE_HOLD` |
| `RECOVERING` | Ramp complete (`T_recover`) | Valid chunk or hold ready | Clear latched fault | `TRACKING` (or `INIT`) |

## 3. Replan Circuit Breaker Rules (B2 + Google Condition 2)
- Every entry into `REJOIN_VALIDATION` increments `replan_count` by 1.
- Trigger threshold is strictly `replan_count >= 3` (on the 3rd replan attempt without settling, immediately latch `SAFE_HOLD(FaultReason::UpstreamInstability)`).
- `replan_count` resets to `0` **ONLY** after remaining continuously in `TRACKING` without replan for `T_settle = 50ms` (or upon an authorized atomic recovery from `SAFE_HOLD`).
- Once tripped, the supervisor **NEVER** auto-returns to `TRACKING`.

## 4. Per-`FaultReason` Recovery Clearance Matrix (B3)
| `FaultReason` | Clearance Precondition | Explicit Token Required |
|---|---|---|
| `ContactForceOverload` | LP-filtered contact force `< 0.6 * f_trip` AND LP-filtered torque residual `< 0.6 * tau_res_trip` continuously for `>= 200ms` | `request_recovery(fault_generation)` |
| `TorqueResidualTrip` | LP-filtered torque residual `< 0.6 * tau_res_trip` AND contact force `< 0.6 * f_trip` continuously for `>= 200ms` | `request_recovery(fault_generation)` |
| `HardLimitViolation` | All measured `q_meas` and `qd_meas` continuously inside soft limits for `>= 200ms` | `request_recovery(fault_generation)` |
| `UpstreamInstability` | `K >= 2` consecutive valid chunks pass full structural + continuity validation | `request_recovery(fault_generation)` |
| `InvalidChunkJump` | `K >= 2` consecutive valid chunks pass full structural + continuity validation | `request_recovery(fault_generation)` |

### Atomic Recovery Commit Transaction
At the exact commit point inside `step()`:
1. Evaluate all hard-fault predicates first (hard faults strictly outrank recovery).
2. Verify `pending_recovery_gen == Some(self.fault_generation)`.
3. Verify the latched fault's clearance predicate is currently satisfied.
4. If any check fails (including a same-tick new fault incrementing `fault_generation`), the recovery request is rejected and never overwrites the new fault.
