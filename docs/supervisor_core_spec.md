# Deterministic Execution Supervisor — Core Specification (v2.2 Frozen)

> **Engineering & Safety Boundary Disclaimer (Non-Negotiable):**
> This software is an **application-layer deterministic execution supervisor** designed to bridge asynchronous, variable-latency Vision-Language-Action (VLA) / high-level policy inference (5–30 Hz) and hard real-time low-level robot controllers (500–1000 Hz).
> **It is NOT a functional-safety-certified system (e.g., ISO 10218, ISO/TS 15066, IEC 61508 SIL, or ISO 13849 PL).**
> Any deployment on physical robotic hardware **MUST** retain independent hardware emergency stops (E-stop), drive-level Safe Torque Off (STO), and manufacturer firmware-level velocity/torque/position limiters. Application-layer software supervision complements, and never replaces, hardware safety channels.

## 1. Scope & Non-Goals
- **In Scope:**
  - Wait-free, lock-free asynchronous handoff between non-RT policy threads (Python/CUDA/network) and a 1 kHz deterministic RT control loop.
  - 4-timestamp action-chunk freshness, monotonicity, and commit-only sequence governance.
  - Smooth jerk-limited trajectory handover and velocity-decay extrapolation under latency spikes, packet loss, and out-of-order arrivals.
  - Explicit `REJOIN_VALIDATION` against live measured robot state `(q_meas, qd_meas, qdd_est)` with a replan circuit breaker (`replan_count >= 3`).
  - Fault-latched `SAFE_HOLD` with per-`FaultReason` clearance windows and atomic `fault_generation` recovery transactions.
  - Dual-morphology adapters (`PositionAdapter` and `TorqueAdapter`) with strictly separated physical guarantees.
  - Bit-exact same-build event-timeline black-box recording and offline SHA-256 deterministic replay.
- **Explicit Non-Goals:**
  - Not a general robotics middleware or IPC bus (reuses/embeds inside `ros2_control`, `LeRobot`, `Dora-RS`, etc.).
  - Not a motion planner (MoveIt 2) or VLA inference engine (OpenPI / GR00T).

## 2. Hard Real-Time Hot-Path Rules (B1 + Google Condition 1)
Every invocation of `Supervisor::step(obs, now_ns)` obeys:
1. **Zero heap allocation**: All control vectors use fixed-capacity stack arrays (`[f64; MAX_DOF]`, `MAX_DOF = 16`, `MAX_HORIZON = 64`).
2. **Zero mutexes / blocking primitives**: No `Mutex`, `RwLock`, condition variables, or syscalls.
3. **Zero synchronous I/O or synchronous logging**: Black-box events write into a pre-allocated fixed-size ring buffer in memory.
4. **Zero Python GIL**: The RT loop runs purely in compiled Rust; Python/VLA threads interact exclusively through the wait-free 3-slot Triple Buffer FFI boundary.

## 3. Wait-Free 3-Slot Triple Buffer (Drop-Oldest Ownership Protocol)
To eliminate data races and torn reads when a fast or bursty producer overwrites unconsumed chunks:
- Three fixed slots `slots[0..3]` are partitioned at all times among three mutually exclusive owners:
  - `write_idx` (Producer-private)
  - `shared_idx` (Atomically mediated via `shared_state: AtomicU64`)
  - `read_idx` (Consumer-private)
- `shared_state` bit layout:
  - Bits `[0..2]`: `shared_idx` in `{0, 1, 2}`
  - Bit `[2]`: `DIRTY_BIT` (`1` = unread fresh chunk present)
  - Bits `[3..64]`: monotonic `publish_gen`
- **Producer `publish(chunk)`**: writes exclusively into `slots[write_idx]`, then executes `shared_state.swap(write_idx | DIRTY_BIT | (gen << 3), AcqRel)`. If `prev_state` had `DIRTY_BIT == 1`, increments `dropped_chunks_total` (Drop-Oldest). Adopts `prev_state & 0b11` as its new private `write_idx`.
- **Consumer `try_consume()`**: loads `shared_state` (`Relaxed`). If `DIRTY_BIT == 0`, returns `None` (0 RMW). Otherwise executes `shared_state.swap(read_idx, AcqRel)` (clearing `DIRTY_BIT`), adopts `prev_state & 0b11` as its new private `read_idx`, and reads exclusively from `slots[read_idx]`.
- **Safety invariant**: `{write_idx, shared_idx, read_idx}` is always a permutation of `{0, 1, 2}`. Producer and Consumer never access the same slot concurrently. Complexity is strictly wait-free `O(1)`.

## 4. 4-Timestamp Protocol & Commit-Only Sequence Semantics
Every `ActionChunk` carries monotonic clock timestamps (nanoseconds; wall-clock time is strictly forbidden):
- `obs_timestamp_ns`: sensor observation time used by policy inference
- `generated_at_ns`: policy inference completion time
- `received_at_ns`: arrival time at the supervisor boundary
- `execute_at_ns`: intended execution start time of step 0
- `valid_from_ns`, `valid_until_ns`: validity window
- `sequence`: monotonic upstream sequence ID
- `state_version`: robot kinematic/mode configuration epoch

**Validation Order**:
1. **Structural invariants** (finite floats, `1 <= horizon <= MAX_HORIZON`, `dt_ns > 0`, `dof == active_dof`, `valid_until_ns >= valid_from_ns`, no timestamp overflow).
2. **Temporal & monotonic checks** (`sequence > last_accepted_seq`, `now_ns <= valid_until_ns`, `obs_timestamp_ns <= generated_at_ns`).
3. **Commit-only rule**: `last_accepted_seq` is advanced **ONLY** when a chunk passes all checks (including `REJOIN_VALIDATION` when applicable) and is formally committed for execution. Rejected/stale/invalid chunks never advance `last_accepted_seq`.

## 5. Dual Adapters & Separated Guarantees (B4)
| Adapter | Target Morphology | Guaranteed Envelopes | Safe State Behavior | Explicit Non-Guarantee |
|---|---|---|---|---|
| `PositionAdapter` | Unitree G1 Upper Body (14-DoF, `<position>`) | Joint pos/vel/acc/jerk limits, quintic handover | Jerk-limited stop-in-place + position hold | **Does NOT guarantee contact-force or torque limiting** |
| `TorqueAdapter` | Franka Panda (7-DoF, `<motor>`) | `kp` & `kd` bounds, `|tau_max|`, `|dtau/dt|_max`, `|dkp/dt|`, `|dkd/dt|`, per-cycle mechanical power limit | Pure gravity `g(q)` + active damping `-Kd_safe * qd` (tested under ±10% mass/gravity error) | Application-layer only; requires hardware STO/E-stop |

## 6. Deterministic Black-Box Replay Scope
- Determinism guarantee scope: **same-build, same-platform** (identical binary, CPU architecture, floating-point flags).
- Serialization: **explicit field-by-field little-endian encoding** (no Rust struct-layout or implicit-padding assumptions).
- Records full per-tick input event timeline (`now_ns`, `Observation`, consumed `ActionChunk` if any, `request_recovery` token if any) and output stream (`State`, `ControlCommand`, `fault_generation`).
- Verified via SHA-256 hash equality between live run and offline replay on a fresh `Supervisor` instance.
