# Embodied Execution Bridge

[中文说明](./README_CN.md)

> *A zero-allocation, wait-free Rust inference-to-control bridge and SHA-256 deterministic flight recorder, accompanied by a reproducible dual-morphology MuJoCo fault-injection benchmark with explicit control-layer limitations.*

This repository is a frozen engineering prototype. It sits between a slow, jittery high-level policy (for example a 20 Hz VLA that emits action chunks) and a fast 1 kHz robot control loop. The Rust core validates and hands over action chunks without heap allocation, latches into a safe hold on detected faults, requires an explicit recovery request before resuming, and records every control cycle so the run can be replayed bit-exactly and checked with SHA-256.

The benchmark results are reported as measured, including the parts where the prototype lost. In short: the **runtime layer** (zero allocation, wait-free handoff, sub-microsecond-to-microsecond step latency, bit-exact replay, one C ABI across two robot adapters) held up. The **control layer** did **not** beat existing chunk-blending approaches (approximated here as LeRobot-style and RTC-style baselines) on smoothness, and its collision stopping depends on simulator-provided contact force and on robot-specific tuning. See [Wins & Losses](#wins--losses) and [Control-Layer Limitations & Lessons Learned](#control-layer-limitations--lessons-learned).

**Status:** simulation only, no physical robot, not safety certified. Code is frozen as of 2026-12-27.

## What is in the box

| Path | Contents |
|---|---|
| `crates/supervisor-core` | Pure-std Rust core (zero external dependencies): supervisor state machine, validation, jerk-limited handover, 3-slot triple buffer, black box, SHA-256, replay |
| `crates/supervisor-ffi` | C-ABI shared library (`libsupervisor_ffi.so`) exposing the core to Python/C++ |
| `models/` | Self-built approximate MuJoCo models: `panda_7dof_torque.xml` (7-DoF torque), `g1_upper_14dof_position.xml` (14-DoF position) |
| `sim/` | MuJoCo benchmark harness, gravity cross-check, figure generation |
| `results/` | `benchmark_results.json`, `gravity_check.json`, three figures |
| `docs/` | Frozen design specs (core spec, state machine, validation protocol) |
| `BENCHMARK_REPORT.md` | Full benchmark report (Chinese), the source of every number below |

## Architecture in one paragraph

A policy thread publishes action chunks into a wait-free 3-slot triple buffer. The 1 kHz control loop calls `step()` once per cycle: it validates the newest chunk (timestamps, freshness, sequence, structure, joint limits), commits it with a jerk-limited handover, or, if chunks are late, decays velocity smoothly. On a detected fault it latches `SAFE_HOLD` (position hold for position adapters; gravity compensation plus active damping for torque adapters) and stays there until an explicit recovery request carrying the current fault generation is accepted. Every cycle's inputs and outputs go into a pre-allocated in-memory black box; offline replay re-runs the core from that log and compares SHA-256 digests. Two adapters share the same core: `TorqueAdapter` (7-DoF) and `PositionAdapter` (14-DoF).

## Wins & Losses

All numbers come from `BENCHMARK_REPORT.md` and `results/benchmark_results.json`. Simulation only (MuJoCo 4.2.0). Means are over 5 seeds, ± 95% CI.

### Runtime layer (Step 3A, Rust core and FFI)

| Item | Result | Verdict |
|---|---|---|
| Dependencies | Zero external crates; `cargo test --release`: 18/18 pass, 0 warnings | Win |
| Heap allocation in `step()` | 0 allocations over 20,000 cycles, both adapters (custom counting allocator) | Win |
| Wait-free 3-slot triple buffer | 1,000,000 concurrent publishes: 0 torn reads, 0 out-of-order reads | Win |
| `step()` latency, 7-DoF TorqueAdapter (200k cycles) | P50 0.30 µs, P99 0.94 µs, P99.9 0.97 µs, max 18.5 µs, 0 misses > 1 ms | Win |
| `step()` latency, 14-DoF PositionAdapter (200k cycles) | P50 0.38 µs, P99 1.34 µs, P99.9 1.38 µs, max 60.6 µs, 0 misses > 1 ms | Win |
| SHA-256 bit-exact replay in MuJoCo runs | 90/90 supervisor runs (G4a/G4b/G4c) passed, 0 black-box overflows; G4c 30/30 (6,000 records each) | Win |
| Cross-morphology C ABI | Same core and same ABI drove the 7-DoF torque adapter and the 14-DoF position adapter with no core code changes | Win for ABI portability only (see G1 note below) |

### Control layer (Step 3B, 210 MuJoCo runs: 2 robots × 7 groups × 3 scenarios × 5 seeds)

Groups: G0 ideal no-fault oracle; G1 naive FIFO chunk playback; G2 LeRobot-style aligned trim + overlap blend; G3 RTC-style prefix freeze + blend; G4a supervisor with collision stopping off; G4b supervisor + collision stopping; G4c full supervisor (+ replan breaker, recovery, SHA-256 replay). G2 and G3 are approximations written from public descriptions, not upstream code.

Scenarios: S1 = latency spikes (250 ms) + 5% loss + 5% out-of-order; S2 = oscillation + repeated dropouts + 15 cm target jump; S3 = sudden rigid obstacle.

| Robot / scenario | Measured result | Verdict |
|---|---|---|
| Panda S1, end-effector jerk RMS | G4c 17.4 ± 6.1 vs G1 353.5 (−95.1%), but vs G2 13.7 (**+27.3%**) and G3 13.7 (**+26.8%**); tracking RMSE equal (0.0071) | **Loss** vs G2/G3 |
| G1 S1, end-effector jerk RMS | G4c 12.7 ± 1.5 vs G1 650.3 (−98.0%), but vs G2 9.2 (**+37.9%**) and G3 9.6 (**+33.0%**); RMSE 0.0309 vs 0.0311 | **Loss** vs G2/G3 |
| Panda S2 | G4c jerk 122.1 ± 14.8: −43.3% vs G2 (215.3), −64.3% vs G3 (341.8); RMSE 0.1594 ± 0.0046: +10.1% vs G2, +6.9% vs G3 | Mixed (smoother, less accurate) |
| G1 S2 | G4c replan breaker latched SafeHold in 5/5 seeds; RMSE 0.1493 ± 0.0604, about 2× G2 (0.0729, +105%); dimensionless jerk +28.6% vs G2 | **Loss** (safety latch traded away task continuity) |
| Panda S3, sudden obstacle | G4b/G4c detected in 5/5 in the same 1 ms cycle; stopped in 96.0 ± 16.1 ms, stop distance 4.7 ± 3.5 mm; first recovery command jump 0.000; contact loss/re-contact 6.0 ± 8.5 vs 76–78 for G0–G4a, which stopped 0/5 | Win **in this simulation**, with caveats (limitations a, b) |
| G1 S3, sudden obstacle | Detection 9.0 ± 4.9 ms; stop 447 ± 120 ms, only 4/5 seeds reached the stop threshold; stop distance 32.6 ± 20.5 mm; arm kept pushing the obstacle with ~28 N after "stopping" | Weak; position-mode stopping did not achieve a safe stop |
| First impact peak (all groups) | ~770 N on Panda for every group, because impact happens before any 1 kHz loop can react | No group can reduce it |

![S1 latency-spike jerk comparison](results/fig1_latency_spike_jerk.png)

![Panda S3 collision stop](results/fig2_panda_collision_safety.png)

![G1 position-mode handover and stop](results/fig3_g1_position_handover.png)

### Unitree G1: a cross-morphology C-ABI and transport integration test

The G1 upper-body model is used here strictly as a **cross-morphology C-ABI and transport integration test**: it shows that the same unchanged Rust core and C ABI can be driven through a 14-DoF position adapter as well as the 7-DoF torque adapter. It does **not** show equivalent safety behavior. In position mode the supervisor can only command the arm to hold; whether the arm actually stops depends on the position servos and the contact. Stopping was slow (447 ms), 1 of 5 seeds did not converge below 0.02 rad/s, and the arm kept pushing the obstacle with about 28 N.

### Takeaway

- Worth keeping: deterministic, zero-allocation, wait-free bridge between inference and control; fault latching with authorized recovery; bit-exact SHA-256 flight recorder; one C ABI across two adapter types.
- Not demonstrated: smoother chunk stitching than LeRobot-style or RTC-style blending; robot-grade collision safety; uniform safety semantics across torque and position hardware.

## Control-Layer Limitations & Lessons Learned

1. **Torque-residual collision observer disabled.** The core's simplified residual estimator (unit-inertia approximation) could not tell normal fast motion from a collision: residuals peaked around 10–15 in normal motion and up to 41 in S2, and it falsely tripped `TorqueResidualTrip` with no collision. It was disabled (`residual_trip = 1e9`). Collision stopping therefore relied **only on the noiseless contact force reported by the simulator** (threshold 25 N). A real robot without contact-force sensing would need a proper momentum observer built on the mass matrix.
2. **Panda safe-stop damping raised about 20×.** Safe-stop damping was changed from the default `[8, 8, 8, 8, 3, 2, 1]` to `[150, 150, 150, 150, 40, 30, 15]`. With the default, the injected ±10% per-joint gravity-model error left about 0.25 rad/s of drift, so the arm never met the 0.02 rad/s stop criterion. The Panda S3 stopping result depends on this tuning.
3. **G1 position mode stops weakly.** 447 ± 120 ms to stop, 4/5 seeds converged (seed 404 stayed near 0.023 rad/s), and about 28 N of residual push against the obstacle after stopping. Position-mode hold does not bound contact force.
4. **Baselines are approximations.** G2 and G3 re-implement LeRobot-style and RTC-style ideas from their public descriptions; upstream LeRobot / RTC code was not run. Comparisons with G2/G3 should be read with that in mind.
5. **Approximate models, scripted policy, no certification.** The MJCF models are self-built approximations of Panda and G1, not official models. The "policy" is a smooth analytic reference with scripted fault injection, not a real VLA. Nothing here has been tested on hardware or assessed against ISO 10218 / ISO/TS 15066. It is not a functional-safety system and never replaces hardware E-stops, STO, or drive-level limits.
6. **Small sample.** 5 seeds give wide confidence intervals; some S3 metrics have only 4 valid samples.

## Reproducing

Requirements: Rust (built with 1.85.1), Python 3 with `numpy`, `mujoco` (4.2.0) and `matplotlib`. The shared library is Linux `.so`.

```bash
# 1. Build and test the Rust core (18 tests)
cargo build --release --workspace
cargo test --release --workspace

# 2. Optional: core step latency benchmark
cargo run --release -p supervisor-core --bin bench_latency

# 3. Gravity cross-check for the Panda model
python sim/check_gravity.py

# 4. Full 210-run benchmark (writes results/benchmark_results.json and results/traces_seed101.npz)
python sim/run_all.py

# 5. Regenerate the three figures
python sim/make_figures.py
```

`sim/ffi_smoke.py` is a small C-ABI smoke test. `results/traces_seed101.npz` (about 108 MB, above GitHub's 100 MB file limit) is not stored in the repository; `sim/run_all.py` regenerates it, and `sim/make_figures.py` needs it.

## License

[MIT](./LICENSE) © 2026 Guoliang Mi
