"""Full benchmark driver: 2 robots x 7 groups x 3 scenarios x 5 seeds, aggregation, charts, report."""
import json
import math
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_benchmarks import *  # noqa

T95_DF4 = 2.776445
TRACE_SEED = 101


def job(args):
    robot, group, scen, seed = args
    rec = (seed == TRACE_SEED and ((scen == "S3") or (scen in ("S1", "S2") and robot == "g1")))
    t0 = time.time()
    r = run_one(robot, group, scen, seed, record=rec)
    r["wall_s"] = time.time() - t0
    return r


def agg(vals):
    v = [x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return {"mean": None, "ci95": None, "n": 0, "values": vals}
    m = float(np.mean(v))
    if len(v) > 1:
        sd = float(np.std(v, ddof=1))
        ci = T95_DF4 * sd / math.sqrt(len(v)) if len(v) == 5 else 1.96 * sd / math.sqrt(len(v))
    else:
        ci = 0.0
    return {"mean": m, "ci95": float(ci), "n": len(v), "values": vals}


METRICS = ["tracking_rmse_rad", "ee_rmse_m", "ee_jerk_rms", "ee_dimensionless_jerk", "cmd_joint_jerk_rms",
           "peak_contact_force_N", "max_replan_count", "safehold_entries",
           "detection_latency_ms", "time_to_stop_ms", "stop_distance_rad", "stop_distance_mm",
           "safe_state_peak_torque_Nm", "peak_contact_after_contact_N", "first_recovery_cmd_jump",
           "first_recovery_cmd_jump_measured", "contact_lost_events_after_peak",
           "contact_force_slope_sign_changes_after_peak"]


def main():
    os.makedirs(RESULTS, exist_ok=True)
    jobs = [(rb, g, s, sd) for rb in ("panda", "g1") for s in ("S1", "S2", "S3") for g in GROUPS for sd in SEEDS]
    t0 = time.time()
    with Pool(min(8, os.cpu_count() or 4)) as pool:
        results = pool.map(job, jobs)
    print(f"ran {len(results)} simulations in {time.time() - t0:.1f}s")

    traces = {}
    per_seed = []
    for r in results:
        rr = {k: v for k, v in r.items() if not k.startswith("_")}
        per_seed.append(rr)
        if "_log" in r:
            traces[f"{r['robot']}|{r['group']}|{r['scenario']}"] = {
                "log": r["_log"], "states": r["_states"], "faults": r["_faults"]}

    summary = {}
    for rb in ("panda", "g1"):
        summary[rb] = {}
        for s in ("S1", "S2", "S3"):
            summary[rb][s] = {}
            for g in GROUPS:
                rows = [r for r in per_seed if r["robot"] == rb and r["scenario"] == s and r["group"] == g]
                rows.sort(key=lambda r: SEEDS.index(r["seed"]))
                ent = {mname: agg([r.get(mname) for r in rows]) for mname in METRICS}
                ent["faults_seen_union"] = sorted(set(f for r in rows for f in r["faults_seen"]))
                ent["upstream_instability_latches"] = int(sum(1 for r in rows if "UpstreamInstability" in r["faults_seen"]))
                if g.startswith("G4"):
                    ent["replay_pass"] = int(sum(1 for r in rows if r["replay"]["replay_ok"] == 1))
                    ent["replay_total"] = len(rows)
                    ent["replay_overflow"] = int(sum(r["replay"]["overflow"] for r in rows))
                if s == "S3":
                    ent["stopped_count"] = int(sum(1 for r in rows if r.get("time_to_stop_ms") is not None))
                    ent["contact_count"] = int(sum(1 for r in rows if r.get("first_contact_ms") is not None))
                    ent["detected_count"] = int(sum(1 for r in rows if r.get("detection_latency_ms") is not None))
                summary[rb][s][g] = ent

    grav = json.load(open(os.path.join(RESULTS, "gravity_check.json")))
    out = {
        "meta": {
            "mujoco": mujoco.__version__, "numpy": np.__version__,
            "seeds": SEEDS, "groups": GROUPS, "scenarios": ["S1", "S2", "S3"],
            "ci": "mean +/- 2.776*sd/sqrt(5) (95% t interval, df=4)",
            "duration_s": DUR, "control_hz": 1000,
            "chunk": {"policy_hz": 20, "waypoint_dt_ms": 20, "horizon": HORIZON, "validity_ms": VALID_NS // NS,
                      "base_delay_ms": BASE_DELAY_NS // NS},
            "notes": [
                "Torque-mode runs inject per-joint +/-10% gravity-model error into the controller/supervisor gravity estimate.",
                "Residual-observer trip disabled (threshold 1e9): unit-inertia observer not discriminative in this sim.",
            ],
        },
        "gravity_check": {k: v for k, v in grav.items() if k != "samples"},
        "summary": summary,
        "per_seed": per_seed,
    }
    with open(os.path.join(RESULTS, "benchmark_results.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)
    np.savez_compressed(os.path.join(RESULTS, "traces_seed101.npz"), blob=np.frombuffer(json.dumps(traces).encode(), dtype=np.uint8))
    print("saved results")


if __name__ == "__main__":
    main()
