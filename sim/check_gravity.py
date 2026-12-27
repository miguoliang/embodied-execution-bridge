"""Independent gravity cross-check for the Panda torque model (protocol B5).

g(q) from a shadow mjData with qvel = 0, qacc = 0 (qfrc_bias == pure gravity)
vs. central finite-difference gradient of U(q) = -sum_i m_i * (g_vec . xipos_i).
"""
import json, os
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "..", "models", "panda_7dof_torque.xml")
OUT = os.path.join(HERE, "..", "results", "gravity_check.json")


def shadow_gravity(model, shadow, q):
    shadow.qpos[:] = q
    shadow.qvel[:] = 0.0
    shadow.qacc[:] = 0.0
    mujoco.mj_forward(model, shadow)
    return shadow.qfrc_bias[: model.nv].copy()


def potential(model, data, q):
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    g = model.opt.gravity
    return float(-np.sum(model.body_mass * (data.xipos @ g)))


def fd_gravity(model, data, q, h=1e-6):
    n = model.nv
    out = np.zeros(n)
    for j in range(n):
        qp = q.copy(); qp[j] += h
        qm = q.copy(); qm[j] -= h
        out[j] = (potential(model, data, qp) - potential(model, data, qm)) / (2 * h)
    return out


def main(n_samples=20, seed=20261227):
    model = mujoco.MjModel.from_xml_path(MODEL)
    shadow = mujoco.MjData(model)
    data = mujoco.MjData(model)
    rng = np.random.default_rng(seed)
    lo, hi = model.jnt_range[:, 0], model.jnt_range[:, 1]
    rows = []
    all_err = []
    for i in range(n_samples):
        q = rng.uniform(lo + 0.05, hi - 0.05)
        g_mj = shadow_gravity(model, shadow, q)
        g_fd = fd_gravity(model, data, q)
        err = g_mj - g_fd
        all_err.append(err)
        rows.append({
            "sample": i, "q": q.tolist(), "g_shadow": g_mj.tolist(), "g_fd": g_fd.tolist(),
            "linf": float(np.max(np.abs(err))), "l2": float(np.linalg.norm(err)),
        })
    E = np.abs(np.array(all_err))
    res = {
        "model": "models/panda_7dof_torque.xml",
        "n_samples": n_samples, "seed": seed, "fd_step_h": 1e-6,
        "L_inf": float(E.max()),
        "L_2": float(np.linalg.norm(np.array(all_err))),
        "L_2_rms_per_sample_mean": float(np.mean([r["l2"] for r in rows])),
        "per_joint_max_abs_err": E.max(axis=0).tolist(),
        "pass_lt_1e-6": bool(E.max() < 1e-6),
        "samples": rows,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    print(f"gravity cross-check: L_inf={res['L_inf']:.3e}  L_2(all)={res['L_2']:.3e}  pass={res['pass_lt_1e-6']}")
    print("per-joint max:", ["%.2e" % v for v in res["per_joint_max_abs_err"]])
    return res


if __name__ == "__main__":
    main()
