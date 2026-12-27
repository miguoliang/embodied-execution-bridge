"""Generate the three benchmark figures from results/benchmark_results.json and traces_seed101.npz."""
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RES = os.path.join(ROOT, "results")
GROUPS = ["G0", "G1", "G2", "G3", "G4a", "G4b", "G4c"]
COLORS = {"G0": "#7f7f7f", "G1": "#d62728", "G2": "#ff7f0e", "G3": "#bcbd22",
          "G4a": "#9ecae1", "G4b": "#4292c6", "G4c": "#08519c"}
STATE_IDX = {"Init": 0, "Tracking": 1, "DegradedExtrapolate": 2, "RejoinValidation": 3,
             "SafeHold": 4, "Recovering": 5, "Fault": 6}

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 8.5,
                     "figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3})

D = json.load(open(os.path.join(RES, "benchmark_results.json")))
T = json.loads(np.load(os.path.join(RES, "traces_seed101.npz"))["blob"].tobytes().decode())


def fig1():
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    x = np.arange(len(GROUPS))
    for row, (rb, title) in enumerate([("panda", "Panda 7-DoF (TorqueAdapter, +/-10% gravity-model error)"),
                                       ("g1", "G1 upper body 14-DoF (PositionAdapter)")]):
        for col, (metric, label) in enumerate([("ee_dimensionless_jerk", "End-effector dimensionless jerk"),
                                               ("tracking_rmse_rad", "Joint tracking RMSE vs reference (rad)")]):
            ax = axes[row, col]
            means = [D["summary"][rb]["S1"][g][metric]["mean"] for g in GROUPS]
            cis = [D["summary"][rb]["S1"][g][metric]["ci95"] for g in GROUPS]
            ax.bar(x, means, yerr=cis, capsize=4, color=[COLORS[g] for g in GROUPS], edgecolor="black", linewidth=0.5)
            ax.set_xticks(x)
            ax.set_xticklabels(GROUPS)
            ax.set_ylabel(label)
            ax.set_title(f"{title}\nS1: latency spikes + packet loss + stale chunks", fontsize=10)
            top = max(m + c for m, c in zip(means, cis))
            ax.set_ylim(0, top * 1.18)
            for xi, m, c in zip(x, means, cis):
                ax.text(xi, m + c + top * 0.02, f"{m:.3g}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("S1 latency-spike scenario: G0 synchronous bound, G1 naive FIFO, G2 LeRobot-style aligned+blend,\n"
                 "G3 RTC-style prefix freeze, G4a/b/c supervisor ablations (mean +/- 95% CI, 5 seeds)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(RES, "fig1_latency_spike_jerk.png"), dpi=220)
    plt.close(fig)


def fig2():
    fig, axes = plt.subplots(4, 1, figsize=(11, 11), sharex=True)
    styles = {"G2": dict(color="#ff7f0e", lw=1.4, label="G2 LeRobot-style aligned+blend"),
              "G3": dict(color="#2ca02c", lw=1.2, ls="--", label="G3 RTC-style prefix freeze"),
              "G4c": dict(color="#08519c", lw=1.8, label="G4c full supervisor")}
    for g in ("G2", "G3", "G4c"):
        tr = T[f"panda|{g}|S3"]
        L = tr["log"]
        t = np.array(L["t"])
        m = (t >= 2.3) & (t <= 5.2)
        axes[0].plot(t[m], np.array(L["contact"])[m], **styles[g])
        tau = np.array(L["cmd_tau"])
        axes[1].plot(t[m], np.max(np.abs(tau), axis=1)[m], **styles[g])
        qd = np.max(np.abs(np.array(L["qd"])), axis=1)
        axes[2].plot(t[m], qd[m], **styles[g])
    tr = T["panda|G4c|S3"]
    t = np.array(tr["log"]["t"])
    m = (t >= 2.3) & (t <= 5.2)
    st = np.array([STATE_IDX[s] for s in tr["states"]])
    axes[3].step(t[m], st[m], where="post", color="#08519c", lw=1.8, label="G4c supervisor state")
    axes[3].set_yticks(list(STATE_IDX.values()))
    axes[3].set_yticklabels(list(STATE_IDX.keys()))
    axes[3].set_ylim(-0.5, 6.5)
    axes[2].axhline(0.02, color="k", ls=":", lw=1, label="stop threshold 0.02 rad/s")
    axes[0].axhline(25.0, color="purple", ls=":", lw=1, label="contact trip threshold 25 N")
    for ax in axes:
        ax.axvspan(2.5, 4.0, color="red", alpha=0.06)
        ax.axvline(4.0, color="gray", ls="--", lw=0.8)
    axes[0].text(3.25, axes[0].get_ylim()[1] * 0.92, "obstacle present (2.5-4.0 s)", ha="center", fontsize=9, color="darkred")
    axes[0].set_ylabel("Contact force (N)")
    axes[1].set_ylabel("Peak |joint torque| (N·m)")
    axes[2].set_ylabel("||qd||_inf (rad/s)")
    axes[3].set_ylabel("Supervisor state")
    axes[3].set_xlabel("Time (s)")
    for ax in axes:
        ax.legend(loc="upper right", framealpha=0.9)
    fig.suptitle("S3 sudden rigid obstacle, Panda torque mode (seed 101, +/-10% gravity-model error)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(RES, "fig2_panda_collision_safety.png"), dpi=220)
    plt.close(fig)


def fig3():
    fig, axes = plt.subplots(3, 2, figsize=(13, 10))
    # left column: S1 handover, joint 1 command
    for g, c in [("G1", "#d62728"), ("G2", "#ff7f0e"), ("G3", "#2ca02c"), ("G4c", "#08519c")]:
        tr = T[f"g1|{g}|S1"]
        L = tr["log"]
        t = np.array(L["t"])
        m = (t >= 1.0) & (t <= 2.6)
        axes[0, 0].plot(t[m], np.array(L["cmd_q"])[m, 0], color=c, lw=1.3, label=g)
        qd = np.max(np.abs(np.array(L["qd"])), axis=1)
        axes[1, 0].plot(t[m], qd[m], color=c, lw=1.1, label=g)
    tr = T["g1|G0|S1"]
    t = np.array(tr["log"]["t"])
    m = (t >= 1.0) & (t <= 2.6)
    axes[0, 0].plot(t[m], np.array(tr["log"]["qref"])[m, 0], "k:", lw=1.2, label="reference")
    axes[0, 0].set_title("S1: left shoulder-pitch command (rad)")
    axes[1, 0].set_title("S1: measured ||qd||_inf (rad/s)")
    axes[0, 0].set_xlabel("Time (s)")
    axes[1, 0].set_xlabel("Time (s)")

    # S2
    for g, c in [("G2", "#ff7f0e"), ("G3", "#2ca02c"), ("G4a", "#4292c6"), ("G4c", "#08519c")]:
        tr = T[f"g1|{g}|S2"]
        L = tr["log"]
        t = np.array(L["t"])
        m = (t >= 1.4) & (t <= 4.6)
        axes[0, 1].plot(t[m], np.array(L["q"])[m, 1], color=c, lw=1.3, label=g)
    tr = T["g1|G4c|S2"]
    t = np.array(tr["log"]["t"])
    m = (t >= 1.4) & (t <= 4.6)
    axes[0, 1].plot(t[m], np.array(tr["log"]["qref"])[m, 1], "k:", lw=1.2, label="reference")
    axes[0, 1].axvline(3.0, color="gray", ls="--", lw=0.8)
    axes[0, 1].text(3.02, axes[0, 1].get_ylim()[1], "15 cm target shift", fontsize=8, va="top")
    axes[0, 1].set_title("S2: left shoulder-roll measured (rad), oscillation + outages")
    axes[0, 1].set_xlabel("Time (s)")
    st = np.array([STATE_IDX[s] for s in tr["states"]])
    axes[1, 1].step(t[m], st[m], where="post", color="#08519c", lw=1.6, label="G4c state")
    tr_a = T["g1|G4a|S2"]
    sta = np.array([STATE_IDX[s] for s in tr_a["states"]])
    axes[1, 1].step(t[m], sta[m] + 0.08, where="post", color="#4292c6", lw=1.2, ls="--", label="G4a state (no breaker)")
    axes[1, 1].set_yticks(list(STATE_IDX.values()))
    axes[1, 1].set_yticklabels(list(STATE_IDX.keys()))
    axes[1, 1].set_title("S2: supervisor state (G4c replan breaker)")
    axes[1, 1].set_xlabel("Time (s)")

    # S3 stop-in-place
    for g, c in [("G2", "#ff7f0e"), ("G4a", "#4292c6"), ("G4c", "#08519c")]:
        tr = T[f"g1|{g}|S3"]
        L = tr["log"]
        t = np.array(L["t"])
        m = (t >= 2.3) & (t <= 4.6)
        qd = np.max(np.abs(np.array(L["qd"])), axis=1)
        axes[2, 0].plot(t[m], qd[m], color=c, lw=1.3, label=g)
        axes[2, 1].plot(t[m], np.array(L["contact"])[m], color=c, lw=1.3, label=g)
    axes[2, 0].axhline(0.02, color="k", ls=":", lw=1, label="stop threshold 0.02 rad/s")
    axes[2, 0].set_title("S3: measured ||qd||_inf during obstacle contact (rad/s)")
    axes[2, 1].set_title("S3: obstacle contact force (N)")
    axes[2, 1].axhline(15.0, color="purple", ls=":", lw=1, label="contact trip threshold 15 N")
    for ax in (axes[2, 0], axes[2, 1]):
        ax.axvspan(2.5, 4.0, color="red", alpha=0.06)
        ax.set_xlabel("Time (s)")
    for ax in axes.ravel():
        ax.legend(loc="upper right", framealpha=0.9)
    fig.suptitle("G1 upper body (14-DoF PositionAdapter), seed 101: handover, oscillation/shift, jerk-limited stop-in-place", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(RES, "fig3_g1_position_handover.png"), dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    print("figures written")
