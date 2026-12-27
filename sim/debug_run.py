import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_benchmarks import *
robot_name, group, scen, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
r = run_one(robot_name, group, scen, seed, record=True)
L = r["_log"]
st = r["_states"]
prev = None
for i, s in enumerate(st):
    if s != prev:
        print(i, s, r["_faults"][i], "q=", np.round(L["q"][i], 2).tolist(), "cmd=", np.round(L["cmd_q"][i],2).tolist(), "contact", round(L["contact"][i],1))
        prev = s
print({k: v for k, v in r.items() if k in ("tracking_rmse_rad","ee_jerk_rms","chunks_committed","chunks_rejected","shift_mm","first_contact_ms","detection_latency_ms","time_to_stop_ms")})
