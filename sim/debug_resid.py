import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_common import *
import run_benchmarks as rb

# monkeypatch supervisor step to record feedback
orig = SupervisorExecutor.step
recs = []
def step(self, *a, **k):
    out = orig(self, *a, **k)
    fb = self.feedback()
    recs.append((fb.filtered_residual, fb.filtered_contact_force))
    return out
SupervisorExecutor.step = step
r = rb.run_one(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), record=True)
recs = np.array(recs)
st = r["_states"]
for i in range(0, len(recs), 100):
    print(i, st[i], r["_faults"][i], "resid %.2f contact %.1f qd %.2f" % (recs[i,0], recs[i,1], np.max(np.abs(r["_log"]["qd"][i]))))
print("max residual before trip", recs[:,0].max())
