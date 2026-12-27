import ctypes as C, os
LIB = os.path.join(os.path.dirname(__file__), "..", "target", "release", "libsupervisor_ffi.so")
lib = C.CDLL(LIB)
D, H = 16, 32

class Obs(C.Structure):
    _fields_ = [("timestamp_ns", C.c_uint64), ("state_version", C.c_uint64), ("dof", C.c_uint8), ("_pad", C.c_uint8*7),
                ("q_meas", C.c_double*D), ("qd_meas", C.c_double*D), ("qdd_meas", C.c_double*D),
                ("tau_meas", C.c_double*D), ("gravity", C.c_double*D), ("contact_force", C.c_double)]
class Chunk(C.Structure):
    _fields_ = [("obs_timestamp_ns", C.c_uint64), ("generated_at_ns", C.c_uint64), ("received_at_ns", C.c_uint64),
                ("execute_at_ns", C.c_uint64), ("state_version", C.c_uint64), ("sequence", C.c_uint64),
                ("valid_from_ns", C.c_uint64), ("valid_until_ns", C.c_uint64), ("dt_ns", C.c_uint64),
                ("horizon", C.c_uint16), ("dof", C.c_uint8), ("has_gains", C.c_uint8), ("_pad", C.c_uint8*4),
                ("q_des", (C.c_double*D)*H), ("qd_des", (C.c_double*D)*H), ("tau_ff", (C.c_double*D)*H),
                ("kp", C.c_double*D), ("kd", C.c_double*D)]
class Cmd(C.Structure):
    _fields_ = [("cycle", C.c_uint64), ("now_ns", C.c_uint64), ("mode", C.c_uint8), ("state", C.c_uint8),
                ("fault_reason", C.c_uint8), ("last_reject", C.c_uint8), ("_pad", C.c_uint8*4),
                ("fault_generation", C.c_uint64), ("replan_count", C.c_uint32), ("_pad2", C.c_uint8*4),
                ("q_cmd", C.c_double*D), ("qd_cmd", C.c_double*D), ("qdd_cmd", C.c_double*D),
                ("tau_cmd", C.c_double*D), ("kp", C.c_double*D), ("kd", C.c_double*D)]
class Fb(C.Structure):
    _fields_ = [("cycle", C.c_uint64), ("state", C.c_uint8), ("fault_reason", C.c_uint8), ("_pad", C.c_uint8*6),
                ("fault_generation", C.c_uint64), ("last_accepted_seq", C.c_uint64), ("replan_count", C.c_uint32),
                ("_pad2", C.c_uint8*4), ("chunks_committed", C.c_uint64), ("chunks_rejected", C.c_uint64),
                ("dropped_chunks_total", C.c_uint64), ("recovery_count", C.c_uint64),
                ("first_recovery_cmd_jump", C.c_double), ("filtered_contact_force", C.c_double),
                ("filtered_residual", C.c_double), ("blackbox_records", C.c_uint64),
                ("blackbox_overflow", C.c_uint8), ("_pad3", C.c_uint8*7)]

lib.supervisor_create.restype = C.c_void_p
lib.supervisor_create.argtypes = [C.c_uint8, C.c_uint8, C.c_uint64]
lib.supervisor_destroy.argtypes = [C.c_void_p]
lib.supervisor_push_chunk.argtypes = [C.c_void_p, C.POINTER(Chunk)]
lib.supervisor_step.argtypes = [C.c_void_p, C.POINTER(Obs), C.c_uint64, C.POINTER(Cmd)]
lib.supervisor_request_recovery.argtypes = [C.c_void_p, C.c_uint64]
lib.supervisor_get_feedback.argtypes = [C.c_void_p, C.POINTER(Fb)]
lib.supervisor_verify_replay.argtypes = [C.c_void_p, C.c_char_p, C.c_char_p]
lib.supervisor_blackbox_len.argtypes = [C.c_void_p]; lib.supervisor_blackbox_len.restype = C.c_uint64

for name, cls, fn in [("Obs", Obs, "observation"), ("Chunk", Chunk, "chunk"), ("Cmd", Cmd, "command"), ("Fb", Fb, "feedback")]:
    rs = getattr(lib, "supervisor_sizeof_" + fn)()
    print(name, "ctypes", C.sizeof(cls), "rust", rs, "OK" if C.sizeof(cls) == rs else "MISMATCH")
    assert C.sizeof(cls) == rs

STATES = ["Init","Tracking","DegradedExtrapolate","RejoinValidation","SafeHold","Recovering","Fault"]
for mode, dof, label in [(0, 14, "G1 PositionAdapter"), (1, 7, "Panda TorqueAdapter")]:
    h = lib.supervisor_create(mode, dof, 32 << 20)
    assert h
    obs, cmd, ch = Obs(), Cmd(), Chunk()
    obs.dof = dof
    seq = 0
    seen = set()
    for k in range(3000):
        now = k * 1_000_000
        outage = 1200 <= k < 1450
        if k % 25 == 0 and not outage:
            seq += 1
            ch = Chunk()
            ch.obs_timestamp_ns = max(0, now - 20_000_000); ch.generated_at_ns = now; ch.received_at_ns = now
            ch.execute_at_ns = now; ch.sequence = seq; ch.valid_until_ns = now + 150_000_000
            ch.dt_ns = 20_000_000; ch.horizon = 8; ch.dof = dof; ch.has_gains = 1
            for i in range(8):
                for j in range(dof):
                    ch.q_des[i][j] = 0.2
                    ch.kp[j] = 200; ch.kd[j] = 20
            lib.supervisor_push_chunk(h, C.byref(ch))
        for j in range(dof):
            obs.gravity[j] = 3.0
            obs.q_meas[j] = cmd.q_cmd[j]
        assert lib.supervisor_step(h, C.byref(obs), now, C.byref(cmd)) == 0
        seen.add(STATES[cmd.state])
    fb = Fb(); lib.supervisor_get_feedback(h, C.byref(fb))
    live, rep = C.create_string_buffer(32), C.create_string_buffer(32)
    ok = lib.supervisor_verify_replay(h, live, rep)
    print(f"{label}: final={STATES[cmd.state]} states_seen={sorted(seen)} committed={fb.chunks_committed} rejected={fb.chunks_rejected} "
          f"records={fb.blackbox_records} bytes={lib.supervisor_blackbox_len(h)} replay_ok={ok} sha={live.raw.hex()} match={live.raw == rep.raw}")
    assert ok == 1
    lib.supervisor_destroy(h)
print("ctypes smoke OK")
