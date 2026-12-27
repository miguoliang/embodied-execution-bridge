use supervisor_core::triple_buffer::triple_buffer;
use supervisor_core::*;

const DT: u64 = 1_000_000;

fn chunk(seq: u64, dof: u8, exec: u64, horizon_ns: u64, target: f64) -> ActionChunk {
    let mut c = ActionChunk::default();
    c.obs_timestamp_ns = exec.saturating_sub(10_000_000);
    c.generated_at_ns = exec;
    c.received_at_ns = exec;
    c.execute_at_ns = exec;
    c.sequence = seq;
    c.valid_from_ns = 0;
    c.valid_until_ns = exec + horizon_ns;
    c.dt_ns = 20_000_000;
    c.horizon = ((horizon_ns / c.dt_ns) as u16).clamp(1, 32);
    c.dof = dof;
    for h in 0..c.horizon as usize {
        for j in 0..dof as usize {
            c.q_des[h][j] = target;
            c.qd_des[h][j] = 0.0;
        }
    }
    c
}

struct Sim {
    sup: Supervisor,
    obs: Observation,
    t: u64,
}

impl Sim {
    fn new(mode: ControlMode, dof: u8) -> Self {
        let cfg = SupervisorConfig::generic(mode, dof);
        let mut obs = Observation::default();
        obs.dof = dof;
        Sim { sup: Supervisor::with_blackbox(cfg, 64 << 20, true), obs, t: 0 }
    }
    fn step(&mut self) -> ControlCommand {
        self.obs.timestamp_ns = self.t;
        // plant follows command (position) — simple
        let out = self.sup.step(&self.obs, self.t);
        for j in 0..self.obs.dof as usize {
            self.obs.q_meas[j] = out.q_cmd[j];
            self.obs.qd_meas[j] = out.qd_cmd[j];
        }
        self.t += DT;
        out
    }
    fn run(&mut self, n: usize) -> ControlCommand {
        let mut o = ControlCommand::default();
        for _ in 0..n {
            o = self.step();
        }
        o
    }
}

#[test]
fn init_to_tracking_and_commit_only_sequence() {
    let mut s = Sim::new(ControlMode::Position, 7);
    assert_eq!(s.sup.state(), State::Init);
    s.run(5);
    assert_eq!(s.sup.state(), State::Init);
    s.sup.submit_chunk(chunk(1, 7, s.t, 400_000_000, 0.2));
    s.step();
    assert_eq!(s.sup.state(), State::Tracking);
    assert_eq!(s.sup.last_accepted_seq(), 1);
    // stale sequence rejected, seq unchanged
    s.sup.submit_chunk(chunk(1, 7, s.t, 400_000_000, 0.2));
    let o = s.step();
    assert_eq!(o.last_reject, RejectReason::StaleSequence);
    assert_eq!(s.sup.last_accepted_seq(), 1);
    // structurally invalid chunk with higher seq does not advance seq
    let mut bad = chunk(5, 7, s.t, 400_000_000, 0.2);
    bad.q_des[0][0] = f64::NAN;
    s.sup.submit_chunk(bad);
    let o = s.step();
    assert_eq!(o.last_reject, RejectReason::NonFinite);
    assert_eq!(s.sup.last_accepted_seq(), 1);
    // seq 2 accepted afterwards (rejected seq 5 did not advance)
    s.sup.submit_chunk(chunk(2, 7, s.t, 400_000_000, 0.25));
    s.step();
    assert_eq!(s.sup.last_accepted_seq(), 2);
}

#[test]
fn structural_checks() {
    let cfg = SupervisorConfig::generic(ControlMode::Position, 7);
    let mut c = chunk(1, 7, 0, 200_000_000, 0.0);
    assert!(validation::check_structural(&c, 7).is_ok());
    c.horizon = 0;
    assert_eq!(validation::check_structural(&c, 7), Err(RejectReason::BadHorizon));
    c.horizon = 33;
    assert_eq!(validation::check_structural(&c, 7), Err(RejectReason::BadHorizon));
    c.horizon = 5;
    c.dt_ns = 0;
    assert_eq!(validation::check_structural(&c, 7), Err(RejectReason::BadDt));
    c.dt_ns = u64::MAX;
    assert_eq!(validation::check_structural(&c, 7), Err(RejectReason::TimestampOverflow));
    c.dt_ns = 20_000_000;
    assert_eq!(validation::check_structural(&c, 6), Err(RejectReason::DofMismatch));
    c.valid_until_ns = 0;
    c.valid_from_ns = 10;
    assert_eq!(validation::check_structural(&c, 7), Err(RejectReason::BadValidityWindow));
    let _ = cfg;
}

#[test]
fn starvation_degrades_then_rejoins() {
    let mut s = Sim::new(ControlMode::Position, 7);
    s.sup.submit_chunk(chunk(1, 7, 0, 100_000_000, 0.1));
    s.run(50);
    assert_eq!(s.sup.state(), State::Tracking);
    s.run(80); // chunk ends at 100ms
    assert_eq!(s.sup.state(), State::DegradedExtrapolate);
    // fresh chunk close to measured -> rejoin
    let q = s.obs.q_meas[0];
    s.sup.submit_chunk(chunk(2, 7, s.t, 300_000_000, q));
    s.step();
    assert_eq!(s.sup.state(), State::Tracking);
    assert_eq!(s.sup.replan_count(), 1);
    assert_eq!(s.sup.last_accepted_seq(), 2);
    // stable tracking for >50ms resets replan_count
    s.run(60);
    assert_eq!(s.sup.replan_count(), 0);
}

#[test]
fn rejoin_unreachable_rejected_without_commit() {
    let mut s = Sim::new(ControlMode::Position, 7);
    s.sup.submit_chunk(chunk(1, 7, 0, 100_000_000, 0.1));
    s.run(130);
    assert_eq!(s.sup.state(), State::DegradedExtrapolate);
    s.sup.submit_chunk(chunk(2, 7, s.t, 300_000_000, 1.5)); // far away
    let o = s.step();
    assert_eq!(o.last_reject, RejectReason::RejoinUnreachable);
    assert_eq!(s.sup.state(), State::DegradedExtrapolate);
    assert_eq!(s.sup.last_accepted_seq(), 1);
}

/// Drive one degrade -> rejoin cycle. Returns state after.
fn degrade_and_rejoin(s: &mut Sim, seq: u64) {
    // wait until degraded
    let mut guard = 0;
    while s.sup.state() != State::DegradedExtrapolate && guard < 2000 {
        s.step();
        guard += 1;
    }
    assert_eq!(s.sup.state(), State::DegradedExtrapolate);
    let q = s.obs.q_meas[0];
    s.sup.submit_chunk(chunk(seq, 7, s.t, 40_000_000, q));
    s.step();
}

#[test]
fn replan_breaker_trips_on_third_attempt_and_never_auto_returns() {
    let mut s = Sim::new(ControlMode::Position, 7);
    s.sup.submit_chunk(chunk(1, 7, 0, 40_000_000, 0.1));
    s.step();
    degrade_and_rejoin(&mut s, 2);
    assert_eq!(s.sup.state(), State::Tracking);
    assert_eq!(s.sup.replan_count(), 1);
    degrade_and_rejoin(&mut s, 3);
    assert_eq!(s.sup.state(), State::Tracking);
    assert_eq!(s.sup.replan_count(), 2);
    degrade_and_rejoin(&mut s, 4);
    assert_eq!(s.sup.state(), State::SafeHold, "3rd replan attempt must latch");
    assert_eq!(s.sup.fault_reason(), FaultReason::UpstreamInstability);
    let gen = s.sup.fault_generation();
    assert_eq!(gen, 1);
    // never auto returns
    s.run(500);
    assert_eq!(s.sup.state(), State::SafeHold);

    // recovery with wrong generation rejected
    s.sup.request_recovery(gen + 7);
    s.step();
    assert_eq!(s.sup.state(), State::SafeHold);

    // correct generation but fewer than K=2 valid chunks -> rejected
    s.sup.request_recovery(gen);
    s.step();
    assert_eq!(s.sup.state(), State::SafeHold);

    let q = s.obs.q_meas[0];
    s.sup.submit_chunk(chunk(10, 7, s.t, 500_000_000, q));
    s.step();
    s.sup.submit_chunk(chunk(11, 7, s.t, 500_000_000, q));
    s.step();
    s.sup.request_recovery(gen);
    s.step();
    assert_eq!(s.sup.state(), State::Recovering);
    s.run(250);
    assert!(matches!(s.sup.state(), State::Tracking | State::Init));
    assert_eq!(s.sup.replan_count(), 0);
    assert!(s.sup.feedback().recovery_count == 1);
}

#[test]
fn hard_limit_latches_and_clearance_requires_200ms() {
    let mut s = Sim::new(ControlMode::Position, 7);
    s.sup.submit_chunk(chunk(1, 7, 0, 1_000_000_000, 0.1));
    s.run(20);
    assert_eq!(s.sup.state(), State::Tracking);
    s.obs.q_meas[0] = 3.5; // beyond hard limit 2.9
    s.step();
    assert_eq!(s.sup.state(), State::SafeHold);
    assert_eq!(s.sup.fault_reason(), FaultReason::HardLimitViolation);
    let gen = s.sup.fault_generation();
    // still outside: request rejected
    s.obs.q_meas[0] = 3.5;
    s.sup.request_recovery(gen);
    s.step();
    assert_eq!(s.sup.state(), State::SafeHold);
    // back inside soft limits, but < 200ms
    for _ in 0..100 {
        s.obs.q_meas[0] = 0.0;
        s.obs.qd_meas[0] = 0.0;
        s.step();
    }
    s.obs.q_meas[0] = 0.0;
    s.sup.request_recovery(gen);
    s.step();
    assert_eq!(s.sup.state(), State::SafeHold, "clearance window not yet 200ms");
    for _ in 0..120 {
        s.obs.q_meas[0] = 0.0;
        s.step();
    }
    s.sup.request_recovery(gen);
    s.step();
    assert_eq!(s.sup.state(), State::Recovering);
}

#[test]
fn new_fault_invalidates_old_recovery_token() {
    let mut s = Sim::new(ControlMode::Torque, 7);
    s.sup.submit_chunk(chunk(1, 7, 0, 2_000_000_000, 0.1));
    s.run(20);
    s.obs.q_meas[0] = 3.5;
    s.step();
    assert_eq!(s.sup.fault_reason(), FaultReason::HardLimitViolation);
    let gen1 = s.sup.fault_generation();
    // contact fault changes reason -> new generation
    s.obs.q_meas[0] = 0.0;
    s.obs.contact_force = 200.0;
    s.run(60);
    assert_eq!(s.sup.fault_reason(), FaultReason::ContactForceOverload);
    let gen2 = s.sup.fault_generation();
    assert!(gen2 > gen1);
    s.obs.contact_force = 0.0;
    s.run(300);
    s.sup.request_recovery(gen1);
    s.step();
    assert_eq!(s.sup.state(), State::SafeHold, "stale token must not clear newer fault");
    s.sup.request_recovery(gen2);
    s.step();
    assert_eq!(s.sup.state(), State::Recovering);
}

#[test]
fn torque_safe_state_is_gravity_plus_damping() {
    let mut s = Sim::new(ControlMode::Torque, 7);
    for j in 0..7 {
        s.obs.gravity[j] = 5.0 + j as f64;
        s.obs.qd_meas[j] = 0.1;
    }
    // Init -> safe hold command
    let mut o = ControlCommand::default();
    for _ in 0..400 {
        for j in 0..7 {
            s.obs.qd_meas[j] = 0.1;
        }
        o = s.sup.step(&s.obs, s.t);
        s.t += DT;
    }
    for j in 0..7 {
        let expect = 5.0 + j as f64 - 8.0 * 0.1;
        assert!((o.tau_cmd[j] - expect).abs() < 1e-6, "joint {} tau {} vs {}", j, o.tau_cmd[j], expect);
    }
}

#[test]
fn triple_buffer_integration_drop_oldest() {
    let (mut p, c) = triple_buffer::<ActionChunk>();
    let mut s = Sim::new(ControlMode::Position, 7);
    s.sup.attach_consumer(c);
    p.publish(chunk(1, 7, 0, 500_000_000, 0.1));
    p.publish(chunk(2, 7, 0, 500_000_000, 0.1));
    p.publish(chunk(3, 7, 0, 500_000_000, 0.1));
    s.step();
    assert_eq!(s.sup.last_accepted_seq(), 3);
    assert_eq!(s.sup.dropped_chunks_total(), 2);
}

#[test]
fn bit_exact_replay_sha256() {
    for (mode, dof) in [(ControlMode::Position, 14u8), (ControlMode::Torque, 7u8)] {
        let cfg = SupervisorConfig::generic(mode, dof);
        let mut s = Sim::new(mode, dof);
        let mut seq = 0;
        for k in 0..6000u64 {
            let phase = k % 1500;
            let outage = phase >= 700 && phase < 900;
            if k % 25 == 0 && !outage {
                seq += 1;
                let tgt = 0.2 * ((seq as f64) * 0.3).sin();
                s.sup.submit_chunk(chunk(seq, dof, s.t, 120_000_000, tgt));
            }
            if k == 3000 {
                s.obs.contact_force = 100.0;
            }
            if k == 3050 {
                s.obs.contact_force = 0.0;
            }
            if k == 3400 {
                let g = s.sup.fault_generation();
                s.sup.request_recovery(g);
            }
            if k == 3300 {
                let g = s.sup.fault_generation();
                s.sup.request_recovery(g + 1);
            }
            for j in 0..dof as usize {
                s.obs.gravity[j] = 3.0;
            }
            s.step();
        }
        let bb = &s.sup.blackbox;
        assert!(!bb.overflow);
        assert_eq!(bb.records, 6000);
        let bytes = bb.bytes().to_vec();
        let rep = replay_and_verify(cfg, &bytes);
        println!(
            "{:?}: records={} mismatches={} live={} replay={} bit_exact={}",
            mode,
            rep.records,
            rep.mismatches,
            sha256::hex(&rep.live_output_hash),
            sha256::hex(&rep.replay_output_hash),
            rep.bit_exact
        );
        assert!(rep.bit_exact);
        assert_eq!(rep.records, 6000);
        // tamper: flip one output byte -> must fail
        let mut bad = bytes.clone();
        let n = bad.len();
        bad[n - 1] ^= 0x01;
        let rep2 = replay_and_verify(cfg, &bad);
        assert!(!rep2.bit_exact, "tampered recording must not verify");
    }
}
