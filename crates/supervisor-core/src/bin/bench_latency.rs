//! Pure-Rust latency benchmark for Supervisor::step().
use supervisor_core::triple_buffer::triple_buffer;
use supervisor_core::*;
use std::time::Instant;

fn make_chunk(seq: u64, dof: u8, now: u64, base: f64) -> ActionChunk {
    let mut c = ActionChunk::default();
    c.obs_timestamp_ns = now.saturating_sub(20_000_000);
    c.generated_at_ns = now;
    c.received_at_ns = now;
    c.execute_at_ns = now;
    c.sequence = seq;
    c.valid_from_ns = 0;
    c.valid_until_ns = now + 200_000_000;
    c.dt_ns = 20_000_000;
    c.horizon = 10;
    c.dof = dof;
    c.has_gains = true;
    for h in 0..10 {
        for j in 0..dof as usize {
            let t = h as f64 * 0.02;
            c.q_des[h][j] = base + 0.3 * (t * 2.0 + seq as f64 * 0.01).sin();
            c.qd_des[h][j] = 0.6 * (t * 2.0 + seq as f64 * 0.01).cos();
        }
    }
    for j in 0..dof as usize {
        c.kp[j] = 200.0;
        c.kd[j] = 25.0;
    }
    c
}

fn pct(sorted: &[u64], p: f64) -> f64 {
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx] as f64 / 1000.0
}

fn run(mode: ControlMode, dof: u8, n: usize) {
    let cfg = SupervisorConfig::generic(mode, dof);
    let (mut prod, cons) = triple_buffer::<ActionChunk>();
    let mut sup = Supervisor::new(cfg);
    sup.attach_consumer(cons);
    let mut obs = Observation::default();
    obs.dof = dof;
    let mut lat = Vec::with_capacity(n);
    let mut seq = 0u64;
    let mut misses = 0usize;
    // warmup
    for i in 0..2000u64 {
        let now = i * 1_000_000;
        if i % 20 == 0 {
            seq += 1;
            prod.publish(make_chunk(seq, dof, now, 0.0));
        }
        sup.step(&obs, now);
    }
    let t_start = 2000u64;
    for i in 0..n as u64 {
        let k = t_start + i;
        let now = k * 1_000_000;
        // 20 Hz chunks, with periodic 250 ms outages every 2 s to exercise degraded/rejoin paths
        let phase = (k % 2000) as i64;
        let outage = phase >= 1000 && phase < 1250;
        if k % 20 == 0 && !outage {
            seq += 1;
            prod.publish(make_chunk(seq, dof, now, 0.0));
        }
        for j in 0..dof as usize {
            obs.q_meas[j] = sup.feedback().q_cmd[j];
            obs.gravity[j] = 2.0;
        }
        obs.timestamp_ns = now;
        let t0 = Instant::now();
        let out = sup.step(&obs, now);
        let el = t0.elapsed().as_nanos() as u64;
        std::hint::black_box(&out);
        lat.push(el);
        if el > 1_000_000 {
            misses += 1;
        }
        if sup.state() == State::SafeHold && i % 50 == 0 {
            sup.request_recovery(sup.fault_generation());
        }
    }
    lat.sort_unstable();
    let name = if mode == ControlMode::Position { "PositionAdapter" } else { "TorqueAdapter" };
    println!(
        "{} (dof={}): n={} P50={:.3}us P99={:.3}us P99.9={:.3}us P99.99={:.3}us Max={:.3}us deadline_misses(>1ms)={} final_state={:?} committed={} rejected={}",
        name,
        dof,
        n,
        pct(&lat, 0.50),
        pct(&lat, 0.99),
        pct(&lat, 0.999),
        pct(&lat, 0.9999),
        *lat.last().unwrap() as f64 / 1000.0,
        misses,
        sup.state(),
        sup.feedback().chunks_committed,
        sup.feedback().chunks_rejected
    );
}

fn main() {
    let n = 200_000;
    run(ControlMode::Position, 14, n);
    run(ControlMode::Torque, 7, n);
}
