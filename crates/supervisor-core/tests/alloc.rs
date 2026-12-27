//! Counts heap allocations on the calling thread during Supervisor::step().
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use supervisor_core::*;

thread_local! {
    static COUNT: Cell<usize> = const { Cell::new(0) };
    static ON: Cell<bool> = const { Cell::new(false) };
}

struct Counting;
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let _ = ON.try_with(|o| {
            if o.get() {
                let _ = COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        let _ = ON.try_with(|o| {
            if o.get() {
                let _ = COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static A: Counting = Counting;

#[test]
fn step_is_allocation_free() {
    for (mode, dof) in [(ControlMode::Position, 14u8), (ControlMode::Torque, 7u8)] {
        let cfg = SupervisorConfig::generic(mode, dof);
        let (mut p, c) = triple_buffer::<ActionChunk>();
        let mut sup = Supervisor::with_blackbox(cfg, 64 << 20, true);
        sup.attach_consumer(c);
        let mut obs = Observation::default();
        obs.dof = dof;
        let mut seq = 0u64;
        let mut total_allocs = 0usize;
        for k in 0..20_000u64 {
            let now = k * 1_000_000;
            if k % 20 == 0 {
                seq += 1;
                let mut ch = ActionChunk::default();
                ch.generated_at_ns = now;
                ch.execute_at_ns = now;
                ch.sequence = seq;
                ch.valid_until_ns = now + if (k / 1000) % 3 == 2 { 10_000_000 } else { 100_000_000 };
                ch.dt_ns = 20_000_000;
                ch.horizon = 5;
                ch.dof = dof;
                p.publish(ch);
            }
            if k == 10_000 {
                obs.contact_force = 500.0;
            }
            if k == 10_100 {
                obs.contact_force = 0.0;
            }
            if k % 500 == 0 {
                sup.request_recovery(sup.fault_generation());
            }
            COUNT.with(|c| c.set(0));
            ON.with(|o| o.set(true));
            let out = sup.step(&obs, now);
            ON.with(|o| o.set(false));
            std::hint::black_box(&out);
            total_allocs += COUNT.with(|c| c.get());
            for j in 0..dof as usize {
                obs.q_meas[j] = out.q_cmd[j];
            }
        }
        println!("{:?}: allocations inside step over 20000 cycles = {}", mode, total_allocs);
        assert_eq!(total_allocs, 0);
        assert!(!sup.blackbox.overflow);
    }
}
