//! Field-by-field little-endian black-box recording into a pre-allocated buffer.
//!
//! Record layout (all little-endian, no padding assumptions):
//!   u8  tag = 0xB1
//!   u64 now_ns
//!   Observation (field by field)
//!   u8  has_chunk ; [ActionChunk]
//!   u8  has_recovery ; [u64 expected_gen]
//!   -- output --
//!   ControlCommand (field by field)
//!
//! The buffer is allocated once at construction; recording never allocates.
//! When full, `overflow` is set and further records are dropped (counted).

use crate::sha256::Sha256;
use crate::types::*;

pub const TAG_RECORD: u8 = 0xB1;

pub struct BlackBox {
    buf: Vec<u8>,
    len: usize,
    pub records: u64,
    pub dropped_records: u64,
    pub overflow: bool,
    enabled: bool,
}

// ---------- writers ----------
#[inline]
fn put(buf: &mut [u8], len: &mut usize, bytes: &[u8]) -> bool {
    if *len + bytes.len() > buf.len() {
        return false;
    }
    buf[*len..*len + bytes.len()].copy_from_slice(bytes);
    *len += bytes.len();
    true
}
#[inline]
pub fn put_u8(buf: &mut Vec<u8>, v: u8) {
    buf.push(v);
}
#[inline]
pub fn put_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}
#[inline]
pub fn put_f64(buf: &mut Vec<u8>, v: f64) {
    buf.extend_from_slice(&v.to_bits().to_le_bytes());
}

pub fn encode_observation(o: &Observation, out: &mut Vec<u8>) {
    put_u64(out, o.timestamp_ns);
    put_u64(out, o.state_version);
    put_u8(out, o.dof);
    for a in [&o.q_meas, &o.qd_meas, &o.qdd_meas, &o.tau_meas, &o.gravity] {
        for v in a.iter() {
            put_f64(out, *v);
        }
    }
    put_f64(out, o.contact_force);
}

pub fn encode_chunk(c: &ActionChunk, out: &mut Vec<u8>) {
    for v in [
        c.obs_timestamp_ns,
        c.generated_at_ns,
        c.received_at_ns,
        c.execute_at_ns,
        c.state_version,
        c.sequence,
        c.valid_from_ns,
        c.valid_until_ns,
        c.dt_ns,
    ] {
        put_u64(out, v);
    }
    out.extend_from_slice(&c.horizon.to_le_bytes());
    put_u8(out, c.dof);
    put_u8(out, c.has_gains as u8);
    for m in [&c.q_des, &c.qd_des, &c.tau_ff] {
        for row in m.iter() {
            for v in row.iter() {
                put_f64(out, *v);
            }
        }
    }
    for v in c.kp.iter() {
        put_f64(out, *v);
    }
    for v in c.kd.iter() {
        put_f64(out, *v);
    }
}

pub fn encode_command(c: &ControlCommand, out: &mut Vec<u8>) {
    put_u64(out, c.cycle);
    put_u64(out, c.now_ns);
    put_u8(out, c.mode as u8);
    put_u8(out, c.state as u8);
    put_u8(out, c.fault_reason as u8);
    put_u64(out, c.fault_generation);
    out.extend_from_slice(&c.replan_count.to_le_bytes());
    put_u8(out, c.last_reject as u8);
    for a in [&c.q_cmd, &c.qd_cmd, &c.qdd_cmd, &c.tau_cmd, &c.kp, &c.kd] {
        for v in a.iter() {
            put_f64(out, *v);
        }
    }
}

// ---------- readers ----------
pub struct Reader<'a> {
    pub b: &'a [u8],
    pub pos: usize,
}
impl<'a> Reader<'a> {
    pub fn new(b: &'a [u8]) -> Self {
        Reader { b, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if self.pos + n > self.b.len() {
            return None;
        }
        let s = &self.b[self.pos..self.pos + n];
        self.pos += n;
        Some(s)
    }
    pub fn u8(&mut self) -> Option<u8> {
        self.take(1).map(|s| s[0])
    }
    pub fn u16(&mut self) -> Option<u16> {
        self.take(2).map(|s| u16::from_le_bytes([s[0], s[1]]))
    }
    pub fn u32(&mut self) -> Option<u32> {
        self.take(4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    pub fn u64(&mut self) -> Option<u64> {
        let s = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(s);
        Some(u64::from_le_bytes(a))
    }
    pub fn f64(&mut self) -> Option<f64> {
        self.u64().map(f64::from_bits)
    }
}

pub fn decode_observation(r: &mut Reader) -> Option<Observation> {
    let mut o = Observation::default();
    o.timestamp_ns = r.u64()?;
    o.state_version = r.u64()?;
    o.dof = r.u8()?;
    for which in 0..5 {
        for j in 0..MAX_DOF {
            let v = r.f64()?;
            match which {
                0 => o.q_meas[j] = v,
                1 => o.qd_meas[j] = v,
                2 => o.qdd_meas[j] = v,
                3 => o.tau_meas[j] = v,
                _ => o.gravity[j] = v,
            }
        }
    }
    o.contact_force = r.f64()?;
    Some(o)
}

pub fn decode_chunk(r: &mut Reader) -> Option<ActionChunk> {
    let mut c = ActionChunk::default();
    c.obs_timestamp_ns = r.u64()?;
    c.generated_at_ns = r.u64()?;
    c.received_at_ns = r.u64()?;
    c.execute_at_ns = r.u64()?;
    c.state_version = r.u64()?;
    c.sequence = r.u64()?;
    c.valid_from_ns = r.u64()?;
    c.valid_until_ns = r.u64()?;
    c.dt_ns = r.u64()?;
    c.horizon = r.u16()?;
    c.dof = r.u8()?;
    c.has_gains = r.u8()? != 0;
    for which in 0..3 {
        for h in 0..MAX_HORIZON {
            for j in 0..MAX_DOF {
                let v = r.f64()?;
                match which {
                    0 => c.q_des[h][j] = v,
                    1 => c.qd_des[h][j] = v,
                    _ => c.tau_ff[h][j] = v,
                }
            }
        }
    }
    for j in 0..MAX_DOF {
        c.kp[j] = r.f64()?;
    }
    for j in 0..MAX_DOF {
        c.kd[j] = r.f64()?;
    }
    Some(c)
}

pub fn decode_command(r: &mut Reader) -> Option<ControlCommand> {
    let mut c = ControlCommand::default();
    c.cycle = r.u64()?;
    c.now_ns = r.u64()?;
    c.mode = ControlMode::from_u8(r.u8()?)?;
    c.state = State::from_u8(r.u8()?)?;
    c.fault_reason = FaultReason::from_u8(r.u8()?)?;
    c.fault_generation = r.u64()?;
    c.replan_count = r.u32()?;
    c.last_reject = RejectReason::from_u8(r.u8()?)?;
    for which in 0..6 {
        for j in 0..MAX_DOF {
            let v = r.f64()?;
            match which {
                0 => c.q_cmd[j] = v,
                1 => c.qd_cmd[j] = v,
                2 => c.qdd_cmd[j] = v,
                3 => c.tau_cmd[j] = v,
                4 => c.kp[j] = v,
                _ => c.kd[j] = v,
            }
        }
    }
    Some(c)
}

/// One decoded input event.
pub struct Record {
    pub now_ns: u64,
    pub obs: Observation,
    pub chunk: Option<ActionChunk>,
    pub recovery: Option<u64>,
    pub output: ControlCommand,
}

pub fn decode_record(r: &mut Reader) -> Option<Record> {
    let tag = r.u8()?;
    if tag != TAG_RECORD {
        return None;
    }
    let now_ns = r.u64()?;
    let obs = decode_observation(r)?;
    let chunk = if r.u8()? != 0 { Some(decode_chunk(r)?) } else { None };
    let recovery = if r.u8()? != 0 { Some(r.u64()?) } else { None };
    let output = decode_command(r)?;
    Some(Record { now_ns, obs, chunk, recovery, output })
}

impl BlackBox {
    /// Pre-allocate `capacity_bytes`. `enabled=false` disables recording.
    pub fn new(capacity_bytes: usize, enabled: bool) -> Self {
        let mut buf = Vec::new();
        if enabled {
            buf.resize(capacity_bytes, 0u8);
        }
        BlackBox { buf, len: 0, records: 0, dropped_records: 0, overflow: false, enabled }
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Append one record. Never allocates; uses a scratch Vec? No — encodes
    /// directly into the preallocated buffer via a temporary stack approach.
    /// To keep it simple and allocation-free we encode into a thread-free
    /// scratch stored inside the struct.
    pub fn record(
        &mut self,
        now_ns: u64,
        obs: &Observation,
        chunk: Option<&ActionChunk>,
        recovery: Option<u64>,
        out: &ControlCommand,
    ) {
        if !self.enabled {
            return;
        }
        // Encode into a stack buffer.
        let mut tmp = [0u8; RECORD_MAX];
        let mut n = 0usize;
        let mut ok = put(&mut tmp, &mut n, &[TAG_RECORD]);
        ok &= put(&mut tmp, &mut n, &now_ns.to_le_bytes());
        // observation
        ok &= put(&mut tmp, &mut n, &obs.timestamp_ns.to_le_bytes());
        ok &= put(&mut tmp, &mut n, &obs.state_version.to_le_bytes());
        ok &= put(&mut tmp, &mut n, &[obs.dof]);
        for a in [&obs.q_meas, &obs.qd_meas, &obs.qdd_meas, &obs.tau_meas, &obs.gravity] {
            for v in a.iter() {
                ok &= put(&mut tmp, &mut n, &v.to_bits().to_le_bytes());
            }
        }
        ok &= put(&mut tmp, &mut n, &obs.contact_force.to_bits().to_le_bytes());
        match chunk {
            Some(c) => {
                ok &= put(&mut tmp, &mut n, &[1]);
                for v in [
                    c.obs_timestamp_ns,
                    c.generated_at_ns,
                    c.received_at_ns,
                    c.execute_at_ns,
                    c.state_version,
                    c.sequence,
                    c.valid_from_ns,
                    c.valid_until_ns,
                    c.dt_ns,
                ] {
                    ok &= put(&mut tmp, &mut n, &v.to_le_bytes());
                }
                ok &= put(&mut tmp, &mut n, &c.horizon.to_le_bytes());
                ok &= put(&mut tmp, &mut n, &[c.dof, c.has_gains as u8]);
                for m in [&c.q_des, &c.qd_des, &c.tau_ff] {
                    for row in m.iter() {
                        for v in row.iter() {
                            ok &= put(&mut tmp, &mut n, &v.to_bits().to_le_bytes());
                        }
                    }
                }
                for v in c.kp.iter().chain(c.kd.iter()) {
                    ok &= put(&mut tmp, &mut n, &v.to_bits().to_le_bytes());
                }
            }
            None => ok &= put(&mut tmp, &mut n, &[0]),
        }
        match recovery {
            Some(g) => {
                ok &= put(&mut tmp, &mut n, &[1]);
                ok &= put(&mut tmp, &mut n, &g.to_le_bytes());
            }
            None => ok &= put(&mut tmp, &mut n, &[0]),
        }
        // output
        ok &= put(&mut tmp, &mut n, &out.cycle.to_le_bytes());
        ok &= put(&mut tmp, &mut n, &out.now_ns.to_le_bytes());
        ok &= put(&mut tmp, &mut n, &[out.mode as u8, out.state as u8, out.fault_reason as u8]);
        ok &= put(&mut tmp, &mut n, &out.fault_generation.to_le_bytes());
        ok &= put(&mut tmp, &mut n, &out.replan_count.to_le_bytes());
        ok &= put(&mut tmp, &mut n, &[out.last_reject as u8]);
        for a in [&out.q_cmd, &out.qd_cmd, &out.qdd_cmd, &out.tau_cmd, &out.kp, &out.kd] {
            for v in a.iter() {
                ok &= put(&mut tmp, &mut n, &v.to_bits().to_le_bytes());
            }
        }
        if !ok || self.len + n > self.buf.len() {
            self.overflow = true;
            self.dropped_records += 1;
            return;
        }
        self.buf[self.len..self.len + n].copy_from_slice(&tmp[..n]);
        self.len += n;
        self.records += 1;
    }

    pub fn bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }

    /// SHA-256 over the recorded OUTPUT stream (commands), decoded field-wise
    /// so the hash covers outputs only.
    pub fn output_hash(&self) -> [u8; 32] {
        hash_outputs(self.bytes())
    }
}

/// Max encoded record size: header + obs + chunk + recovery + command.
pub const RECORD_MAX: usize = 1
    + 8
    + (8 + 8 + 1 + 5 * 8 * MAX_DOF + 8)
    + 1
    + (9 * 8 + 2 + 1 + 3 * 8 * MAX_DOF * MAX_HORIZON + 2 * 8 * MAX_DOF)
    + 1
    + 8
    + (8 + 8 + 3 + 8 + 4 + 1 + 6 * 8 * MAX_DOF)
    + 16;

/// Hash the output commands of a record stream.
pub fn hash_outputs(bytes: &[u8]) -> [u8; 32] {
    let mut r = Reader::new(bytes);
    let mut h = Sha256::new();
    let mut enc = Vec::with_capacity(1024);
    while r.pos < r.b.len() {
        match decode_record(&mut r) {
            Some(rec) => {
                enc.clear();
                encode_command(&rec.output, &mut enc);
                h.update(&enc);
            }
            None => break,
        }
    }
    h.finalize()
}
