//! Deterministic Execution Supervisor core (v2.2 frozen spec).
//! Pure `std`, zero external dependencies.
#![deny(unsafe_op_in_unsafe_fn)]

pub mod adapters;
pub mod blackbox;
pub mod sha256;
pub mod supervisor;
pub mod triple_buffer;
pub mod types;
pub mod validation;

pub use supervisor::Supervisor;
pub use triple_buffer::{triple_buffer, Consumer, Producer};
pub use types::*;

pub mod replay;
pub use replay::{replay_and_verify, ReplayReport};
