//! In-VM inference core: pure-integer, `no_std`, deterministic.

pub mod arch;
pub mod engine;
pub mod fx;
pub mod kernels;
pub mod layout;

#[cfg(feature = "std")]
pub mod client;
#[cfg(feature = "std")]
pub mod gguf;
#[cfg(feature = "std")]
pub mod host;
#[cfg(feature = "std")]
pub mod index;
#[cfg(feature = "std")]
pub mod mini;
