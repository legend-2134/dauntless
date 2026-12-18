#![cfg_attr(any(target_os = "solana", target_arch = "bpf"), no_std)]
//! Permissionless Third-Party Compute + `vminfer` Fraud-Proof Court (`ComputeCourt`).
//!
//! Pinocchio sBPFv3 Solana program providing:
//! - Bonded GPU node registry (`RegisterNode`, `TopUpBond`, `RequestUnbond`, `WithdrawBond`)
//! - Off-chain signed Commitment Receipts + Per-Chunk Payment Vouchers
//! - Interactive 6-round Bisection Court (`OpenDispute`, `BisectStep`, `TimeoutSlash`, `ResolveSingleTile`)
//!   verifying single disputed 20-bit integer Q4_K_M tiles using `unbound-vminfer-prog` tile math
//! - Per-Chunk Payment Voucher Escrow with 5-10% protocol take-rate & 1% watchtower commit-reveal
//!   spot-check lottery pool.

pub mod processor;
pub mod receipt;
pub mod state;
pub mod tile;

#[cfg(not(any(target_os = "solana", target_arch = "bpf")))]
pub mod watchtower;

pub use processor::process_instruction;
pub use receipt::*;
pub use state::*;
pub use tile::*;

#[cfg(not(feature = "no-entrypoint"))]
pinocchio::program_entrypoint!(process_instruction);

#[cfg(not(feature = "no-entrypoint"))]
pinocchio::no_allocator!();

#[cfg(all(
    not(feature = "no-entrypoint"),
    not(test),
    any(target_os = "solana", target_arch = "bpf")
))]
pinocchio::nostd_panic_handler!();
