use anyhow::{anyhow, Result};
use sha2::{Digest, Sha256};
use solana_address::Address;
use solana_keypair::Keypair;
use solana_signer::Signer;
use std::path::Path;

const HD_DOMAIN: &[u8] = b"UNBOUND_HD_FEE_PAYER_V1";

/// Deterministically derives `count` ephemeral Ed25519 fee-payer keypairs from `master`.
/// Because derivation is deterministic, crashing mid-blast and restarting with the same
/// master keypair recovers all wallets so `sweep` never strands lamport dust.
pub fn derive_ephemeral_wallets(master: &Keypair, count: usize) -> Vec<Keypair> {
    let master_bytes = master.to_bytes();
    let master_secret = &master_bytes[0..32];
    (0..count)
        .map(|idx| {
            let mut h = Sha256::new();
            h.update(HD_DOMAIN);
            h.update(master_secret);
            h.update((idx as u32).to_le_bytes());
            let seed: [u8; 32] = h.finalize().into();
            Keypair::new_from_array(seed)
        })
        .collect()
}

/// Loads a standard Solana CLI JSON keypair file (`[u8; 64]`).
pub fn load_keypair_file(path: &Path) -> Result<Keypair> {
    let raw = std::fs::read_to_string(path)?;
    let bytes: Vec<u8> = serde_json::from_str(&raw)?;
    if bytes.len() != 64 {
        return Err(anyhow!(
            "expected 64-byte Solana keypair JSON at {:?}, got {} bytes",
            path,
            bytes.len()
        ));
    }
    let arr: [u8; 64] = bytes.try_into().unwrap();
    Keypair::try_from(arr.as_slice()).map_err(|e| anyhow!("invalid keypair bytes: {e}"))
}

/// Computes the canonical `ManifestPDA` address and bump for `(program_id, model_id)`.
pub fn derive_manifest_pda(program_id: &Address, model_id: u16) -> (Address, u8) {
    Address::find_program_address(
        &[unbound_common::MANIFEST_SEED_PREFIX, &model_id.to_le_bytes()],
        program_id,
    )
}

/// Returns the deterministic wallet index assigned to `chunk_idx` (`chunk_idx % n_wallets`).
pub fn wallet_for_chunk(chunk_idx: u32, n_wallets: usize) -> usize {
    (chunk_idx as usize) % n_wallets
}

/// Computes lamports needed to fund one ephemeral wallet with safety margin.
pub fn recommended_wallet_lamports(chunks_per_wallet: u64, priority_lamports_per_tx: u64) -> u64 {
    let per_tx = 5_000u64.saturating_add(priority_lamports_per_tx);
    // 2x margin covers retries + final sweep fee + rent safety
    chunks_per_wallet
        .saturating_mul(per_tx)
        .saturating_mul(2)
        .saturating_add(100_000)
}

pub fn pubkeys(wallets: &[Keypair]) -> Vec<Address> {
    wallets.iter().map(|w| w.pubkey()).collect()
}
