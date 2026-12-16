//! Off-chain quoter for DAUNTLESS-PROPAMM, shaped for `jupiter-amm-interface`.
//!
//! The quote is the program's own math: `unbound_common::propamm::quote_swap` (feature builder,
//! BitNet kernel, fee mapping, asymmetric curve) over the pool and active-brain bytes, at the slot
//! read from [`ClockRef`]. There are no RPC calls and no system-clock reads here, so a quote for
//! the state the program will see in the same slot is the exact output amount, to the raw unit.

use anyhow::{anyhow, bail, Context, Result};
use jupiter_amm_interface::{
    AccountMap, Amm, AmmContext, ClockRef, KeyedAccount, Quote, QuoteParams, Swap, SwapAndAccountMetas,
    SwapMode, SwapParams,
};
use rust_decimal::Decimal;
use solana_address::Address;
use solana_instruction::AccountMeta;
use std::sync::atomic::Ordering;
use unbound_common::onchain::REFLEX_WEIGHTS_BLOB_SIZE;
use unbound_common::propamm::{
    apply_swap, quote_swap, BrainHeader, PoolState, PropError, SwapQuote, BRAIN_HEADER_SIZE,
    BRAIN_PDA_SIZE, IX_SWAP, SPL_TOKEN_PROGRAM_ID, SWAP_DATA_LEN,
};

pub use unbound_common::propamm;

pub const LABEL: &str = "DAUNTLESS-PROPAMM";
/// Deployed Solana Mainnet PROPAMM program (2026-12-16, slot 482344939, upgrade authority
/// `95AJgLVTrJEWRTW8XeuRTj4v6EyCy4F3NEfWoeBH4QQ5`, `--max-len 115800`). Kept out of
/// `unbound-common` on purpose: that crate is compiled into the program, and editing it shifts
/// the reproducible `.so` hash away from the deployed `6c866713...`.
pub const PROGRAM_ID_STR: &str = "9hdUfAVfN1qJJ5RLaoa2TjK48CkXAsHYjnPn2btoLbpy";
/// [`PROGRAM_ID_STR`] as an address.
pub const PROGRAM_ID: Address = Address::new_from_array([
    0x81, 0x45, 0xf8, 0xe8, 0x34, 0x2a, 0x37, 0xc5, 0x31, 0x5c, 0xed, 0x05, 0x8e, 0x7e, 0xa3, 0xac,
    0xf9, 0x26, 0xd7, 0x51, 0x0b, 0xd2, 0x2d, 0x6b, 0xaa, 0x7e, 0x26, 0x27, 0x38, 0x37, 0xfe, 0x5e,
]);
pub const SWAP_ACCOUNTS_LEN: usize = 9;

/// Jupiter assigns a `Swap` variant when it lists a new venue; until then the router-facing
/// value is this placeholder. The account metas returned with it are exact.
pub fn placeholder_swap() -> Swap {
    Swap::TokenSwap
}

/// Brain weights kept in a `u64`-backed buffer so the kernel takes its aligned fast path.
#[derive(Clone)]
pub struct BrainBlob {
    words: Vec<u64>,
    pub generation: u32,
    pub weights_sha256: [u8; 32],
}

impl BrainBlob {
    pub fn from_account_data(data: &[u8]) -> Result<Self> {
        if data.len() != BRAIN_PDA_SIZE {
            bail!("brain account is {} bytes, expected {}", data.len(), BRAIN_PDA_SIZE);
        }
        let h = BrainHeader::load(data).map_err(|e| anyhow!("brain header: {e:?}"))?;
        if h.sealed != 1 {
            bail!("brain is not sealed");
        }
        Ok(Self::from_weights(&data[BRAIN_HEADER_SIZE..], h.generation, h.weights_sha256))
    }

    pub fn from_weights(weights: &[u8], generation: u32, weights_sha256: [u8; 32]) -> Self {
        let mut words = vec![0u64; REFLEX_WEIGHTS_BLOB_SIZE / 8];
        for (i, w) in words.iter_mut().enumerate() {
            *w = u64::from_le_bytes(weights[i * 8..i * 8 + 8].try_into().unwrap());
        }
        BrainBlob { words, generation, weights_sha256 }
    }

    pub fn bytes(&self) -> &[u8] {
        // SAFETY: a `Vec<u64>` viewed as bytes; same length * 8, any bit pattern is a valid u8.
        unsafe { std::slice::from_raw_parts(self.words.as_ptr() as *const u8, self.words.len() * 8) }
    }
}

/// Pure deterministic quote (no I/O): exactly what the program computes for this state and slot.
pub fn quote_exact_in(
    pool: &PoolState,
    brain: &BrainBlob,
    slot: u64,
    in_amount: u64,
    quote_to_base: bool,
) -> std::result::Result<SwapQuote, PropError> {
    quote_swap(pool, brain.bytes(), slot, in_amount, quote_to_base)
}

/// Rolls a local copy of the pool forward by one quoted swap (for multi-swap simulation).
pub fn simulate_exact_in(
    pool: &mut PoolState,
    brain: &BrainBlob,
    slot: u64,
    in_amount: u64,
    quote_to_base: bool,
) -> std::result::Result<SwapQuote, PropError> {
    let q = quote_exact_in(pool, brain, slot, in_amount, quote_to_base)?;
    apply_swap(pool, slot, &q)?;
    Ok(q)
}

/// Swap instruction data: `[0x01, in_amount u64, min_out u64, quote_to_base u8]`.
pub fn swap_ix_data(in_amount: u64, min_out: u64, quote_to_base: bool) -> [u8; SWAP_DATA_LEN] {
    let mut d = [0u8; SWAP_DATA_LEN];
    d[0] = IX_SWAP;
    d[1..9].copy_from_slice(&in_amount.to_le_bytes());
    d[9..17].copy_from_slice(&min_out.to_le_bytes());
    d[17] = quote_to_base as u8;
    d
}

#[derive(Clone)]
pub struct PropAmm {
    key: Address,
    program_id: Address,
    pool: PoolState,
    brain: Option<BrainBlob>,
    clock: ClockRef,
}

impl PropAmm {
    pub fn new(key: Address, program_id: Address, pool_data: &[u8], clock: ClockRef) -> Result<Self> {
        let pool = PoolState::load(pool_data).map_err(|e| anyhow!("pool state: {e:?}"))?;
        Ok(PropAmm { key, program_id, pool, brain: None, clock })
    }

    pub fn pool(&self) -> &PoolState {
        &self.pool
    }

    pub fn brain(&self) -> Option<&BrainBlob> {
        self.brain.as_ref()
    }

    pub fn slot(&self) -> u64 {
        self.clock.slot.load(Ordering::Relaxed)
    }

    fn direction(&self, input_mint: &Address, output_mint: &Address) -> Result<bool> {
        let base = Address::new_from_array(self.pool.base_mint);
        let quote = Address::new_from_array(self.pool.quote_mint);
        if *input_mint == quote && *output_mint == base {
            Ok(true)
        } else if *input_mint == base && *output_mint == quote {
            Ok(false)
        } else {
            bail!("mints do not match this pool")
        }
    }

    /// Exact account metas for `0x01 Swap`.
    pub fn swap_account_metas(&self, user: Address, source: Address, destination: Address) -> Vec<AccountMeta> {
        vec![
            AccountMeta::new_readonly(user, true),
            AccountMeta::new(self.key, false),
            AccountMeta::new_readonly(Address::new_from_array(*self.pool.active_brain()), false),
            AccountMeta::new(source, false),
            AccountMeta::new(destination, false),
            AccountMeta::new(Address::new_from_array(self.pool.base_vault), false),
            AccountMeta::new(Address::new_from_array(self.pool.quote_vault), false),
            AccountMeta::new(Address::new_from_array(self.pool.base_mint), false),
            AccountMeta::new_readonly(Address::new_from_array(SPL_TOKEN_PROGRAM_ID), false),
        ]
    }
}

impl Amm for PropAmm {
    fn from_keyed_account(keyed_account: &KeyedAccount, amm_context: &AmmContext) -> Result<Self> {
        PropAmm::new(
            keyed_account.key,
            keyed_account.account.owner,
            &keyed_account.account.data,
            amm_context.clock_ref.clone(),
        )
    }

    fn label(&self) -> &'static str {
        LABEL
    }

    fn program_id(&self) -> Address {
        self.program_id
    }

    fn key(&self) -> Address {
        self.key
    }

    fn get_reserve_mints(&self) -> Vec<Address> {
        vec![Address::new_from_array(self.pool.base_mint), Address::new_from_array(self.pool.quote_mint)]
    }

    /// The pool and both brain slots (a rotation can flip the active slot between updates).
    fn get_accounts_to_update(&self) -> Vec<Address> {
        vec![
            self.key,
            Address::new_from_array(self.pool.brains[0]),
            Address::new_from_array(self.pool.brains[1]),
        ]
    }

    fn update(&mut self, account_map: &AccountMap) -> Result<()> {
        let pool_acc = account_map.get(&self.key).context("pool account missing")?;
        self.pool = PoolState::load(&pool_acc.data).map_err(|e| anyhow!("pool state: {e:?}"))?;
        let active = Address::new_from_array(*self.pool.active_brain());
        self.brain = match account_map.get(&active) {
            Some(acc) if self.pool.active_generation > 0 => {
                let b = BrainBlob::from_account_data(&acc.data)?;
                if b.generation != self.pool.active_generation {
                    bail!("active brain generation {} != pool {}", b.generation, self.pool.active_generation);
                }
                Some(b)
            }
            _ => None,
        };
        Ok(())
    }

    fn quote(&self, quote_params: &QuoteParams) -> Result<Quote> {
        if quote_params.swap_mode != SwapMode::ExactIn {
            bail!("exact-out is not supported");
        }
        let q2b = self.direction(&quote_params.input_mint, &quote_params.output_mint)?;
        let brain = self.brain.as_ref().context("no active brain loaded")?;
        let q = quote_exact_in(&self.pool, brain, self.slot(), quote_params.amount, q2b)
            .map_err(|e| anyhow!("quote rejected: {e:?}"))?;
        Ok(Quote {
            in_amount: q.in_amount,
            out_amount: q.out_amount,
            fee_amount: q.fee_amount,
            fee_mint: quote_params.input_mint,
            fee_pct: Decimal::new(q.fee_bps as i64, 4),
        })
    }

    fn get_swap_and_account_metas(&self, swap_params: &SwapParams) -> Result<SwapAndAccountMetas> {
        self.direction(&swap_params.source_mint, &swap_params.destination_mint)?;
        Ok(SwapAndAccountMetas {
            swap: placeholder_swap(),
            account_metas: self.swap_account_metas(
                swap_params.token_transfer_authority,
                swap_params.source_token_account,
                swap_params.destination_token_account,
            ),
        })
    }

    fn clone_amm(&self) -> Box<dyn Amm + Send + Sync> {
        Box::new(self.clone())
    }

    fn get_accounts_len(&self) -> usize {
        SWAP_ACCOUNTS_LEN
    }

    fn is_active(&self) -> bool {
        self.pool.paused == 0 && self.pool.active_generation > 0
    }
}

#[cfg(test)]
mod program_id_tests {
    use super::*;
    use std::str::FromStr;

    #[test]
    fn program_id_is_the_mainnet_deploy() {
        assert_eq!(PROGRAM_ID, Address::from_str(PROGRAM_ID_STR).unwrap());
    }
}
