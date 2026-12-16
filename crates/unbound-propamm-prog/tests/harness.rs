//! Shared LiteSVM harness for DAUNTLESS-PROPAMM (used by the program tests and by the
//! `dauntless-jupiter-sdk` parity suite through `#[path]`).
#![allow(dead_code)]

use litesvm::types::{FailedTransactionMetadata, TransactionMetadata};
use litesvm::LiteSVM;
use solana_account::Account;
use solana_address::Address;
use solana_instruction::{AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::{
    v1::{Message as V1Message, TransactionConfig},
    VersionedMessage,
};
use solana_signer::Signer;
use solana_transaction::versioned::VersionedTransaction;
use std::path::PathBuf;
use unbound_common::onchain::{
    L1_THRESH_OFFSET, L1_WEIGHTS_OFFSET, L2_THRESH_OFFSET, L2_WEIGHTS_OFFSET, L3_BIASES_OFFSET,
    L3_SCALES_OFFSET, L3_WEIGHTS_OFFSET, REFLEX_H1_DIM, REFLEX_H2_DIM, REFLEX_OUT_DIM,
    REFLEX_WEIGHTS_BLOB_SIZE,
};
use unbound_common::propamm::*;

pub const TOKEN_PROGRAM: Address = Address::new_from_array(SPL_TOKEN_PROGRAM_ID);
pub const SYSVAR_IX: Address = Address::new_from_array(SYSVAR_INSTRUCTIONS_ID);
pub const ED25519: Address = Address::new_from_array(ED25519_PROGRAM_ID);
pub const CLOCK_SYSVAR: Address = Address::new_from_array([
    6, 167, 213, 23, 24, 199, 116, 201, 40, 86, 99, 152, 105, 29, 94, 182, 139, 94, 184, 163, 155, 75, 109, 92,
    115, 85, 91, 33, 0, 0, 0, 0,
]);
pub const SYSTEM: Address = Address::new_from_array([0u8; 32]);

pub fn deploy_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().join("target/deploy")
}

pub fn program_so() -> Vec<u8> {
    let p = deploy_dir().join("unbound_propamm_prog.so");
    std::fs::read(&p).unwrap_or_else(|e| panic!("missing {p:?} (run scripts/build_all_sbf.sh): {e}"))
}

pub fn mint_bytes(supply: u64, decimals: u8, authority: &Address) -> Vec<u8> {
    let mut d = vec![0u8; 82];
    d[0..4].copy_from_slice(&1u32.to_le_bytes());
    d[4..36].copy_from_slice(authority.as_ref());
    d[36..44].copy_from_slice(&supply.to_le_bytes());
    d[44] = decimals;
    d[45] = 1;
    d
}

pub fn token_account_bytes(mint: &Address, owner: &Address, amount: u64) -> Vec<u8> {
    let mut d = vec![0u8; 165];
    d[0..32].copy_from_slice(mint.as_ref());
    d[32..64].copy_from_slice(owner.as_ref());
    d[64..72].copy_from_slice(&amount.to_le_bytes());
    d[108] = 1;
    d
}

pub struct PoolEnv {
    pub svm: LiteSVM,
    pub program_id: Address,
    pub authority: Keypair,
    pub keeper: Keypair,
    pub brain_signer: Keypair,
    pub user: Keypair,
    pub base_mint: Address,
    pub quote_mint: Address,
    pub pool: Address,
    pub pool_bump: u8,
    pub brains: [Address; 2],
    pub brain_bumps: [u8; 2],
    pub base_vault: Address,
    pub quote_vault: Address,
    pub user_base: Address,
    pub user_quote: Address,
    pub auth_base: Address,
    pub auth_quote: Address,
    pub cu_limit: u32,
}

impl PoolEnv {
    /// Fresh SVM with the program, both mints and funded token accounts. `quote_decimals` 9 = a
    /// WSOL-style pool, 6 = a USDC-style pool. Base is 6 decimals like `$DAUNTLESS`.
    pub fn new(quote_decimals: u8, seed: u8) -> Self {
        let mut svm = LiteSVM::new();
        let program_id = Address::new_from_array([0x51 ^ seed; 32]);
        svm.add_program(program_id, &program_so()).unwrap();
        let authority = Keypair::new_from_array([1 + seed; 32]);
        let keeper = Keypair::new_from_array([2 + seed; 32]);
        let brain_signer = Keypair::new_from_array([3 + seed; 32]);
        let user = Keypair::new_from_array([4 + seed; 32]);
        for k in [&authority, &keeper, &user] {
            svm.airdrop(&k.pubkey(), 100_000_000_000).unwrap();
        }
        let base_mint = Address::new_from_array([0xB0 ^ seed; 32]);
        let quote_mint = Address::new_from_array([0xC0 ^ seed; 32]);
        let mint_auth = Address::new_from_array([0xAA; 32]);
        let rent_mint = svm.minimum_balance_for_rent_exemption(82);
        let rent_tok = svm.minimum_balance_for_rent_exemption(165);
        set(&mut svm, base_mint, mint_bytes(1_000_000_000_000_000, 6, &mint_auth), TOKEN_PROGRAM, rent_mint);
        set(&mut svm, quote_mint, mint_bytes(1_000_000_000_000_000, quote_decimals, &mint_auth), TOKEN_PROGRAM, rent_mint);
        let (pool, pool_bump) =
            Address::find_program_address(&[POOL_SEED_PREFIX, base_mint.as_ref(), quote_mint.as_ref()], &program_id);
        let (b0, bb0) = Address::find_program_address(&[BRAIN_SEED_PREFIX, pool.as_ref(), &[0]], &program_id);
        let (b1, bb1) = Address::find_program_address(&[BRAIN_SEED_PREFIX, pool.as_ref(), &[1]], &program_id);
        let base_vault = Address::new_from_array([0xD0 ^ seed; 32]);
        let quote_vault = Address::new_from_array([0xD1 ^ seed; 32]);
        let user_base = Address::new_from_array([0xE0 ^ seed; 32]);
        let user_quote = Address::new_from_array([0xE1 ^ seed; 32]);
        let auth_base = Address::new_from_array([0xF0 ^ seed; 32]);
        let auth_quote = Address::new_from_array([0xF1 ^ seed; 32]);
        set(&mut svm, base_vault, token_account_bytes(&base_mint, &pool, 0), TOKEN_PROGRAM, rent_tok);
        set(&mut svm, quote_vault, token_account_bytes(&quote_mint, &pool, 0), TOKEN_PROGRAM, rent_tok);
        set(&mut svm, user_base, token_account_bytes(&base_mint, &user.pubkey(), 50_000_000_000_000), TOKEN_PROGRAM, rent_tok);
        set(&mut svm, user_quote, token_account_bytes(&quote_mint, &user.pubkey(), 500_000_000_000), TOKEN_PROGRAM, rent_tok);
        set(&mut svm, auth_base, token_account_bytes(&base_mint, &authority.pubkey(), 900_000_000_000_000), TOKEN_PROGRAM, rent_tok);
        set(&mut svm, auth_quote, token_account_bytes(&quote_mint, &authority.pubkey(), 900_000_000_000), TOKEN_PROGRAM, rent_tok);
        let mut env = PoolEnv {
            svm,
            program_id,
            authority,
            keeper,
            brain_signer,
            user,
            base_mint,
            quote_mint,
            pool,
            pool_bump,
            brains: [b0, b1],
            brain_bumps: [bb0, bb1],
            base_vault,
            quote_vault,
            user_base,
            user_quote,
            auth_base,
            auth_quote,
            cu_limit: 1_400_000,
        };
        env.warp(1_000);
        env
    }

    pub fn warp(&mut self, slot: u64) {
        self.svm.warp_to_slot(slot);
        self.svm.expire_blockhash();
    }

    pub fn slot(&self) -> u64 {
        let d = self.svm.get_account(&CLOCK_SYSVAR).unwrap().data;
        u64::from_le_bytes(d[0..8].try_into().unwrap())
    }

    pub fn send(&mut self, ixs: &[Instruction], signers: &[&Keypair]) -> Result<TransactionMetadata, FailedTransactionMetadata> {
        self.send_with_cu(ixs, signers, self.cu_limit)
    }

    pub fn send_with_cu(
        &mut self,
        ixs: &[Instruction],
        signers: &[&Keypair],
        cu: u32,
    ) -> Result<TransactionMetadata, FailedTransactionMetadata> {
        let config = TransactionConfig::empty().with_compute_unit_limit(cu).with_loaded_accounts_data_size_limit(4_000_000);
        let msg = V1Message::try_compile_with_config(&signers[0].pubkey(), ixs, self.svm.latest_blockhash(), config).unwrap();
        let tx = VersionedTransaction::try_new(VersionedMessage::V1(msg), signers).unwrap();
        let r = self.svm.send_transaction(tx);
        self.svm.expire_blockhash();
        r
    }

    pub fn pool_state(&self) -> PoolState {
        PoolState::load(&self.svm.get_account(&self.pool).unwrap().data).unwrap()
    }

    pub fn brain_data(&self, slot_index: usize) -> Vec<u8> {
        self.svm.get_account(&self.brains[slot_index]).unwrap().data
    }

    pub fn balance(&self, token_acc: &Address) -> u64 {
        let d = self.svm.get_account(token_acc).unwrap().data;
        u64::from_le_bytes(d[64..72].try_into().unwrap())
    }

    pub fn supply(&self, mint: &Address) -> u64 {
        let d = self.svm.get_account(mint).unwrap().data;
        u64::from_le_bytes(d[36..44].try_into().unwrap())
    }

    // ---- instruction builders ----

    pub fn ix_init_pool(&self, max_clip_bps: u16, staleness: u32) -> Instruction {
        let mut data = vec![IX_INIT_POOL];
        data.extend_from_slice(&max_clip_bps.to_le_bytes());
        data.extend_from_slice(&staleness.to_le_bytes());
        data.extend_from_slice(self.keeper.pubkey().as_ref());
        data.extend_from_slice(self.brain_signer.pubkey().as_ref());
        data.extend_from_slice(&[self.pool_bump, self.brain_bumps[0], self.brain_bumps[1]]);
        Instruction::new_with_bytes(
            self.program_id,
            &data,
            vec![
                AccountMeta::new(self.authority.pubkey(), true),
                AccountMeta::new(self.pool, false),
                AccountMeta::new(self.brains[0], false),
                AccountMeta::new(self.brains[1], false),
                AccountMeta::new_readonly(self.base_mint, false),
                AccountMeta::new_readonly(self.quote_mint, false),
                AccountMeta::new_readonly(self.base_vault, false),
                AccountMeta::new_readonly(self.quote_vault, false),
                AccountMeta::new_readonly(SYSTEM, false),
            ],
        )
    }

    pub fn ix_deposit(&self, base: u64, quote: u64, offset: u64, floor: u64) -> Instruction {
        let mut data = vec![IX_DEPOSIT_AND_RECENTER];
        for v in [base, quote, offset, floor] {
            data.extend_from_slice(&v.to_le_bytes());
        }
        Instruction::new_with_bytes(
            self.program_id,
            &data,
            vec![
                AccountMeta::new_readonly(self.authority.pubkey(), true),
                AccountMeta::new(self.pool, false),
                AccountMeta::new(self.base_vault, false),
                AccountMeta::new(self.quote_vault, false),
                AccountMeta::new(self.auth_base, false),
                AccountMeta::new(self.auth_quote, false),
                AccountMeta::new_readonly(TOKEN_PROGRAM, false),
            ],
        )
    }

    pub fn ix_withdraw(&self, base: u64, quote: u64) -> Instruction {
        let mut data = vec![IX_WITHDRAW_LIQUIDITY];
        data.extend_from_slice(&base.to_le_bytes());
        data.extend_from_slice(&quote.to_le_bytes());
        Instruction::new_with_bytes(
            self.program_id,
            &data,
            vec![
                AccountMeta::new_readonly(self.authority.pubkey(), true),
                AccountMeta::new(self.pool, false),
                AccountMeta::new(self.base_vault, false),
                AccountMeta::new(self.quote_vault, false),
                AccountMeta::new(self.auth_base, false),
                AccountMeta::new(self.auth_quote, false),
                AccountMeta::new_readonly(TOKEN_PROGRAM, false),
            ],
        )
    }

    pub fn ix_swap(&self, in_amount: u64, min_out: u64, quote_to_base: bool) -> Instruction {
        let pool = self.pool_state();
        let active = Address::new_from_array(*pool.active_brain());
        let (src, dst) = if quote_to_base { (self.user_quote, self.user_base) } else { (self.user_base, self.user_quote) };
        let mut data = vec![IX_SWAP];
        data.extend_from_slice(&in_amount.to_le_bytes());
        data.extend_from_slice(&min_out.to_le_bytes());
        data.push(quote_to_base as u8);
        Instruction::new_with_bytes(
            self.program_id,
            &data,
            vec![
                AccountMeta::new_readonly(self.user.pubkey(), true),
                AccountMeta::new(self.pool, false),
                AccountMeta::new_readonly(active, false),
                AccountMeta::new(src, false),
                AccountMeta::new(dst, false),
                AccountMeta::new(self.base_vault, false),
                AccountMeta::new(self.quote_vault, false),
                AccountMeta::new(self.base_mint, false),
                AccountMeta::new_readonly(TOKEN_PROGRAM, false),
            ],
        )
    }

    pub fn ix_write_chunk(&self, brain: Address, idx: usize, weights: &[u8]) -> Instruction {
        let (s, e) = brain_chunk_range(idx).unwrap();
        let mut data = vec![IX_WRITE_STANDBY_BRAIN_CHUNK, idx as u8];
        data.extend_from_slice(&weights[s..e]);
        Instruction::new_with_bytes(
            self.program_id,
            &data,
            vec![
                AccountMeta::new_readonly(self.authority.pubkey(), true),
                AccountMeta::new_readonly(self.pool, false),
                AccountMeta::new(brain, false),
            ],
        )
    }

    pub fn ix_stage(&self, brain: Address, generation: u32) -> Instruction {
        let mut data = vec![IX_STAGE_BRAIN_ROTATION];
        data.extend_from_slice(&generation.to_le_bytes());
        Instruction::new_with_bytes(
            self.program_id,
            &data,
            vec![
                AccountMeta::new_readonly(self.authority.pubkey(), true),
                AccountMeta::new(self.pool, false),
                AccountMeta::new(brain, false),
                AccountMeta::new_readonly(SYSVAR_IX, false),
            ],
        )
    }

    pub fn ix_activate(&self, brain: Address) -> Instruction {
        Instruction::new_with_bytes(
            self.program_id,
            &[IX_ACTIVATE_BRAIN_ROTATION],
            vec![AccountMeta::new(self.pool, false), AccountMeta::new_readonly(brain, false)],
        )
    }

    pub fn ix_update_microprice(&self, price_q64: u128) -> Instruction {
        let mut data = vec![IX_UPDATE_MICROPRICE];
        data.extend_from_slice(&price_q64.to_le_bytes());
        Instruction::new_with_bytes(
            self.program_id,
            &data,
            vec![AccountMeta::new_readonly(self.keeper.pubkey(), true), AccountMeta::new(self.pool, false)],
        )
    }

    pub fn ix_set_paused(&self, paused: bool) -> Instruction {
        Instruction::new_with_bytes(
            self.program_id,
            &[IX_SET_PAUSED, paused as u8],
            vec![AccountMeta::new_readonly(self.authority.pubkey(), true), AccountMeta::new(self.pool, false)],
        )
    }

    /// Rotation message for the current pool state and the given weights.
    pub fn rotation_msg(&self, generation: u32, weights: &[u8]) -> [u8; ROTATION_MSG_LEN] {
        use sha2::Digest;
        let pool = self.pool_state();
        let hash: [u8; 32] = sha2::Sha256::digest(weights).into();
        rotation_message(
            self.program_id.as_array(),
            self.pool.as_array(),
            pool.standby_slot(),
            generation,
            &hash,
            pool.rotation_nonce,
        )
    }

    // ---- flows ----

    pub fn init_and_fund(&mut self, base: u64, quote: u64, offset: u64, floor: u64) {
        let auth = self.authority.insecure_clone();
        let ix = self.ix_init_pool(DEFAULT_MAX_CLIP_BPS, DEFAULT_MAX_ORACLE_STALENESS_SLOTS);
        self.send(&[ix], &[&auth]).expect("init pool");
        let ix = self.ix_deposit(base, quote, offset, floor);
        self.send(&[ix], &[&auth]).expect("deposit");
    }

    /// Writes 18 chunks to the standby slot, stages with an Ed25519 receipt, waits out the
    /// 100-slot timelock and activates. Returns the CU of each step's transaction.
    pub fn rotate_brain(&mut self, weights: &[u8], generation: u32) -> RotationCu {
        assert_eq!(weights.len(), REFLEX_WEIGHTS_BLOB_SIZE);
        let auth = self.authority.insecure_clone();
        let standby = self.pool_state().standby_slot() as usize;
        let brain = self.brains[standby];
        let mut chunk_cu = Vec::new();
        for i in 0..BRAIN_CHUNK_COUNT {
            let ix = self.ix_write_chunk(brain, i, weights);
            let m = self.send(&[ix], &[&auth]).unwrap_or_else(|e| panic!("chunk {i}: {:?}", e.err));
            chunk_cu.push(m.compute_units_consumed);
        }
        let msg = self.rotation_msg(generation, weights);
        let ed = ed25519_ix(&self.brain_signer, &msg);
        let stage = self.ix_stage(brain, generation);
        let staged = self.send(&[ed, stage], &[&auth]).unwrap_or_else(|e| panic!("stage: {:?} {:?}", e.err, e.meta.logs));
        let ready = self.pool_state().pending_activation_slot;
        let s = self.slot();
        assert_eq!(ready, s + ROTATION_TIMELOCK_SLOTS);
        let early = self.send(&[self.ix_activate(brain)], &[&auth]);
        assert!(early.is_err(), "activation must wait for the timelock");
        self.warp(ready);
        let act = self.send(&[self.ix_activate(brain)], &[&auth]).expect("activate");
        assert_eq!(self.pool_state().active_generation, generation);
        RotationCu { chunks: chunk_cu, stage: staged.compute_units_consumed, activate: act.compute_units_consumed }
    }

    pub fn swap(&mut self, in_amount: u64, min_out: u64, quote_to_base: bool) -> Result<TransactionMetadata, FailedTransactionMetadata> {
        let user = self.user.insecure_clone();
        let ix = self.ix_swap(in_amount, min_out, quote_to_base);
        self.send(&[ix], &[&user])
    }
}

pub struct RotationCu {
    pub chunks: Vec<u64>,
    pub stage: u64,
    pub activate: u64,
}

fn set(svm: &mut LiteSVM, addr: Address, data: Vec<u8>, owner: Address, lamports: u64) {
    svm.set_account(addr, Account { lamports, data, owner, executable: false, rent_epoch: 0 }).unwrap();
}

/// Native Ed25519SigVerify instruction with one signature and self-referencing offsets.
pub fn ed25519_ix(signer: &Keypair, msg: &[u8]) -> Instruction {
    let sig = signer.sign_message(msg);
    let pk_off = 16u16;
    let sig_off = 48u16;
    let msg_off = 112u16;
    let mut d = vec![1u8, 0];
    for v in [sig_off, u16::MAX, pk_off, u16::MAX, msg_off, msg.len() as u16, u16::MAX] {
        d.extend_from_slice(&v.to_le_bytes());
    }
    d.extend_from_slice(signer.pubkey().as_ref());
    d.extend_from_slice(sig.as_ref());
    d.extend_from_slice(msg);
    Instruction::new_with_bytes(ED25519, &d, vec![])
}

/// Deterministic test brain whose logits land in sensible fee/slope ranges and still react to
/// the features (biases from the role table in `propamm::map_logits`).
pub fn test_weights(seed: u64) -> Vec<u8> {
    let mut blob = vec![0u8; REFLEX_WEIGHTS_BLOB_SIZE];
    let mut state: u64 = 0xD1B5_4A32_D192_ED03 ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for n in 0..REFLEX_H1_DIM {
        let base = L1_WEIGHTS_OFFSET + n * 64;
        for w in 0..4 {
            let p = next() & next();
            let q = next() & next() & !p;
            blob[base + w * 8..base + w * 8 + 8].copy_from_slice(&p.to_le_bytes());
            blob[base + 32 + w * 8..base + 32 + w * 8 + 8].copy_from_slice(&q.to_le_bytes());
        }
        let t = ((next() % 6) as i16).to_le_bytes();
        blob[L1_THRESH_OFFSET + n * 2..L1_THRESH_OFFSET + n * 2 + 2].copy_from_slice(&t);
    }
    for n in 0..REFLEX_H2_DIM {
        let base = L2_WEIGHTS_OFFSET + n * 128;
        for w in 0..8 {
            let p = next() & next();
            let q = next() & next() & !p;
            blob[base + w * 8..base + w * 8 + 8].copy_from_slice(&p.to_le_bytes());
            blob[base + 64 + w * 8..base + 64 + w * 8 + 8].copy_from_slice(&q.to_le_bytes());
        }
        let t = ((next() % 8) as i16).to_le_bytes();
        blob[L2_THRESH_OFFSET + n * 2..L2_THRESH_OFFSET + n * 2 + 2].copy_from_slice(&t);
    }
    for k in 0..REFLEX_OUT_DIM {
        let base = L3_WEIGHTS_OFFSET + k * 64;
        for w in 0..4 {
            let p = next() & next();
            let q = next() & next() & !p;
            blob[base + w * 8..base + w * 8 + 8].copy_from_slice(&p.to_le_bytes());
            blob[base + 32 + w * 8..base + 32 + w * 8 + 8].copy_from_slice(&q.to_le_bytes());
        }
    }
    let scales: [i32; 8] = [24, 24, 40, 40, 30, 30, 8, 8];
    let biases: [i32; 8] = [-1_900, -1_900, -2_300, -2_300, 0, 0, 0, 0];
    for k in 0..8 {
        blob[L3_SCALES_OFFSET + k * 4..L3_SCALES_OFFSET + k * 4 + 4].copy_from_slice(&scales[k].to_le_bytes());
        blob[L3_BIASES_OFFSET + k * 4..L3_BIASES_OFFSET + k * 4 + 4].copy_from_slice(&biases[k].to_le_bytes());
    }
    blob
}

