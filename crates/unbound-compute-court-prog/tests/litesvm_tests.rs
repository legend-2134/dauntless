//! Full LiteSVM integration test suite against the compiled sBPFv3 `ComputeCourt` program
//! (`target/deploy/unbound_compute_court_prog.so`), proving all 5 Track A requirements plus
//! security/red-team invariants and CUDA C-reference parity.

use ed25519_dalek::SigningKey;
use litesvm::{types::TransactionResult, LiteSVM};
use solana_address::Address;
use solana_clock::Clock;
use solana_instruction::Instruction;
use solana_keypair::Keypair;
use solana_message::{
    v1::{Message as V1Message, TransactionConfig},
    VersionedMessage,
};
use solana_signer::Signer;
use solana_transaction::versioned::VersionedTransaction;
use std::path::PathBuf;
use std::process::Command;
use unbound_common::onchain::{CANONICAL_BURN_VAULT, CANONICAL_TREASURY};
use unbound_common::vminfer::kernels::{acc_round, tile_dot, Acc, Q4_K};
use unbound_compute_court_prog::{
    processor::CourtSha,
    receipt::ChunkVoucherView,
    state::*,
    tile::{
        acc_to_bytes, eval_q4k_tile_acc, eval_single_tile_expected_hash, Q4K_BLOCK_BYTES,
        X_Q20_BYTES,
    },
    watchtower::*,
};

fn deploy_so() -> Vec<u8> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/deploy/unbound_compute_court_prog.so");
    std::fs::read(&p).unwrap_or_else(|e| {
        panic!(
            "{}: {e}; build with `cargo build-sbf --manifest-path crates/unbound-compute-court-prog/Cargo.toml --sbf-out-dir target/deploy --arch v3`",
            p.display()
        )
    })
}

fn kp_to_ed25519_sk(kp: &Keypair) -> SigningKey {
    let bytes = kp.to_bytes();
    let mut secret = [0u8; 32];
    secret.copy_from_slice(&bytes[..32]);
    SigningKey::from_bytes(&secret)
}

fn deterministic_q4k_block(seed: u64) -> [u8; Q4K_BLOCK_BYTES] {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(7);
    let mut next_u8 = || -> u8 {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        (s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 56) as u8
    };
    let mut b = [0u8; Q4K_BLOCK_BYTES];
    // Finite binary16 d and dmin covering positive, negative, normal, and subnormal values
    let d_exp = if seed.is_multiple_of(11) {
        0u16 // subnormal edge case
    } else {
        8u16 + (next_u8() as u16 % 14)
    };
    let d_sign = ((next_u8() & 1) as u16) << 15;
    let d_mant = ((next_u8() as u16) << 2) & 0x3ff;
    let d_bits = d_sign | (d_exp << 10) | d_mant;

    let m_exp = if seed.is_multiple_of(13) {
        0u16
    } else {
        8u16 + (next_u8() as u16 % 14)
    };
    let m_sign = ((next_u8() & 1) as u16) << 15;
    let m_mant = ((next_u8() as u16) << 2) & 0x3ff;
    let m_bits = m_sign | (m_exp << 10) | m_mant;

    b[0..2].copy_from_slice(&d_bits.to_le_bytes());
    b[2..4].copy_from_slice(&m_bits.to_le_bytes());
    for byte in &mut b[4..] {
        *byte = next_u8();
    }
    b
}

struct CourtEnv {
    svm: LiteSVM,
    pid: Address,
    treasury: Address,
    burn_vault: Address,
}

impl CourtEnv {
    fn new() -> Self {
        let mut svm = LiteSVM::new()
            .with_sigverify(true)
            .with_precompiles()
            .with_transaction_history(0);
        let pid = Address::new_unique();
        svm.add_program(pid, &deploy_so()).unwrap();
        let treasury = Address::new_from_array(CANONICAL_TREASURY);
        let burn_vault = Address::new_from_array(CANONICAL_BURN_VAULT);
        // Fund canonical treasury & burn vault so rent checks never interfere
        svm.airdrop(&treasury, 1_000_000_000).unwrap();
        svm.airdrop(&burn_vault, 1_000_000_000).unwrap();
        Self {
            svm,
            pid,
            treasury,
            burn_vault,
        }
    }

    fn funded_keypair(&mut self, lamports: u64) -> Keypair {
        let kp = Keypair::new();
        self.svm.airdrop(&kp.pubkey(), lamports).unwrap();
        kp
    }

    #[allow(clippy::result_large_err)]
    fn send(&mut self, payer: &Keypair, signers: &[&Keypair], ixs: &[Instruction], cu: u32) -> TransactionResult {
        let cfg = TransactionConfig::empty()
            .with_compute_unit_limit(cu)
            .with_loaded_accounts_data_size_limit(256_000);
        let msg = V1Message::try_compile_with_config(
            &payer.pubkey(),
            ixs,
            self.svm.latest_blockhash(),
            cfg,
        )
        .unwrap();
        let tx = VersionedTransaction::try_new(VersionedMessage::V1(msg), signers).unwrap();
        let wire = wincode::serialize(&tx).unwrap();
        assert_eq!(wire[0], 0x81, "must encode as SIMD-0385 txv1");
        assert!(wire.len() <= 4096, "txv1 wire {} exceeded 4096B", wire.len());
        self.svm.send_transaction(tx)
    }

    fn warp_slot(&mut self, slot: u64) {
        let mut clock: Clock = self.svm.get_sysvar();
        clock.slot = slot;
        self.svm.set_sysvar(&clock);
        self.svm.expire_blockhash();
    }

    fn current_slot(&self) -> u64 {
        self.svm.get_sysvar::<Clock>().slot
    }

    fn lamports(&self, addr: &Address) -> u64 {
        self.svm.get_account(addr).map(|a| a.lamports).unwrap_or(0)
    }

    fn read_node(&self, node_pubkey: &[u8; 32]) -> NodeBondAccount {
        let (pda, _) = find_node_pda(&self.pid, node_pubkey);
        let acc = self.svm.get_account(&pda).unwrap();
        NodeBondAccount::from_bytes(&acc.data).unwrap()
    }

    fn read_dispute(&self, session_id: &[u8; 32]) -> DisputeAccount {
        let (pda, _) = find_dispute_pda(&self.pid, session_id);
        let acc = self.svm.get_account(&pda).unwrap();
        DisputeAccount::from_bytes(&acc.data).unwrap()
    }

    fn read_escrow(&self, session_id: &[u8; 32]) -> SessionEscrowAccount {
        let (pda, _) = find_escrow_pda(&self.pid, session_id);
        let acc = self.svm.get_account(&pda).unwrap();
        SessionEscrowAccount::from_bytes(&acc.data).unwrap()
    }

    fn read_lottery(&self) -> WatchtowerLotteryPool {
        let (pda, _) = find_lottery_pda(&self.pid);
        let acc = self.svm.get_account(&pda).unwrap();
        WatchtowerLotteryPool::from_bytes(&acc.data).unwrap()
    }
}

fn assert_custom_err(res: &TransactionResult, err: CourtError) {
    let want = format!("Custom({})", err as u32);
    match res {
        Ok(_) => panic!("expected {err:?} ({want}), but transaction succeeded"),
        Err(meta) => {
            let got = format!("{:?}", meta.err);
            assert!(got.contains(&want), "expected {err:?} ({want}), got {got}");
        }
    }
}

/// Proof 1: Honest receipt + monotonic per-chunk voucher settlement with exact fee split
/// (5-10% protocol take-rate + 1% watchtower commit-reveal spot-check lottery pool) +
/// bonded node registry lifecycle (`RegisterNode`, `TopUpBond`, `RequestUnbond`, `WithdrawBond`).
#[test]
fn proof_1_honest_receipt_voucher_settlement_exact_fee_split_and_bond_lifecycle() {
    let mut env = CourtEnv::new();
    env.warp_slot(100);

    let operator = env.funded_keypair(20_000_000_000);
    let node_kp = env.funded_keypair(5_000_000_000);
    let user = env.funded_keypair(20_000_000_000);
    let watchtower = env.funded_keypair(2_000_000_000);
    let node_payout = Keypair::new();
    env.svm.airdrop(&node_payout.pubkey(), 100_000_000).unwrap();

    // 1. Register bonded node: below minimum bond must fail
    let bad_reg = ix_register_node(
        env.pid,
        operator.pubkey(),
        node_kp.pubkey(),
        MIN_NODE_BOND_LAMPORTS - 1,
    );
    assert_custom_err(
        &env.send(&operator, &[&operator, &node_kp], &[bad_reg], 100_000),
        CourtError::BondBelowMinimum,
    );

    // Register with 2 SOL bond, then TopUp +1 SOL => 3 SOL total
    let reg = ix_register_node(env.pid, operator.pubkey(), node_kp.pubkey(), 2_000_000_000);
    env.send(&operator, &[&operator, &node_kp], &[reg], 100_000).unwrap();
    let topup = ix_top_up_bond(env.pid, operator.pubkey(), node_kp.pubkey().as_array(), 1_000_000_000);
    env.send(&operator, &[&operator], &[topup], 100_000).unwrap();

    let node_state = env.read_node(node_kp.pubkey().as_array());
    assert_eq!(node_state.bond_lamports, 3_000_000_000);
    assert_eq!(node_state.status, NODE_STATUS_ACTIVE);

    // 2. Open Session Escrow: reject out-of-range fee bps (< 500 or > 1000)
    let session_id = [0xA1u8; 32];
    let bad_fee = ix_open_session_escrow(
        env.pid,
        user.pubkey(),
        node_kp.pubkey().as_array(),
        session_id,
        1_000_000_000,
        499,
        500,
    );
    assert_custom_err(&env.send(&user, &[&user], &[bad_fee], 100_000), CourtError::InvalidFeeBps);

    // Open with 7% protocol take-rate (700 bps) + 1% lottery pool (100 bps) => 92% net to node
    let deposit = 1_000_000_000u64;
    let protocol_fee_bps = 700u16;
    let open_escr = ix_open_session_escrow(
        env.pid,
        user.pubkey(),
        node_kp.pubkey().as_array(),
        session_id,
        deposit,
        protocol_fee_bps,
        500,
    );
    env.send(&user, &[&user], &[open_escr], 150_000).unwrap();

    // Honest node builds signed CommitmentReceipt
    let blocks: Vec<[u8; Q4K_BLOCK_BYTES]> = (0..64u64).map(deterministic_q4k_block).collect();
    let weights = WeightMerkleTree::build(blocks);
    let prompt_hash = [0x33u8; 32];
    let honest = ExecutionTrace::run(session_id, 1, prompt_hash, 4, 4, 4, 24, &weights, None);
    let node_sk = kp_to_ed25519_sk(&node_kp);
    let receipt = CommitmentReceipt::sign(
        &node_sk,
        session_id,
        1,
        prompt_hash,
        vec![42, 1337, 2048, 4096],
        honest.layer_merkle_root(),
        honest.logits_sha256,
    );
    assert!(receipt.verify_strict());
    let receipt_hash = receipt.sha256();

    let user_sk = kp_to_ed25519_sk(&user);

    // Reject invalid chunk granularity (15 tokens < 16 or 33 tokens > 32)
    let bad_gran = SignedChunkVoucher::sign(
        &user_sk,
        ChunkVoucherView {
            session_id,
            user_pubkey: *user.pubkey().as_array(),
            node_pubkey: *node_kp.pubkey().as_array(),
            chunk_index: 1,
            chunk_tokens: 15,
            cumulative_tokens: 15,
            cumulative_lamports: 100_000_000,
            chunk_receipt_hash: receipt_hash,
        },
    );
    let bad_ixs = ix_settle_chunk_voucher(env.pid, node_kp.pubkey(), node_payout.pubkey(), &bad_gran);
    assert_custom_err(
        &env.send(&node_kp, &[&node_kp], &bad_ixs, 150_000),
        CourtError::InvalidChunkGranularity,
    );

    // Settle Chunk 1 (24 tokens, 200,000,000 lamports) and Chunk 2 (32 tokens, +300,000,000 => 500,000,000 cumulative)
    let treasury_before = env.lamports(&env.treasury);
    let node_payout_before = env.lamports(&node_payout.pubkey());
    let (lottery_pda, _) = find_lottery_pda(&env.pid);
    let lottery_before = env.lamports(&lottery_pda);

    let v1 = SignedChunkVoucher::sign(
        &user_sk,
        ChunkVoucherView {
            session_id,
            user_pubkey: *user.pubkey().as_array(),
            node_pubkey: *node_kp.pubkey().as_array(),
            chunk_index: 1,
            chunk_tokens: 24,
            cumulative_tokens: 24,
            cumulative_lamports: 200_000_000,
            chunk_receipt_hash: receipt_hash,
        },
    );
    let ixs1 = ix_settle_chunk_voucher(env.pid, node_kp.pubkey(), node_payout.pubkey(), &v1);
    env.send(&node_kp, &[&node_kp], &ixs1, 150_000).unwrap();

    // Replay of Chunk 1 must fail with NonMonotonicVoucher
    let replay_ixs = ix_settle_chunk_voucher(env.pid, node_kp.pubkey(), node_payout.pubkey(), &v1);
    assert_custom_err(
        &env.send(&node_kp, &[&node_kp], &replay_ixs, 150_000),
        CourtError::NonMonotonicVoucher,
    );

    let v2 = SignedChunkVoucher::sign(
        &user_sk,
        ChunkVoucherView {
            session_id,
            user_pubkey: *user.pubkey().as_array(),
            node_pubkey: *node_kp.pubkey().as_array(),
            chunk_index: 2,
            chunk_tokens: 32,
            cumulative_tokens: 56,
            cumulative_lamports: 500_000_000,
            chunk_receipt_hash: receipt_hash,
        },
    );
    let ixs2 = ix_settle_chunk_voucher(env.pid, node_kp.pubkey(), node_payout.pubkey(), &v2);
    env.send(&node_kp, &[&node_kp], &ixs2, 150_000).unwrap();

    // Verify EXACT fee split over total settled 500,000,000 lamports:
    // 7% protocol take-rate = 35,000,000; 1% watchtower lottery = 5,000,000; 92% node net = 460,000,000
    assert_eq!(env.lamports(&env.treasury) - treasury_before, 35_000_000);
    assert_eq!(env.lamports(&lottery_pda) - lottery_before, 5_000_000);
    assert_eq!(env.lamports(&node_payout.pubkey()) - node_payout_before, 460_000_000);

    let escr = env.read_escrow(&session_id);
    assert_eq!(escr.last_chunk_index, 2);
    assert_eq!(escr.settled_tokens, 56);
    assert_eq!(escr.settled_lamports, 500_000_000);

    let pool = env.read_lottery();
    assert_eq!(pool.total_collected_lamports, 5_000_000);
    assert_eq!(pool.available_lamports, 5_000_000);

    // 3. Watchtower commit-reveal spot-check lottery claim (10% stipend = 500,000 lamports)
    let secret_nonce = [0x77u8; 32];
    let commit_hash = compute_lottery_commit_hash(&watchtower.pubkey(), &session_id, &secret_nonce);
    let commit_ix = ix_lottery_commit(env.pid, watchtower.pubkey(), commit_hash);
    env.send(&watchtower, &[&watchtower], &[commit_ix], 100_000).unwrap();

    // Same-slot reveal must fail
    let reveal_early = ix_lottery_reveal(env.pid, watchtower.pubkey(), session_id, secret_nonce);
    assert_custom_err(
        &env.send(&watchtower, &[&watchtower], &[reveal_early], 100_000),
        CourtError::LotteryRevealTooEarly,
    );

    env.warp_slot(101);
    let wt_before = env.lamports(&watchtower.pubkey());
    let reveal_ix = ix_lottery_reveal(env.pid, watchtower.pubkey(), session_id, secret_nonce);
    env.send(&watchtower, &[&watchtower], &[reveal_ix], 100_000).unwrap();
    // Watchtower paid 5,000 lamports tx fee and received 500,000 lamports reward
    let pool_after = env.read_lottery();
    assert_eq!(pool_after.available_lamports, 4_500_000);
    assert_eq!(pool_after.epoch, 1);
    assert!(env.lamports(&watchtower.pubkey()) > wt_before);

    // 4. Close escrow before expiry fails; after expiry refunds exact remaining 500,000,000
    let close_early = ix_close_session_escrow(env.pid, user.pubkey(), &session_id);
    assert_custom_err(
        &env.send(&user, &[&user], &[close_early], 100_000),
        CourtError::EscrowNotExpired,
    );

    env.warp_slot(600);
    let (escr_pda, _) = find_escrow_pda(&env.pid, &session_id);
    let escr_before = env.lamports(&escr_pda);
    let close_ix = ix_close_session_escrow(env.pid, user.pubkey(), &session_id);
    env.send(&user, &[&user], &[close_ix], 100_000).unwrap();
    assert_eq!(escr_before - env.lamports(&escr_pda), 500_000_000);
    assert_eq!(env.read_escrow(&session_id).closed, 1);

    // 5. Node unbonding cooldown & withdrawal lifecycle
    let req_unbond = ix_request_unbond(env.pid, operator.pubkey(), node_kp.pubkey().as_array());
    env.send(&operator, &[&operator], &[req_unbond], 100_000).unwrap();

    // Withdraw before cooldown (600 + 1500 = 2100) must fail
    env.warp_slot(2099);
    let withdraw_early = ix_withdraw_bond(env.pid, operator.pubkey(), node_kp.pubkey().as_array());
    assert_custom_err(
        &env.send(&operator, &[&operator], &[withdraw_early], 100_000),
        CourtError::UnbondCooldownActive,
    );

    env.warp_slot(2100);
    let (node_pda, _) = find_node_pda(&env.pid, node_kp.pubkey().as_array());
    let node_pda_before = env.lamports(&node_pda);
    let withdraw_ix = ix_withdraw_bond(env.pid, operator.pubkey(), node_kp.pubkey().as_array());
    env.send(&operator, &[&operator], &[withdraw_ix], 100_000).unwrap();
    assert_eq!(node_pda_before - env.lamports(&node_pda), 3_000_000_000);
    let final_node = env.read_node(node_kp.pubkey().as_array());
    assert_eq!(final_node.bond_lamports, 0);
    assert_eq!(final_node.status, NODE_STATUS_INACTIVE);
}

/// Helper to run full 6-round interactive bisection on-chain in LiteSVM.
fn run_6_round_bisection_onchain(
    env: &mut CourtEnv,
    node_kp: &Keypair,
    challenger: &Keypair,
    session_id: &[u8; 32],
    sim: &WatchtowerSimulator<'_>,
) -> DisputeAccount {
    for round in 0..BISECTION_TOTAL_ROUNDS {
        let disp = env.read_dispute(session_id);
        assert_eq!(disp.status, DISPUTE_STATUS_ACTIVE);
        assert_eq!(disp.round, round);
        assert_eq!(disp.turn, TURN_DEFENDER);

        let mid_hash = sim.defender_mid_hash(&disp);
        let def_ix = ix_bisect_defender(env.pid, node_kp.pubkey(), session_id, mid_hash);
        env.send(node_kp, &[node_kp], &[def_ix], 100_000).unwrap();

        let disp_mid = env.read_dispute(session_id);
        assert_eq!(disp_mid.turn, TURN_CHALLENGER);
        let choose_right = sim.challenger_choose_right(&disp_mid, mid_hash);
        let ch_ix = ix_bisect_challenger(env.pid, challenger.pubkey(), session_id, choose_right);
        env.send(challenger, &[challenger], &[ch_ix], 100_000).unwrap();
    }
    let final_disp = env.read_dispute(session_id);
    assert_eq!(final_disp.round, BISECTION_TOTAL_ROUNDS);
    assert_eq!(final_disp.status, DISPUTE_STATUS_READY_TO_RESOLVE);
    final_disp
}

/// Proof 2: Cheating node (1-bit corrupted tile) is isolated via 6-round interactive bisection
/// and slashed via on-chain single-tile sBPFv3 verification (50% challenger, 50% treasury/burn).
/// Tested on both a mid-phase tile (index 45) and a phase-boundary tile (index 63).
#[test]
fn proof_2_cheating_node_1bit_corrupted_tile_isolated_and_slashed() {
    for (case_idx, (target_tile, flip_mask)) in [(45u32, 1u64), (63u32, 1u64)].into_iter().enumerate() {
        let mut env = CourtEnv::new();
        env.warp_slot(500);

        let operator = env.funded_keypair(20_000_000_000);
        let node_kp = env.funded_keypair(10_000_000_000);
        let challenger = env.funded_keypair(10_000_000_000);

        let initial_bond = 200_000_000u64;
        let slash_stake = 150_000_000u64;

        let reg = ix_register_node(env.pid, operator.pubkey(), node_kp.pubkey(), initial_bond);
        env.send(&operator, &[&operator, &node_kp], &[reg], 100_000).unwrap();

        let blocks: Vec<[u8; Q4K_BLOCK_BYTES]> =
            (0..64u64).map(|i| deterministic_q4k_block(i + 1000 * case_idx as u64)).collect();
        let weights = WeightMerkleTree::build(blocks);

        let mut session_id = [0x44u8; 32];
        session_id[0] = case_idx as u8;
        let prompt_hash = [0x88u8; 32];

        let honest = ExecutionTrace::run(session_id, 42, prompt_hash, 4, 4, 4, 24, &weights, None);
        let cheater = ExecutionTrace::run(
            session_id,
            42,
            prompt_hash,
            4,
            4,
            4,
            24,
            &weights,
            Some(TileCorruption {
                global_tile_idx: target_tile,
                flip_bit_mask: flip_mask,
            }),
        );
        assert_ne!(honest.layer_merkle_root(), cheater.layer_merkle_root());

        // Cheating node signs the corrupted Commitment Receipt
        let node_sk = kp_to_ed25519_sk(&node_kp);
        let corrupt_receipt = CommitmentReceipt::sign(
            &node_sk,
            session_id,
            42,
            prompt_hash,
            vec![7, 8, 9],
            cheater.layer_merkle_root(),
            cheater.logits_sha256,
        );

        // Watchtower opens dispute posting symmetric counter-bond `slash_stake`
        let open_ixs = ix_open_dispute(
            env.pid,
            challenger.pubkey(),
            &corrupt_receipt,
            slash_stake,
            4,
            4,
            4,
            24,
            weights.root(),
        );
        env.send(&challenger, &[&challenger], &open_ixs, 250_000).unwrap();

        // While disputed, node cannot RequestUnbond
        let blocked_unbond = ix_request_unbond(env.pid, operator.pubkey(), node_kp.pubkey().as_array());
        assert_custom_err(
            &env.send(&operator, &[&operator], &[blocked_unbond], 100_000),
            CourtError::ActiveDisputesRemain,
        );

        // Execute all 6 interactive bisection rounds on-chain
        let sim = WatchtowerSimulator::new(&weights, &honest, &cheater);
        let disp = run_6_round_bisection_onchain(&mut env, &node_kp, &challenger, &session_id, &sim);
        assert_eq!(disp.global_disputed_tile_idx(), target_tile as u64);
        assert_eq!(disp.disputed_step, target_tile as u64);
        assert_eq!(disp.max_rounds, 6);

        let witness = sim.build_tile_witness(&disp);

        // Red-team check: tampered weight block must fail Merkle proof verification
        let mut bad_weight_witness = witness.clone();
        bad_weight_witness.q4k_block[20] ^= 0x01;
        let bad_w_ix = ix_resolve_single_tile(
            env.pid,
            challenger.pubkey(),
            &session_id,
            node_kp.pubkey().as_array(),
            challenger.pubkey(),
            &bad_weight_witness,
        );
        assert_custom_err(
            &env.send(&challenger, &[&challenger], &[bad_w_ix], 250_000),
            CourtError::InvalidWeightMerkleProof,
        );

        // Red-team check: tampered pre-state activation must fail left_hash verification
        let mut bad_x_witness = witness.clone();
        bad_x_witness.x_q20_bytes[0] ^= 0x01;
        let bad_x_ix = ix_resolve_single_tile(
            env.pid,
            challenger.pubkey(),
            &session_id,
            node_kp.pubkey().as_array(),
            challenger.pubkey(),
            &bad_x_witness,
        );
        assert_custom_err(
            &env.send(&challenger, &[&challenger], &[bad_x_ix], 250_000),
            CourtError::InvalidPreStateHash,
        );

        // Resolve single tile on-chain using authentic witness
        let burn_before = env.lamports(&env.burn_vault);
        let (node_pda, _) = find_node_pda(&env.pid, node_kp.pubkey().as_array());
        let (disp_pda, _) = find_dispute_pda(&env.pid, &session_id);
        let node_pda_before = env.lamports(&node_pda);
        let disp_pda_before = env.lamports(&disp_pda);
        let ch_before = env.lamports(&challenger.pubkey());

        let resolve_ix = ix_resolve_single_tile(
            env.pid,
            challenger.pubkey(),
            &session_id,
            node_kp.pubkey().as_array(),
            challenger.pubkey(),
            &witness,
        );
        let meta = env.send(&challenger, &[&challenger], &[resolve_ix], 300_000).unwrap();
        assert!(meta.compute_units_consumed < 300_000);

        // Verify exact slashing economics:
        // - 50% of slash_stake (750M) burned to CANONICAL_BURN_VAULT
        // - 50% of slash_stake (75M) + 100% counter-bond (150M) = 225M paid to watchtower challenger
        let expected_reward = slash_stake / 2;
        let expected_burn = slash_stake - expected_reward;
        assert_eq!(env.lamports(&env.burn_vault) - burn_before, expected_burn);
        assert_eq!(node_pda_before - env.lamports(&node_pda), slash_stake);
        assert_eq!(disp_pda_before - env.lamports(&disp_pda), slash_stake);
        // Challenger's net gain is counter-bond + 50% reward minus tx fee (5000 lamports)
        assert_eq!(
            env.lamports(&challenger.pubkey()) - ch_before + 5_000,
            slash_stake + expected_reward
        );

        let final_node = env.read_node(node_kp.pubkey().as_array());
        assert_eq!(final_node.bond_lamports, initial_bond - slash_stake);
        assert_eq!(final_node.locked_bond_lamports, 0);
        assert_eq!(final_node.active_disputes, 0);
        assert_eq!(final_node.slashed_count, 1);
        assert_eq!(final_node.status, NODE_STATUS_SLASHED); // 50M < 100M MIN_NODE_BOND

        let final_disp = env.read_dispute(&session_id);
        assert_eq!(final_disp.status, DISPUTE_STATUS_NODE_SLASHED);
    }
}

/// Proof 3: False challenge against an honest tile forfeits 100% of challenger's counter-bond
/// straight to the honest GPU node.
#[test]
fn proof_3_false_challenge_against_honest_tile_forfeits_counter_bond_to_node() {
    let mut env = CourtEnv::new();
    env.warp_slot(800);

    let operator = env.funded_keypair(20_000_000_000);
    let node_kp = env.funded_keypair(10_000_000_000);
    let malicious_challenger = env.funded_keypair(10_000_000_000);

    let initial_bond = 2_000_000_000u64;
    let slash_stake = 1_200_000_000u64;

    let reg = ix_register_node(env.pid, operator.pubkey(), node_kp.pubkey(), initial_bond);
    env.send(&operator, &[&operator, &node_kp], &[reg], 100_000).unwrap();

    let blocks: Vec<[u8; Q4K_BLOCK_BYTES]> = (0..64u64).map(|i| deterministic_q4k_block(i + 5000)).collect();
    let weights = WeightMerkleTree::build(blocks);
    let session_id = [0x99u8; 32];
    let prompt_hash = [0x55u8; 32];

    let honest = ExecutionTrace::run(session_id, 12, prompt_hash, 4, 4, 4, 24, &weights, None);
    let node_sk = kp_to_ed25519_sk(&node_kp);
    let honest_receipt = CommitmentReceipt::sign(
        &node_sk,
        session_id,
        12,
        prompt_hash,
        vec![1, 2, 3, 4],
        honest.layer_merkle_root(),
        honest.logits_sha256,
    );

    // Malicious challenger opens dispute against honest receipt
    let open_ixs = ix_open_dispute(
        env.pid,
        malicious_challenger.pubkey(),
        &honest_receipt,
        slash_stake,
        4,
        4,
        4,
        24,
        weights.root(),
    );
    env.send(&malicious_challenger, &[&malicious_challenger], &open_ixs, 250_000)
        .unwrap();

    // Run 6 interactive rounds where honest defender answers truthfully and malicious challenger
    // forces bisection down to an arbitrary tile (e.g. always picking left/right alternating)
    let sim = WatchtowerSimulator::new(&weights, &honest, &honest);
    for round in 0..BISECTION_TOTAL_ROUNDS {
        let disp = env.read_dispute(&session_id);
        let mid_hash = sim.defender_mid_hash(&disp);
        let def_ix = ix_bisect_defender(env.pid, node_kp.pubkey(), &session_id, mid_hash);
        env.send(&node_kp, &[&node_kp], &[def_ix], 100_000).unwrap();

        let ch_ix = ix_bisect_challenger(
            env.pid,
            malicious_challenger.pubkey(),
            &session_id,
            round % 2 == 1,
        );
        env.send(&malicious_challenger, &[&malicious_challenger], &[ch_ix], 100_000)
            .unwrap();
    }

    let disp = env.read_dispute(&session_id);
    assert_eq!(disp.status, DISPUTE_STATUS_READY_TO_RESOLVE);

    // Honest node submits single-tile witness -> on-chain sBPFv3 reproduces bit-exact right_hash!
    let witness = sim.build_tile_witness(&disp);
    let (node_pda, _) = find_node_pda(&env.pid, node_kp.pubkey().as_array());
    let (disp_pda, _) = find_dispute_pda(&env.pid, &session_id);
    let node_pda_before = env.lamports(&node_pda);
    let disp_pda_before = env.lamports(&disp_pda);
    let burn_before = env.lamports(&env.burn_vault);

    let resolve_ix = ix_resolve_single_tile(
        env.pid,
        node_kp.pubkey(),
        &session_id,
        node_kp.pubkey().as_array(),
        malicious_challenger.pubkey(),
        &witness,
    );
    env.send(&node_kp, &[&node_kp], &[resolve_ix], 300_000).unwrap();

    // 100% of malicious challenger's counter-bond transferred straight into honest node's bond PDA!
    assert_eq!(env.lamports(&node_pda) - node_pda_before, slash_stake);
    assert_eq!(disp_pda_before - env.lamports(&disp_pda), slash_stake);
    assert_eq!(env.lamports(&env.burn_vault), burn_before); // 0 burned on false challenge

    let final_node = env.read_node(node_kp.pubkey().as_array());
    assert_eq!(final_node.bond_lamports, initial_bond + slash_stake);
    assert_eq!(final_node.locked_bond_lamports, 0);
    assert_eq!(final_node.active_disputes, 0);
    assert_eq!(final_node.slashed_count, 0);
    assert_eq!(final_node.status, NODE_STATUS_ACTIVE);

    let final_disp = env.read_dispute(&session_id);
    assert_eq!(final_disp.status, DISPUTE_STATUS_CHALLENGER_SLASHED);
}

/// Proof 4: Stalling / DA-withholding during bisection triggers automatic timeout slash after
/// strictly 150 slots (tested for BOTH Defender stalling and Challenger stalling, plus disputing
/// a node during its Unbonding cooldown window).
#[test]
fn proof_4_stalling_and_da_withholding_triggers_timeout_slash_after_150_slots() {
    let mut env = CourtEnv::new();
    env.warp_slot(1_000);

    let operator = env.funded_keypair(20_000_000_000);
    let node_kp = env.funded_keypair(10_000_000_000);
    let challenger = env.funded_keypair(10_000_000_000);
    let third_party_crank = env.funded_keypair(2_000_000_000);

    let reg = ix_register_node(env.pid, operator.pubkey(), node_kp.pubkey(), 4_000_000_000);
    env.send(&operator, &[&operator, &node_kp], &[reg], 100_000).unwrap();

    let blocks: Vec<[u8; Q4K_BLOCK_BYTES]> = (0..64u64).map(|i| deterministic_q4k_block(i + 9000)).collect();
    let weights = WeightMerkleTree::build(blocks);
    let node_sk = kp_to_ed25519_sk(&node_kp);

    // --- Case A: Defender stalls / withholds DA on TURN_DEFENDER (even after requesting unbond!) ---
    let req_unbond = ix_request_unbond(env.pid, operator.pubkey(), node_kp.pubkey().as_array());
    env.send(&operator, &[&operator], &[req_unbond], 100_000).unwrap();

    let session_a = [0xD1u8; 32];
    let prompt_hash = [0x66u8; 32];
    let trace_a = ExecutionTrace::run(session_a, 3, prompt_hash, 4, 4, 4, 24, &weights, None);
    let receipt_a = CommitmentReceipt::sign(
        &node_sk,
        session_a,
        3,
        prompt_hash,
        vec![10, 20],
        trace_a.layer_merkle_root(),
        trace_a.logits_sha256,
    );

    let stake = 1_000_000_000u64;
    let open_a = ix_open_dispute(
        env.pid,
        challenger.pubkey(),
        &receipt_a,
        stake,
        4,
        4,
        4,
        24,
        weights.root(),
    );
    env.send(&challenger, &[&challenger], &open_a, 250_000).unwrap();
    let deadline_a = env.read_dispute(&session_a).deadline_slot;
    assert_eq!(deadline_a, 1_000 + BISECTION_TIMEOUT_SLOTS);

    // At exact deadline slot (1150), TimeoutSlash must NOT fire yet
    env.warp_slot(deadline_a);
    let too_early = ix_timeout_slash(
        env.pid,
        third_party_crank.pubkey(),
        &session_a,
        node_kp.pubkey().as_array(),
        challenger.pubkey(),
    );
    assert_custom_err(
        &env.send(&third_party_crank, &[&third_party_crank], &[too_early], 100_000),
        CourtError::DeadlineNotReached,
    );

    // Warp 1 slot past deadline (1151): late Defender BisectStep rejected with DeadlineExpired
    env.warp_slot(deadline_a + 1);
    let late_def = ix_bisect_defender(env.pid, node_kp.pubkey(), &session_a, [0x11; 32]);
    assert_custom_err(
        &env.send(&node_kp, &[&node_kp], &[late_def], 100_000),
        CourtError::DeadlineExpired,
    );

    // Permissionless TimeoutSlash executes -> slashes stalling Defender (50% challenger, 50% burn)
    let ch_before = env.lamports(&challenger.pubkey());
    let burn_before = env.lamports(&env.burn_vault);
    let slash_a = ix_timeout_slash(
        env.pid,
        third_party_crank.pubkey(),
        &session_a,
        node_kp.pubkey().as_array(),
        challenger.pubkey(),
    );
    env.send(&third_party_crank, &[&third_party_crank], &[slash_a], 150_000)
        .unwrap();

    assert_eq!(env.lamports(&challenger.pubkey()) - ch_before, stake + stake / 2);
    assert_eq!(env.lamports(&env.burn_vault) - burn_before, stake / 2);
    assert_eq!(env.read_dispute(&session_a).status, DISPUTE_STATUS_NODE_SLASHED);
    assert_eq!(env.read_node(node_kp.pubkey().as_array()).bond_lamports, 3_000_000_000);

    // --- Case B: Challenger stalls on TURN_CHALLENGER past 150 slots -> forfeits counter-bond ---
    let session_b = [0xD2u8; 32];
    let trace_b = ExecutionTrace::run(session_b, 3, prompt_hash, 4, 4, 4, 24, &weights, None);
    let receipt_b = CommitmentReceipt::sign(
        &node_sk,
        session_b,
        3,
        prompt_hash,
        vec![30, 40],
        trace_b.layer_merkle_root(),
        trace_b.logits_sha256,
    );
    let open_b = ix_open_dispute(
        env.pid,
        challenger.pubkey(),
        &receipt_b,
        stake,
        4,
        4,
        4,
        24,
        weights.root(),
    );
    env.send(&challenger, &[&challenger], &open_b, 250_000).unwrap();

    // Defender responds promptly -> flips turn to TURN_CHALLENGER
    let def_move = ix_bisect_defender(
        env.pid,
        node_kp.pubkey(),
        &session_b,
        trace_b.boundary_hashes[32],
    );
    env.send(&node_kp, &[&node_kp], &[def_move], 100_000).unwrap();
    let deadline_b = env.read_dispute(&session_b).deadline_slot;
    assert_eq!(deadline_b, env.current_slot() + BISECTION_TIMEOUT_SLOTS);

    // Challenger stalls past deadline -> TimeoutSlash awards 100% counter-bond to Defender!
    env.warp_slot(deadline_b + 1);
    let (node_pda, _) = find_node_pda(&env.pid, node_kp.pubkey().as_array());
    let node_pda_before = env.lamports(&node_pda);
    let slash_b = ix_timeout_slash(
        env.pid,
        third_party_crank.pubkey(),
        &session_b,
        node_kp.pubkey().as_array(),
        challenger.pubkey(),
    );
    env.send(&third_party_crank, &[&third_party_crank], &[slash_b], 150_000)
        .unwrap();

    assert_eq!(env.lamports(&node_pda) - node_pda_before, stake);
    assert_eq!(env.read_dispute(&session_b).status, DISPUTE_STATUS_CHALLENGER_SLASHED);
    assert_eq!(env.read_node(node_kp.pubkey().as_array()).bond_lamports, 4_000_000_000);
}

/// Proof 5: Bit-identical 20-bit integer Q4_K_M tile parity across:
///   (a) `unbound_common::vminfer::kernels::tile_dot` + `acc_round`
///   (b) `unbound_compute_court_prog::tile::eval_q4k_tile_acc`
///   (c) Portable CUDA kernel `kernels/vminfer_int_tile.cu` (compiled with `gcc -x c` to verify
///       exact C/CUDA `vminfer_q4k_tile_dot_host_ref` + `vminfer_acc_round` bit-identity)
///   (d) Compiled Solana sBPFv3 `ResolveSingleTile` executing on-chain in LiteSVM.
#[test]
fn proof_5_bit_identical_tile_parity_host_cuda_kernel_and_sbpfv3() {
    // 1. Cross-check Rust vminfer kernel vs ComputeCourt tile wrapper vs CUDA C kernel source
    let num_cases = 16usize;
    let mut q4k_blocks = Vec::with_capacity(num_cases * Q4K_BLOCK_BYTES);
    let mut x_vals_i32 = Vec::with_capacity(num_cases * 256);
    let mut init_accs: Vec<Acc> = Vec::with_capacity(num_cases);
    let mut rust_accs: Vec<Acc> = Vec::with_capacity(num_cases);
    let mut rust_q24: Vec<i64> = Vec::with_capacity(num_cases);

    for c in 0..num_cases {
        let block = deterministic_q4k_block(777 + c as u64);
        q4k_blocks.extend_from_slice(&block);

        let mut x_bytes = [0u8; X_Q20_BYTES];
        let mut x_i64 = [0i64; 256];
        let mut bs = [0i64; 16];
        for i in 0..256 {
            let v: i32 = if c == 0 && i == 0 {
                1 << 20 // exact +2^20 boundary
            } else if c == 0 && i == 1 {
                -(1 << 20) // exact -2^20 boundary
            } else {
                let raw = ((c as u64 * 131 + i as u64 * 997 + 17)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    >> 43) as i32;
                (raw & 0x1F_FFFF) - (1 << 20)
            };
            x_bytes[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
            x_vals_i32.push(v);
            x_i64[i] = v as i64;
            bs[i / 16] += v as i64;
        }

        // Non-zero initial 128-bit accumulator that exercises carry across 64-bit lo->hi boundary
        let acc_in: Acc = [
            0xFFFF_FFFF_FFFF_FF00u64.wrapping_add(c as u64 * 37),
            if c % 2 == 0 { 0x0000_0000_0000_0003 } else { 0xFFFF_FFFF_FFFF_FFFC },
        ];
        init_accs.push(acc_in);

        // (a) Direct `unbound-vminfer-prog` kernel
        let mut direct_acc = [acc_in];
        tile_dot(Q4_K, &block, 0, 1, false, &x_i64, &bs, &mut direct_acc);

        // (b) ComputeCourt `eval_q4k_tile_acc`
        let court_acc = eval_q4k_tile_acc(&x_bytes, &block, acc_in).unwrap();
        assert_eq!(direct_acc[0], court_acc, "case {c}: vminfer vs court acc mismatch");

        // Associativity check: adding block to [0,0] then adding acc_in equals adding into acc_in
        let delta_only = eval_q4k_tile_acc(&x_bytes, &block, [0, 0]).unwrap();
        let (sum_lo, carry) = acc_in[0].overflowing_add(delta_only[0]);
        let sum_hi = acc_in[1].wrapping_add(delta_only[1]).wrapping_add(carry as u64);
        assert_eq!([sum_lo, sum_hi], court_acc, "case {c}: 128-bit associativity violated");

        rust_accs.push(court_acc);
        rust_q24.push(acc_round(&court_acc, 24));
    }

    // (c) Compile and run `kernels/vminfer_int_tile.cu` host reference with gcc (CPU-only, zero GPU)
    let kernel_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("kernels/vminfer_int_tile.cu");
    let tmp_dir = std::env::temp_dir().join(format!("cc_cuda_parity_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let harness_c = tmp_dir.join("harness.c");
    let bin_path = tmp_dir.join("parity_bin");
    let input_bin = tmp_dir.join("inputs.bin");

    // Pack binary test vectors for the C harness
    let mut blob = Vec::new();
    blob.extend_from_slice(&(num_cases as u32).to_le_bytes());
    blob.extend_from_slice(&q4k_blocks);
    for &v in &x_vals_i32 {
        blob.extend_from_slice(&v.to_le_bytes());
    }
    for acc in &init_accs {
        blob.extend_from_slice(&acc[0].to_le_bytes());
        blob.extend_from_slice(&acc[1].to_le_bytes());
    }
    std::fs::write(&input_bin, &blob).unwrap();

    let harness_src = format!(
        r#"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "{}"

int main(int argc, char** argv) {{
    if (argc < 2) return 2;
    FILE* f = fopen(argv[1], "rb");
    if (!f) return 3;
    uint32_t n = 0;
    if (fread(&n, 4, 1, f) != 1) return 4;
    uint8_t* blocks = (uint8_t*)malloc((size_t)n * 144);
    int32_t* xs = (int32_t*)malloc((size_t)n * 256 * sizeof(int32_t));
    VminferAcc128* accs = (VminferAcc128*)malloc((size_t)n * sizeof(VminferAcc128));
    if (fread(blocks, 144, n, f) != n) return 5;
    if (fread(xs, sizeof(int32_t), (size_t)n * 256, f) != (size_t)n * 256) return 6;
    if (fread(accs, sizeof(VminferAcc128), n, f) != n) return 7;
    fclose(f);

    for (uint32_t c = 0; c < n; ++c) {{
        int64_t bs[16];
        for (int g = 0; g < 16; ++g) {{
            int64_t s = 0;
            for (int j = 0; j < 16; ++j) s += (int64_t)xs[c * 256 + g * 16 + j];
            bs[g] = s;
        }}
        int32_t rc = vminfer_q4k_tile_dot_host_ref(
            blocks + (size_t)c * 144,
            xs + (size_t)c * 256,
            bs,
            &accs[c],
            1u,
            1u
        );
        if (rc != 0) return 8;
        int64_t q24 = vminfer_acc_round(accs[c], 24u);
        printf("%016llx %016llx %lld\n",
            (unsigned long long)accs[c].lo,
            (unsigned long long)accs[c].hi,
            (long long)q24);
    }}
    free(blocks); free(xs); free(accs);
    return 0;
}}
"#,
        kernel_path.display()
    );
    std::fs::write(&harness_c, harness_src).unwrap();

    let compile = Command::new("gcc")
        .args(["-O2", "-Wall", "-Wextra", "-Werror", "-x", "c"])
        .arg(&harness_c)
        .arg("-o")
        .arg(&bin_path)
        .output()
        .expect("gcc must be available to verify CUDA kernel C parity");
    assert!(
        compile.status.success(),
        "gcc failed on vminfer_int_tile.cu:\n{}",
        String::from_utf8_lossy(&compile.stderr)
    );

    let run = Command::new(&bin_path)
        .arg(&input_bin)
        .output()
        .expect("run parity binary");
    assert!(run.status.success());
    let stdout = String::from_utf8(run.stdout).unwrap();
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), num_cases);
    for (c, line) in lines.iter().enumerate() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        let lo = u64::from_str_radix(parts[0], 16).unwrap();
        let hi = u64::from_str_radix(parts[1], 16).unwrap();
        let q24: i64 = parts[2].parse().unwrap();
        assert_eq!([lo, hi], rust_accs[c], "case {c}: CUDA kernel 128-bit acc != Rust vminfer");
        assert_eq!(q24, rust_q24[c], "case {c}: CUDA kernel acc_round != Rust vminfer");
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);

    // (d) Verify sBPFv3 on-chain `ResolveSingleTile` achieves bit-identical state-hash parity
    // with the host engine on BOTH a mid-phase tile (index 17) AND a phase-end tile (index 31)
    for target_tile in [17u32, 31u32] {
        let mut env = CourtEnv::new();
        let operator = env.funded_keypair(10_000_000_000);
        let node_kp = env.funded_keypair(10_000_000_000);
        let challenger = env.funded_keypair(10_000_000_000);

        let reg = ix_register_node(env.pid, operator.pubkey(), node_kp.pubkey(), 2_000_000_000);
        env.send(&operator, &[&operator, &node_kp], &[reg], 100_000).unwrap();

        let blocks: Vec<[u8; Q4K_BLOCK_BYTES]> =
            (0..64u64).map(|i| deterministic_q4k_block(333 + i + target_tile as u64)).collect();
        let weights = WeightMerkleTree::build(blocks);
        let mut session_id = [0xF0u8; 32];
        session_id[0] = target_tile as u8;
        let prompt_hash = [0xABu8; 32];

        let host_trace = ExecutionTrace::run(session_id, 77, prompt_hash, 4, 4, 4, 24, &weights, None);

        // Verify host single-tile evaluator matches full trace
        let (host_next_hash, _, _) = eval_single_tile_expected_hash::<CourtSha>(
            &session_id,
            77,
            target_tile as u64,
            4,
            24,
            &host_trace.chain_states[target_tile as usize],
            &host_trace.x_states[target_tile as usize],
            host_trace.acc_states[target_tile as usize],
            &weights.blocks[target_tile as usize],
        )
        .unwrap();
        assert_eq!(host_next_hash, host_trace.boundary_hashes[target_tile as usize + 1]);

        let node_sk = kp_to_ed25519_sk(&node_kp);
        let receipt = CommitmentReceipt::sign(
            &node_sk,
            session_id,
            77,
            prompt_hash,
            vec![5, 6, 7],
            host_trace.layer_merkle_root(),
            host_trace.logits_sha256,
        );
        let open_ixs = ix_open_dispute(
            env.pid,
            challenger.pubkey(),
            &receipt,
            1_000_000_000,
            4,
            4,
            4,
            24,
            weights.root(),
        );
        env.send(&challenger, &[&challenger], &open_ixs, 250_000).unwrap();

        // Steer bisection directly to `target_tile`
        let sim = WatchtowerSimulator::new(&weights, &host_trace, &host_trace);
        let target_bits = [
            (target_tile >> 5) & 1 == 1,
            (target_tile >> 4) & 1 == 1,
            (target_tile >> 3) & 1 == 1,
            (target_tile >> 2) & 1 == 1,
            (target_tile >> 1) & 1 == 1,
            target_tile & 1 == 1,
        ];
        for choose_right in target_bits {
            let disp = env.read_dispute(&session_id);
            let mid_hash = sim.defender_mid_hash(&disp);
            let def_ix = ix_bisect_defender(env.pid, node_kp.pubkey(), &session_id, mid_hash);
            env.send(&node_kp, &[&node_kp], &[def_ix], 100_000).unwrap();
            let ch_ix = ix_bisect_challenger(env.pid, challenger.pubkey(), &session_id, choose_right);
            env.send(&challenger, &[&challenger], &[ch_ix], 100_000).unwrap();
        }
        let disp = env.read_dispute(&session_id);
        assert_eq!(disp.global_disputed_tile_idx(), target_tile as u64);
        assert_eq!(disp.right_hash, host_next_hash);

        // Execute on-chain sBPFv3 single-tile verifier: MUST match host bit-for-bit -> honest node wins
        let witness = sim.build_tile_witness(&disp);
        let resolve_ix = ix_resolve_single_tile(
            env.pid,
            node_kp.pubkey(),
            &session_id,
            node_kp.pubkey().as_array(),
            challenger.pubkey(),
            &witness,
        );
        env.send(&node_kp, &[&node_kp], &[resolve_ix], 300_000).unwrap();
        assert_eq!(
            env.read_dispute(&session_id).status,
            DISPUTE_STATUS_CHALLENGER_SLASHED,
            "sBPFv3 verifier must match host trace bit-for-bit on tile {target_tile}"
        );
        assert_eq!(
            acc_to_bytes(host_trace.acc_states[target_tile as usize]),
            witness.acc_in_bytes
        );
    }
}

/// Red-team security invariants: forged Ed25519 signatures, missing precompile, wrong-turn actor,
/// invalid bisection geometry, and out-of-range 20-bit activations.
#[test]
fn redteam_security_invariants_ed25519_turns_geometry_and_bounds() {
    let mut env = CourtEnv::new();
    env.warp_slot(2_000);

    let operator = env.funded_keypair(20_000_000_000);
    let node_kp = env.funded_keypair(10_000_000_000);
    let challenger = env.funded_keypair(10_000_000_000);
    let user = env.funded_keypair(10_000_000_000);
    let impostor = env.funded_keypair(5_000_000_000);

    let reg = ix_register_node(env.pid, operator.pubkey(), node_kp.pubkey(), 3_000_000_000);
    env.send(&operator, &[&operator, &node_kp], &[reg], 100_000).unwrap();

    let blocks: Vec<[u8; Q4K_BLOCK_BYTES]> = (0..64u64).map(deterministic_q4k_block).collect();
    let weights = WeightMerkleTree::build(blocks);
    let session_id = [0xEEu8; 32];
    let prompt_hash = [0x12u8; 32];
    let trace = ExecutionTrace::run(session_id, 5, prompt_hash, 4, 4, 4, 24, &weights, None);

    let node_sk = kp_to_ed25519_sk(&node_kp);
    let valid_receipt = CommitmentReceipt::sign(
        &node_sk,
        session_id,
        5,
        prompt_hash,
        vec![99, 100],
        trace.layer_merkle_root(),
        trace.logits_sha256,
    );

    // 1. Forged Ed25519 signature (1 bit flipped) rejected by precompile
    let mut forged_receipt = valid_receipt.clone();
    forged_receipt.ed25519_sig[0] ^= 0x01;
    let forged_ixs = ix_open_dispute(
        env.pid,
        challenger.pubkey(),
        &forged_receipt,
        1_000_000_000,
        4,
        4,
        4,
        24,
        weights.root(),
    );
    assert!(env.send(&challenger, &[&challenger], &forged_ixs, 250_000).is_err());

    // 2. Missing preceding Ed25519 precompile instruction rejected
    let [_, court_only_ix] = ix_open_dispute(
        env.pid,
        challenger.pubkey(),
        &valid_receipt,
        1_000_000_000,
        4,
        4,
        4,
        24,
        weights.root(),
    );
    assert!(env.send(&challenger, &[&challenger], &[court_only_ix], 250_000).is_err());

    // 3. Invalid bisection geometry (total_steps == 0 or total_steps > 2^48) rejected
    let bad_zero = ix_open_dispute_parameterized(
        env.pid,
        challenger.pubkey(),
        &valid_receipt,
        1_000_000_000,
        0,
        64,
        4,
        24,
        weights.root(),
        [0u8; 32],
        [0u8; 32],
    );
    assert_custom_err(
        &env.send(&challenger, &[&challenger], &bad_zero, 250_000),
        CourtError::InvalidBisectionGeometry,
    );
    let bad_huge = ix_open_dispute_parameterized(
        env.pid,
        challenger.pubkey(),
        &valid_receipt,
        1_000_000_000,
        (1u64 << 49) + 1,
        64,
        4,
        24,
        weights.root(),
        [0u8; 32],
        [0u8; 32],
    );
    assert_custom_err(
        &env.send(&challenger, &[&challenger], &bad_huge, 250_000),
        CourtError::InvalidBisectionGeometry,
    );

    // 4. Valid OpenDispute -> verify wrong-turn actor rejection for both turns
    let good_open = ix_open_dispute(
        env.pid,
        challenger.pubkey(),
        &valid_receipt,
        1_000_000_000,
        4,
        4,
        4,
        24,
        weights.root(),
    );
    env.send(&challenger, &[&challenger], &good_open, 250_000).unwrap();

    // Challenger trying to move on TURN_DEFENDER -> WrongTurnActor
    let wrong_ch = ix_bisect_challenger(env.pid, challenger.pubkey(), &session_id, false);
    assert_custom_err(
        &env.send(&challenger, &[&challenger], &[wrong_ch], 100_000),
        CourtError::WrongTurnActor,
    );

    // Impostor trying to move on TURN_DEFENDER -> WrongTurnActor
    let wrong_imp = ix_bisect_defender(env.pid, impostor.pubkey(), &session_id, [0xAA; 32]);
    assert_custom_err(
        &env.send(&impostor, &[&impostor], &[wrong_imp], 100_000),
        CourtError::WrongTurnActor,
    );

    // Defender moves properly -> flips to TURN_CHALLENGER; Defender trying to move again -> WrongTurnActor
    let good_def = ix_bisect_defender(
        env.pid,
        node_kp.pubkey(),
        &session_id,
        trace.boundary_hashes[32],
    );
    env.send(&node_kp, &[&node_kp], &[good_def], 100_000).unwrap();
    let double_def = ix_bisect_defender(env.pid, node_kp.pubkey(), &session_id, [0xBB; 32]);
    assert_custom_err(
        &env.send(&node_kp, &[&node_kp], &[double_def], 100_000),
        CourtError::WrongTurnActor,
    );

    // 5. Forged chunk voucher signature rejected
    let open_escr = ix_open_session_escrow(
        env.pid,
        user.pubkey(),
        node_kp.pubkey().as_array(),
        [0xE5; 32],
        500_000_000,
        500,
        500,
    );
    env.send(&user, &[&user], &[open_escr], 150_000).unwrap();

    let impostor_sk = kp_to_ed25519_sk(&impostor);
    let forged_voucher = SignedChunkVoucher::sign(
        &impostor_sk,
        ChunkVoucherView {
            session_id: [0xE5; 32],
            user_pubkey: *user.pubkey().as_array(),
            node_pubkey: *node_kp.pubkey().as_array(),
            chunk_index: 1,
            chunk_tokens: 16,
            cumulative_tokens: 16,
            cumulative_lamports: 100_000_000,
            chunk_receipt_hash: valid_receipt.sha256(),
        },
    );
    let forged_v_ixs =
        ix_settle_chunk_voucher(env.pid, node_kp.pubkey(), operator.pubkey(), &forged_voucher);
    assert!(env.send(&node_kp, &[&node_kp], &forged_v_ixs, 150_000).is_err());

    // 6. Out-of-20-bit-range activation rejected by eval_q4k_tile_acc
    let mut bad_x = [0u8; X_Q20_BYTES];
    bad_x[0..4].copy_from_slice(&((1i32 << 20) + 1).to_le_bytes());
    let err = eval_q4k_tile_acc(&bad_x, &weights.blocks[0], [0, 0]).unwrap_err();
    assert_eq!(err, CourtError::ActivationOutOf20BitRange);
}

/// Helper to execute all dynamic bisection rounds on-chain against a `SparseLargeTraceOracle`.
fn run_sparse_bisection_onchain(
    env: &mut CourtEnv,
    node_kp: &Keypair,
    challenger: &Keypair,
    session_id: &[u8; 32],
    oracle: &SparseLargeTraceOracle,
    honest_mode: bool,
) -> DisputeAccount {
    let mut rounds_executed = 0u8;
    loop {
        let disp = env.read_dispute(session_id);
        if disp.status == DISPUTE_STATUS_READY_TO_RESOLVE {
            assert_eq!(disp.round, rounds_executed);
            assert!(disp.round <= disp.max_rounds);
            return disp;
        }
        assert_eq!(disp.status, DISPUTE_STATUS_ACTIVE);
        assert_eq!(disp.turn, TURN_DEFENDER);

        let mid = disp.current_mid();
        let mid_hash = if honest_mode {
            oracle.honest_hash_at(mid)
        } else {
            oracle.defender_hash_at(mid)
        };
        let def_ix = ix_bisect_defender(env.pid, node_kp.pubkey(), session_id, mid_hash);
        env.send(node_kp, &[node_kp], &[def_ix], 100_000).unwrap();

        let disp_mid = env.read_dispute(session_id);
        assert_eq!(disp_mid.turn, TURN_CHALLENGER);
        let choose_right = if honest_mode {
            // Malicious challenger steers specifically toward `oracle.pivot_step`
            mid <= oracle.pivot_step
        } else {
            oracle.honest_hash_at(mid) == mid_hash
        };
        let ch_ix = ix_bisect_challenger(env.pid, challenger.pubkey(), session_id, choose_right);
        env.send(challenger, &[challenger], &[ch_ix], 100_000).unwrap();
        rounds_executed += 1;
    }
}

/// Proof 6: Parameterized 20-round (~660K-step) single-token trace on-chain in LiteSVM sBPFv3:
/// - Dishonest prover (1-bit fault at step 421,337 of 660,000) isolated in <= 20 rounds, slashed,
///   and temporary `DisputeAccount` closed via `0x0D CloseDispute` with 100% rent refund.
/// - Honest prover defense over 660,000 steps slashes false challenger and refunds dispute rent.
#[test]
fn proof_6_parameterized_20_round_660k_step_single_token_dispute_and_rent_refund() {
    let total_steps: u64 = 660_000;
    assert_eq!(ceil_log2_u64(total_steps), 20);
    let pivot_step: u64 = 421_337;

    let blocks: Vec<[u8; Q4K_BLOCK_BYTES]> =
        (0..64u64).map(|i| deterministic_q4k_block(20_000 + i)).collect();
    let weights = WeightMerkleTree::build(blocks);

    // --- Case A: Dishonest prover slashed + temporary dispute account rent refund ---
    {
        let mut env = CourtEnv::new();
        env.warp_slot(3_000);
        let operator = env.funded_keypair(10_000_000_000);
        let node_kp = env.funded_keypair(10_000_000_000);
        let challenger = env.funded_keypair(10_000_000_000);

        let initial_bond = 500_000_000u64;
        let slash_stake = 200_000_000u64;
        let reg = ix_register_node(env.pid, operator.pubkey(), node_kp.pubkey(), initial_bond);
        env.send(&operator, &[&operator, &node_kp], &[reg], 100_000).unwrap();

        let session_id = [0x66u8; 32];
        let prompt_hash = [0x19u8; 32];
        let oracle = SparseLargeTraceOracle::new(
            session_id,
            101,
            prompt_hash,
            [0u8; 32],
            [0u8; 32],
            total_steps,
            16,
            24,
            pivot_step,
            &weights,
            Some(1u64),
        );
        assert_ne!(oracle.honest_final_root(), oracle.defender_final_root());

        let node_sk = kp_to_ed25519_sk(&node_kp);
        let receipt = CommitmentReceipt::sign(
            &node_sk,
            session_id,
            101,
            prompt_hash,
            vec![1657],
            oracle.defender_final_root(),
            [0xAB; 32],
        );

        let open_ixs = ix_open_dispute_parameterized(
            env.pid,
            challenger.pubkey(),
            &receipt,
            slash_stake,
            total_steps,
            weights.blocks.len() as u64,
            16,
            24,
            weights.root(),
            [0u8; 32],
            [0u8; 32],
        );
        env.send(&challenger, &[&challenger], &open_ixs, 250_000).unwrap();

        let disp0 = env.read_dispute(&session_id);
        assert_eq!(disp0.total_steps, total_steps);
        assert_eq!(disp0.max_rounds, 20);
        assert_eq!(disp0.weights_root, weights.root());

        // Cannot close active dispute before resolution
        let close_early = ix_close_dispute(env.pid, challenger.pubkey(), &session_id, challenger.pubkey());
        assert_custom_err(
            &env.send(&challenger, &[&challenger], &[close_early], 100_000),
            CourtError::InvalidDisputeStatus,
        );

        // Execute all 20 rounds of binary search on-chain in LiteSVM
        let disp = run_sparse_bisection_onchain(&mut env, &node_kp, &challenger, &session_id, &oracle, false);
        assert_eq!(disp.disputed_step, pivot_step);
        assert!(disp.round == 19 || disp.round == 20, "expected 19 or 20 rounds, got {}", disp.round);

        // Resolve single atomic tile on sBPFv3 -> slashes cheating node
        let witness = oracle.build_pivot_witness(&weights);
        let resolve_ix = ix_resolve_single_tile(
            env.pid,
            challenger.pubkey(),
            &session_id,
            node_kp.pubkey().as_array(),
            challenger.pubkey(),
            &witness,
        );
        let meta = env.send(&challenger, &[&challenger], &[resolve_ix], 300_000).unwrap();
        assert!(meta.compute_units_consumed < 300_000);
        assert_eq!(env.read_dispute(&session_id).status, DISPUTE_STATUS_NODE_SLASHED);
        assert_eq!(env.read_node(node_kp.pubkey().as_array()).bond_lamports, initial_bond - slash_stake);

        // Close resolved DisputeAccount -> 100% temporary rent refunded to challenger!
        let (disp_pda, _) = find_dispute_pda(&env.pid, &session_id);
        let rent_to_refund = env.lamports(&disp_pda);
        assert!(rent_to_refund > 0);
        let ch_before_close = env.lamports(&challenger.pubkey());
        let close_ix = ix_close_dispute(env.pid, challenger.pubkey(), &session_id, challenger.pubkey());
        env.send(&challenger, &[&challenger], &[close_ix], 100_000).unwrap();

        assert_eq!(env.lamports(&disp_pda), 0);
        assert_eq!(env.lamports(&challenger.pubkey()) - ch_before_close + 5_000, rent_to_refund);
    }

    // --- Case B: Honest prover defense over 660,000 steps + rent refund ---
    {
        let mut env = CourtEnv::new();
        env.warp_slot(4_000);
        let operator = env.funded_keypair(10_000_000_000);
        let node_kp = env.funded_keypair(10_000_000_000);
        let challenger = env.funded_keypair(10_000_000_000);

        let initial_bond = 500_000_000u64;
        let slash_stake = 200_000_000u64;
        let reg = ix_register_node(env.pid, operator.pubkey(), node_kp.pubkey(), initial_bond);
        env.send(&operator, &[&operator, &node_kp], &[reg], 100_000).unwrap();

        let session_id = [0x67u8; 32];
        let prompt_hash = [0x29u8; 32];
        let oracle = SparseLargeTraceOracle::new(
            session_id,
            101,
            prompt_hash,
            [0u8; 32],
            [0u8; 32],
            total_steps,
            16,
            24,
            pivot_step,
            &weights,
            None,
        );
        let node_sk = kp_to_ed25519_sk(&node_kp);
        let receipt = CommitmentReceipt::sign(
            &node_sk,
            session_id,
            101,
            prompt_hash,
            vec![1657],
            oracle.honest_final_root(),
            [0xCD; 32],
        );
        let open_ixs = ix_open_dispute_parameterized(
            env.pid,
            challenger.pubkey(),
            &receipt,
            slash_stake,
            total_steps,
            weights.blocks.len() as u64,
            16,
            24,
            weights.root(),
            [0u8; 32],
            [0u8; 32],
        );
        env.send(&challenger, &[&challenger], &open_ixs, 250_000).unwrap();

        let disp = run_sparse_bisection_onchain(&mut env, &node_kp, &challenger, &session_id, &oracle, true);
        assert_eq!(disp.disputed_step, pivot_step);

        let witness = oracle.build_pivot_witness(&weights);
        let resolve_ix = ix_resolve_single_tile(
            env.pid,
            node_kp.pubkey(),
            &session_id,
            node_kp.pubkey().as_array(),
            challenger.pubkey(),
            &witness,
        );
        env.send(&node_kp, &[&node_kp], &[resolve_ix], 300_000).unwrap();
        assert_eq!(env.read_dispute(&session_id).status, DISPUTE_STATUS_CHALLENGER_SLASHED);
        assert_eq!(env.read_node(node_kp.pubkey().as_array()).bond_lamports, initial_bond + slash_stake);

        let (disp_pda, _) = find_dispute_pda(&env.pid, &session_id);
        let rent_to_refund = env.lamports(&disp_pda);
        let ch_before = env.lamports(&challenger.pubkey());
        let close_ix = ix_close_dispute(env.pid, node_kp.pubkey(), &session_id, challenger.pubkey());
        env.send(&node_kp, &[&node_kp], &[close_ix], 100_000).unwrap();
        assert_eq!(env.lamports(&disp_pda), 0);
        assert_eq!(env.lamports(&challenger.pubkey()) - ch_before, rent_to_refund);
    }
}

/// Proof 7: Parameterized 30-round (~660M-step) 1,000-token multi-turn dispute with non-zero
/// `kv_checkpoint_root` and `prev_receipt_hash` context anchoring, external blob `weights_root`,
/// full 30-round sBPFv3 bisection, slashing, and 100% temporary dispute account rent refund.
#[test]
fn proof_7_parameterized_30_round_660m_step_multi_token_with_kv_checkpoint_and_rent_refund() {
    let total_steps: u64 = 660_000_000;
    assert_eq!(ceil_log2_u64(total_steps), 30);
    let pivot_step: u64 = 412_345_678;

    let mut env = CourtEnv::new();
    env.warp_slot(5_000);
    let operator = env.funded_keypair(10_000_000_000);
    let node_kp = env.funded_keypair(10_000_000_000);
    let challenger = env.funded_keypair(10_000_000_000);

    let initial_bond = 1_000_000_000u64;
    let slash_stake = 300_000_000u64;
    let reg = ix_register_node(env.pid, operator.pubkey(), node_kp.pubkey(), initial_bond);
    env.send(&operator, &[&operator, &node_kp], &[reg], 100_000).unwrap();

    // External-blob model weight root (128 Q4_K weight tiles -> depth 7; scales to 48 in contract)
    let blocks: Vec<[u8; Q4K_BLOCK_BYTES]> =
        (0..128u64).map(|i| deterministic_q4k_block(30_000 + i)).collect();
    let weights = WeightMerkleTree::build(blocks);

    let session_id = [0x77u8; 32];
    let prompt_hash = [0x31u8; 32];
    let kv_checkpoint_root = [0xA1u8; 32];
    let prev_receipt_hash = [0xB2u8; 32];

    let oracle = SparseLargeTraceOracle::new(
        session_id,
        303,
        prompt_hash,
        kv_checkpoint_root,
        prev_receipt_hash,
        total_steps,
        32,
        24,
        pivot_step,
        &weights,
        Some(0x80u64),
    );
    // Verify contextual initial hash differs from zero-context hash
    let zero_ctx_hash = unbound_compute_court_prog::tile::compute_initial_state_hash::<CourtSha>(
        &session_id,
        303,
        &prompt_hash,
    );
    assert_ne!(oracle.initial_hash, zero_ctx_hash);

    let node_sk = kp_to_ed25519_sk(&node_kp);
    let receipt = CommitmentReceipt::sign(
        &node_sk,
        session_id,
        303,
        prompt_hash,
        vec![10, 20, 30, 40],
        oracle.defender_final_root(),
        [0xEF; 32],
    );

    let open_ixs = ix_open_dispute_parameterized(
        env.pid,
        challenger.pubkey(),
        &receipt,
        slash_stake,
        total_steps,
        weights.blocks.len() as u64,
        32,
        24,
        weights.root(),
        kv_checkpoint_root,
        prev_receipt_hash,
    );
    env.send(&challenger, &[&challenger], &open_ixs, 250_000).unwrap();

    let disp0 = env.read_dispute(&session_id);
    assert_eq!(disp0.total_steps, total_steps);
    assert_eq!(disp0.max_rounds, 30);
    assert_eq!(disp0.kv_checkpoint_root, kv_checkpoint_root);
    assert_eq!(disp0.prev_receipt_hash, prev_receipt_hash);
    assert_eq!(disp0.left_hash, oracle.initial_hash);
    assert!(disp0.has_turn_context());

    // Execute all 30 bisection rounds on-chain in LiteSVM sBPFv3
    let disp = run_sparse_bisection_onchain(&mut env, &node_kp, &challenger, &session_id, &oracle, false);
    assert_eq!(disp.disputed_step, pivot_step);
    assert!(disp.round == 29 || disp.round == 30, "expected 29 or 30 rounds, got {}", disp.round);

    // Resolve single leaf tile on sBPFv3 -> slashes cheating node
    let witness = oracle.build_pivot_witness(&weights);
    let resolve_ix = ix_resolve_single_tile(
        env.pid,
        challenger.pubkey(),
        &session_id,
        node_kp.pubkey().as_array(),
        challenger.pubkey(),
        &witness,
    );
    let meta = env.send(&challenger, &[&challenger], &[resolve_ix], 300_000).unwrap();
    assert!(meta.compute_units_consumed < 300_000);
    assert_eq!(env.read_dispute(&session_id).status, DISPUTE_STATUS_NODE_SLASHED);
    assert_eq!(env.read_node(node_kp.pubkey().as_array()).bond_lamports, initial_bond - slash_stake);

    // Reclaim 100% of temporary dispute PDA rent
    let (disp_pda, _) = find_dispute_pda(&env.pid, &session_id);
    let rent_before = env.lamports(&disp_pda);
    assert!(rent_before > 0);
    let ch_before = env.lamports(&challenger.pubkey());
    let close_ix = ix_close_dispute(env.pid, challenger.pubkey(), &session_id, challenger.pubkey());
    env.send(&challenger, &[&challenger], &[close_ix], 100_000).unwrap();
    assert_eq!(env.lamports(&disp_pda), 0);
    assert_eq!(env.lamports(&challenger.pubkey()) - ch_before + 5_000, rent_before);
}

