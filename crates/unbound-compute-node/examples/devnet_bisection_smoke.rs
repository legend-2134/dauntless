//! Live Solana Devnet RPC smoke test for parameterized `ComputeCourt` (`unbound-compute-court-prog`):
//! Executes `0x00 RegisterNode` -> `0x04 OpenDispute` (total_steps = 660,000, max_rounds = 20,
//! with non-zero `kv_checkpoint_root` + `prev_receipt_hash`) -> 20 real interactive `0x05 BisectStep`
//! rounds (batched 4 rounds/tx = 5 Devnet txs) -> `0x07 ResolveSingleTile` (single atomic Q4_K_M tile
//! execution inside sBPFv3) -> `0x0D CloseDispute` (100% temporary DisputeAccount rent refund).
//!
//! Also supports `--recover <NODE_PUBKEY>` to execute `TimeoutSlash` + `CloseDispute` on an expired
//! Devnet dispute and reclaim the counter-bond, slash reward, and temporary PDA rent.

use anyhow::{anyhow, bail, Context, Result};
use base64::Engine as _;
use ed25519_dalek::SigningKey;
use reqwest::Client;
use serde_json::{json, Value};
use solana_address::Address;
use solana_hash::Hash;
use solana_instruction::Instruction;
use solana_keypair::Keypair;
use solana_message::{
    v1::{Message as V1Message, TransactionConfig},
    Message as LegacyMessage, VersionedMessage,
};
use solana_signer::Signer;
use solana_transaction::{versioned::VersionedTransaction, Transaction};
use std::str::FromStr;
use std::time::Duration;
use unbound_compute_court_prog::{
    state::*,
    tile::Q4K_BLOCK_BYTES,
    watchtower::*,
};

const DEVNET_RPC: &str = "https://api.devnet.solana.com";

fn load_keypair(path: &str) -> Result<Keypair> {
    let raw = std::fs::read_to_string(path).with_context(|| format!("read {path}"))?;
    let bytes: Vec<u8> = serde_json::from_str(&raw)?;
    Keypair::try_from(bytes.as_slice()).map_err(|e| anyhow!("invalid keypair: {e}"))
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
    let d_bits = ((next_u8() & 1) as u16) << 15
        | ((10u16 + (next_u8() as u16 % 10)) << 10)
        | (((next_u8() as u16) << 2) & 0x3ff);
    let m_bits = ((next_u8() & 1) as u16) << 15
        | ((10u16 + (next_u8() as u16 % 10)) << 10)
        | (((next_u8() as u16) << 2) & 0x3ff);
    b[0..2].copy_from_slice(&d_bits.to_le_bytes());
    b[2..4].copy_from_slice(&m_bits.to_le_bytes());
    for byte in &mut b[4..] {
        *byte = next_u8();
    }
    b
}

async fn rpc_call(http: &Client, rpc_url: &str, method: &str, params: Value) -> Result<Value> {
    let mut backoff_ms = 600u64;
    for attempt in 0..8 {
        let resp = http
            .post(rpc_url)
            .json(&json!({ "jsonrpc": "2.0", "id": 1, "method": method, "params": params }))
            .send()
            .await?;
        let status = resp.status();
        let text = resp.text().await?;
        if status.as_u16() == 429 || text.contains("\"code\":429") || text.contains("rate limit") {
            if attempt < 7 {
                tokio::time::sleep(Duration::from_millis(backoff_ms)).await;
                backoff_ms = (backoff_ms * 2).min(8_000);
                continue;
            }
            bail!("RPC {method} rate-limited after retries: {text}");
        }
        let val: Value = serde_json::from_str(&text)
            .with_context(|| format!("RPC {method} non-JSON ({status}): {text}"))?;
        if let Some(err) = val.get("error") {
            let err_str = err.to_string();
            if err_str.contains("429") && attempt < 7 {
                tokio::time::sleep(Duration::from_millis(backoff_ms)).await;
                backoff_ms = (backoff_ms * 2).min(8_000);
                continue;
            }
            bail!("RPC {method} error: {err}");
        }
        return Ok(val["result"].clone());
    }
    bail!("RPC {method} exhausted retries")
}

async fn latest_blockhash(http: &Client, rpc_url: &str) -> Result<Hash> {
    let r = rpc_call(
        http,
        rpc_url,
        "getLatestBlockhash",
        json!([{ "commitment": "confirmed" }]),
    )
    .await?;
    let bh = r["value"]["blockhash"]
        .as_str()
        .ok_or_else(|| anyhow!("missing blockhash"))?;
    Hash::from_str(bh).map_err(|e| anyhow!("invalid blockhash: {e}"))
}

async fn get_balance(http: &Client, rpc_url: &str, addr: &Address) -> Result<u64> {
    let r = rpc_call(
        http,
        rpc_url,
        "getBalance",
        json!([addr.to_string(), { "commitment": "confirmed" }]),
    )
    .await?;
    Ok(r["value"].as_u64().unwrap_or(0))
}

async fn get_account_data(http: &Client, rpc_url: &str, addr: &Address) -> Result<Option<Vec<u8>>> {
    let r = rpc_call(
        http,
        rpc_url,
        "getAccountInfo",
        json!([addr.to_string(), { "encoding": "base64", "commitment": "confirmed" }]),
    )
    .await?;
    let Some(val) = r["value"].as_object() else {
        return Ok(None);
    };
    let b64 = val["data"][0]
        .as_str()
        .ok_or_else(|| anyhow!("missing base64 data"))?;
    let raw = base64::engine::general_purpose::STANDARD.decode(b64)?;
    Ok(Some(raw))
}

async fn send_and_confirm(
    http: &Client,
    rpc_url: &str,
    payer: &Keypair,
    signers: &[&Keypair],
    ixs: &[Instruction],
    use_v1: bool,
    cu: u32,
) -> Result<(String, Option<u64>)> {
    let bh = latest_blockhash(http, rpc_url).await?;
    let wire = if use_v1 {
        let cfg = TransactionConfig::empty()
            .with_compute_unit_limit(cu)
            .with_loaded_accounts_data_size_limit(256_000);
        let msg = V1Message::try_compile_with_config(&payer.pubkey(), ixs, bh, cfg)?;
        let tx = VersionedTransaction::try_new(VersionedMessage::V1(msg), signers)?;
        wincode::serialize(&tx)?
    } else {
        let msg = LegacyMessage::new(ixs, Some(&payer.pubkey()));
        let mut tx = Transaction::new_unsigned(msg);
        tx.try_sign(signers, bh)?;
        wincode::serialize(&tx)?
    };

    let b64 = base64::engine::general_purpose::STANDARD.encode(&wire);
    let sig_val = rpc_call(
        http,
        rpc_url,
        "sendTransaction",
        json!([b64, {
            "encoding": "base64",
            "skipPreflight": false,
            "preflightCommitment": "confirmed",
            "maxRetries": 5
        }]),
    )
    .await
    .with_context(|| format!("sendTransaction (wire={}B, use_v1={use_v1})", wire.len()))?;
    let sig = sig_val
        .as_str()
        .ok_or_else(|| anyhow!("missing signature"))?
        .to_string();

    for _ in 0..45 {
        tokio::time::sleep(Duration::from_millis(1_100)).await;
        let st = rpc_call(
            http,
            rpc_url,
            "getSignatureStatuses",
            json!([[sig], { "searchTransactionHistory": true }]),
        )
        .await?;
        let item = &st["value"][0];
        if !item.is_null() {
            if let Some(err) = item.get("err").filter(|e| !e.is_null()) {
                bail!("tx {sig} failed on-chain: {err}");
            }
            let conf = item["confirmationStatus"].as_str().unwrap_or("");
            if conf == "confirmed" || conf == "finalized" {
                let tx_meta = rpc_call(
                    http,
                    rpc_url,
                    "getTransaction",
                    json!([sig, { "encoding": "json", "commitment": "confirmed", "maxSupportedTransactionVersion": 1 }]),
                )
                .await
                .ok();
                let cus = tx_meta
                    .as_ref()
                    .and_then(|v| v["meta"]["computeUnitsConsumed"].as_u64());
                return Ok((sig, cus));
            }
        }
    }
    bail!("tx {sig} confirmation timed out")
}

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        bail!("Usage: devnet_bisection_smoke <PROGRAM_ID> <DEPLOYER_KEYPAIR_JSON> [--recover <NODE_PUBKEY>]");
    }
    let pid = Address::from_str(&args[1])?;
    let payer = load_keypair(&args[2])?;
    let rpc_url = std::env::var("DEVNET_RPC").unwrap_or_else(|_| DEVNET_RPC.to_string());
    let http = Client::builder().timeout(Duration::from_secs(30)).build()?;

    if args.get(3).map(String::as_str) == Some("--recover") {
        let old_node = Address::from_str(args.get(4).ok_or_else(|| anyhow!("missing node pubkey"))?)?;
        let sid = *old_node.as_array();
        let before = get_balance(&http, &rpc_url, &payer.pubkey()).await?;
        let slash_ix = ix_timeout_slash(pid, payer.pubkey(), &sid, &sid, payer.pubkey());
        let close_ix = ix_close_dispute(pid, payer.pubkey(), &sid, payer.pubkey());
        let (sig, cu) = send_and_confirm(
            &http,
            &rpc_url,
            &payer,
            &[&payer],
            &[slash_ix, close_ix],
            false,
            150_000,
        )
        .await?;
        let after = get_balance(&http, &rpc_url, &payer.pubkey()).await?;
        println!(
            "[RECOVER] TimeoutSlash + CloseDispute tx: {sig} (CU={cu:?}, balance {:.6} -> {:.6} SOL, delta={:+} lamports)",
            before as f64 / 1e9,
            after as f64 / 1e9,
            after as i64 - before as i64
        );
        return Ok(());
    }

    let start_bal = get_balance(&http, &rpc_url, &payer.pubkey()).await?;
    println!("=== Dauntless ComputeCourt Devnet 20-Round (660K-Step) Smoke Test ===");
    println!("Program ID : {pid}");
    println!("Payer      : {} ({:.6} SOL)", payer.pubkey(), start_bal as f64 / 1e9);

    let node_kp = Keypair::new();
    println!("Test Node  : {}", node_kp.pubkey());

    // 1. RegisterNode (0.10 SOL bond)
    let bond = MIN_NODE_BOND_LAMPORTS;
    let reg_ix = ix_register_node(pid, payer.pubkey(), node_kp.pubkey(), bond);
    let (reg_sig, reg_cu) =
        send_and_confirm(&http, &rpc_url, &payer, &[&payer, &node_kp], &[reg_ix], false, 150_000)
            .await?;
    println!("[1/5] RegisterNode (0.10 SOL bond): {reg_sig} (CU={reg_cu:?})");

    // 2. Build 660,000-step (20-round) trace with 1-bit fault at step 421,337 + multi-turn KV anchor
    let total_steps: u64 = 660_000;
    let pivot_step: u64 = 421_337;
    assert_eq!(ceil_log2_u64(total_steps), 20);

    let blocks: Vec<[u8; Q4K_BLOCK_BYTES]> =
        (0..64u64).map(|i| deterministic_q4k_block(42_000 + i)).collect();
    let weights = WeightMerkleTree::build(blocks);

    let session_id = *node_kp.pubkey().as_array();
    let prompt_hash = [0x19u8; 32];
    let kv_checkpoint_root = [0xA1u8; 32];
    let prev_receipt_hash = [0xB2u8; 32];

    let oracle = SparseLargeTraceOracle::new(
        session_id,
        101,
        prompt_hash,
        kv_checkpoint_root,
        prev_receipt_hash,
        total_steps,
        16,
        24,
        pivot_step,
        &weights,
        Some(1u64),
    );

    let node_sk = kp_to_ed25519_sk(&node_kp);
    let corrupt_receipt = CommitmentReceipt::sign(
        &node_sk,
        session_id,
        101,
        prompt_hash,
        vec![1657],
        oracle.defender_final_root(),
        [0xAB; 32],
    );

    let open_ixs = ix_open_dispute_parameterized(
        pid,
        payer.pubkey(),
        &corrupt_receipt,
        bond,
        total_steps,
        weights.blocks.len() as u64,
        16,
        24,
        weights.root(),
        kv_checkpoint_root,
        prev_receipt_hash,
    );
    let (open_sig, open_cu) =
        send_and_confirm(&http, &rpc_url, &payer, &[&payer], &open_ixs, false, 250_000).await?;
    println!(
        "[2/5] OpenDispute (total_steps={total_steps}, max_rounds=20): {open_sig} (CU={open_cu:?})"
    );

    // 3. Execute all 20 interactive bisection rounds on live Devnet in 5 batched transactions (4 rounds/tx)!
    let mut lo: u64 = 0;
    let mut hi: u64 = total_steps;
    let mut rounds_done = 0u8;
    let mut bisect_sigs = Vec::new();
    while hi - lo > 1 {
        let mut batch_ixs = Vec::new();
        for _ in 0..4 {
            if hi - lo <= 1 {
                break;
            }
            let mid = lo + (hi - lo) / 2;
            let mid_hash = oracle.defender_hash_at(mid);
            let choose_right = oracle.honest_hash_at(mid) == mid_hash;
            batch_ixs.push(ix_bisect_defender(pid, node_kp.pubkey(), &session_id, mid_hash));
            batch_ixs.push(ix_bisect_challenger(pid, payer.pubkey(), &session_id, choose_right));
            if choose_right {
                lo = mid;
            } else {
                hi = mid;
            }
            rounds_done += 1;
        }
        let (sig, cu) = send_and_confirm(
            &http,
            &rpc_url,
            &payer,
            &[&payer, &node_kp],
            &batch_ixs,
            false,
            200_000,
        )
        .await?;
        println!("      Bisect batch ({rounds_done}/20 rounds): {sig} (CU={cu:?})");
        bisect_sigs.push(sig);
    }

    let (disp_pda, _) = find_dispute_pda(&pid, &session_id);
    let disp_raw = get_account_data(&http, &rpc_url, &disp_pda)
        .await?
        .ok_or_else(|| anyhow!("DisputeAccount missing after bisection"))?;
    let disp = DisputeAccount::from_bytes(&disp_raw)
        .map_err(|e| anyhow!("decode DisputeAccount: {e:?}"))?;
    assert_eq!(disp.status, DISPUTE_STATUS_READY_TO_RESOLVE);
    assert_eq!(disp.disputed_step, pivot_step);
    assert_eq!(disp.round, rounds_done);
    println!(
        "[3/5] Bisection converged in {rounds_done} rounds (<= max_rounds={}) -> isolated exact disputed_step={} (5 batched txs)",
        disp.max_rounds, disp.disputed_step
    );

    // 4. ResolveSingleTile using SIMD-0385 txv1 (4,096B wire limit)
    let witness = oracle.build_pivot_witness(&weights);
    let resolve_ix = ix_resolve_single_tile(
        pid,
        payer.pubkey(),
        &session_id,
        node_kp.pubkey().as_array(),
        payer.pubkey(),
        &witness,
    );
    println!(
        "      ResolveSingleTile payload = {} bytes (proof_depth={})",
        resolve_ix.data.len(),
        witness.proof_depth
    );
    let (resolve_sig, resolve_cu) =
        send_and_confirm(&http, &rpc_url, &payer, &[&payer], &[resolve_ix], true, 300_000).await?;
    println!(
        "[4/5] ResolveSingleTile (sBPFv3 Q4_K leaf verifier): {resolve_sig} (CU={resolve_cu:?})"
    );

    let disp_after_raw = get_account_data(&http, &rpc_url, &disp_pda).await?.unwrap();
    let disp_after = DisputeAccount::from_bytes(&disp_after_raw).unwrap();
    assert_eq!(disp_after.status, DISPUTE_STATUS_NODE_SLASHED);

    // 5. CloseDispute -> 100% temporary DisputeAccount rent refunded!
    let rent_before_close = get_balance(&http, &rpc_url, &disp_pda).await?;
    let payer_before_close = get_balance(&http, &rpc_url, &payer.pubkey()).await?;
    let close_ix = ix_close_dispute(pid, payer.pubkey(), &session_id, payer.pubkey());
    let (close_sig, close_cu) =
        send_and_confirm(&http, &rpc_url, &payer, &[&payer], &[close_ix], false, 100_000).await?;
    let rent_after_close = get_balance(&http, &rpc_url, &disp_pda).await?;
    let payer_after_close = get_balance(&http, &rpc_url, &payer.pubkey()).await?;
    assert_eq!(rent_after_close, 0);
    println!(
        "[5/5] CloseDispute rent refund: {close_sig} (CU={close_cu:?}, refunded={} lamports, payer_delta={:+})",
        rent_before_close,
        payer_after_close as i64 - payer_before_close as i64
    );

    println!("=== DEVNET 20-ROUND SMOKE TEST PASSED 100% ===");
    Ok(())
}
