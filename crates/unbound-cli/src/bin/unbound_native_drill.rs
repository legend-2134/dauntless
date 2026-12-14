use anyhow::{anyhow, bail, Context, Result};
use base64::Engine;
use clap::Parser;
use ed25519_dalek::{Signer as DalekSigner, SigningKey};
use solana_address::Address;
use solana_hash::Hash;
use solana_instruction::{AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::{
    v1::{Message as V1Message, TransactionConfig},
    VersionedMessage,
};
use solana_signer::Signer;
use solana_transaction::versioned::VersionedTransaction;
use std::fs;
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Duration;
use unbound_blaster::{load_keypair_file, RpcTransport, TxTransport};
use unbound_common::onchain::{
    decode_reflex_logits, eval_reflex_bitnet, OracleFulfillMessage, CANONICAL_BURN_VAULT,
    ENCLAVE_SEED_PREFIX, HW_TYPE_DETERMINISTIC_OPTIMISTIC, IX_ORACLE_FULFILL_INFERENCE,
    IX_ORACLE_REGISTER_ENCLAVE, IX_ORACLE_REQUEST_INFERENCE, IX_REFLEX_FREEZE,
    IX_REFLEX_INFER_SYNC, IX_REFLEX_INIT, IX_REFLEX_WRITE_CHUNK, ORACLE_AUTH_SEED_PREFIX,
    REFLEX_INFER_DEFAULT_CU_LIMIT, REFLEX_IN_DIM, REFLEX_SEED_PREFIX, REFLEX_WEIGHTS_BLOB_SIZE,
    REQUEST_SEED_PREFIX,
};
use unbound_common::{sha256_bytes, TXV1_MAX_SIZE, TXV1_PREFIX_BYTE};

/// Native Solana Ed25519 signature verification precompile ID (`Ed25519SigVerify111111111111111111111111111`).
const ED25519_PROGRAM_ID_STR: &str = "Ed25519SigVerify111111111111111111111111111";
/// Native Solana Instructions sysvar ID (`Sysvar1nstructions1111111111111111111111111`).
const SYSVAR_INSTRUCTIONS_ID_STR: &str = "Sysvar1nstructions1111111111111111111111111";

#[derive(Parser)]
#[command(
    name = "unbound-native-drill",
    about = "End-to-end live RPC txv1 drill for Reflex sBPFv3 BitNet + Oracle Ed25519 FulfillInference"
)]
struct Args {
    #[arg(long)]
    rpc: String,
    #[arg(long)]
    payer_keypair: PathBuf,
    #[arg(long)]
    manifest_program_id: String,
    #[arg(long)]
    manifest_pda: String,
    #[arg(long)]
    reflex_program_id: String,
    #[arg(long)]
    oracle_program_id: String,
    #[arg(long)]
    weights_file: PathBuf,
    #[arg(long, default_value_t = 1)]
    model_id: u16,
    #[arg(long, default_value_t = REFLEX_INFER_DEFAULT_CU_LIMIT)]
    reflex_cu_limit: u32,
}

fn compile_txv1(
    payer: &Keypair,
    signers: &[&Keypair],
    ixs: &[Instruction],
    bh: Hash,
    cu_limit: u32,
    loaded_data_limit: u32,
) -> Result<Vec<u8>> {
    let cfg = TransactionConfig::empty()
        .with_compute_unit_limit(cu_limit)
        .with_loaded_accounts_data_size_limit(loaded_data_limit);
    let msg = V1Message::try_compile_with_config(&payer.pubkey(), ixs, bh, cfg)?;
    let tx = VersionedTransaction::try_new(VersionedMessage::V1(msg), signers)?;
    let wire = wincode::serialize(&tx)?;
    if wire.first().copied() != Some(TXV1_PREFIX_BYTE) || wire.len() > TXV1_MAX_SIZE {
        bail!(
            "invalid txv1 wire (prefix=0x{:02x}, len={})",
            wire.first().copied().unwrap_or(0),
            wire.len()
        );
    }
    Ok(wire)
}

fn system_transfer_ix(from: &Address, to: &Address, lamports: u64) -> Instruction {
    let mut data = Vec::with_capacity(12);
    data.extend_from_slice(&2u32.to_le_bytes()); // SystemInstruction::Transfer
    data.extend_from_slice(&lamports.to_le_bytes());
    Instruction {
        program_id: Address::new_from_array([0u8; 32]),
        accounts: vec![
            AccountMeta::new(*from, true),
            AccountMeta::new(*to, false),
        ],
        data,
    }
}

fn build_ed25519_precompile_ix(
    pubkey: &[u8; 32],
    signature: &[u8; 64],
    message: &[u8],
) -> Instruction {
    let pk_off: u16 = 16;
    let sig_off: u16 = 16 + 32;
    let msg_off: u16 = 16 + 32 + 64;
    let msg_size: u16 = message.len() as u16;

    let mut data = Vec::with_capacity(112 + message.len());
    data.push(1u8);
    data.push(0u8);
    data.extend_from_slice(&sig_off.to_le_bytes());
    data.extend_from_slice(&u16::MAX.to_le_bytes());
    data.extend_from_slice(&pk_off.to_le_bytes());
    data.extend_from_slice(&u16::MAX.to_le_bytes());
    data.extend_from_slice(&msg_off.to_le_bytes());
    data.extend_from_slice(&msg_size.to_le_bytes());
    data.extend_from_slice(&u16::MAX.to_le_bytes());
    data.extend_from_slice(pubkey);
    data.extend_from_slice(signature);
    data.extend_from_slice(message);

    Instruction {
        program_id: Address::from_str(ED25519_PROGRAM_ID_STR).expect("valid ed25519 id"),
        accounts: vec![],
        data,
    }
}

async fn rpc_call(
    client: &reqwest::Client,
    rpc: &str,
    method: &str,
    params: serde_json::Value,
) -> Result<serde_json::Value> {
    let body = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": method,
        "params": params,
    });
    let resp: serde_json::Value = client
        .post(rpc)
        .json(&body)
        .send()
        .await?
        .json()
        .await?;
    if let Some(err) = resp.get("error") {
        bail!("RPC {} error: {}", method, err);
    }
    Ok(resp["result"].clone())
}

async fn send_and_confirm(
    client: &reqwest::Client,
    rpc: &str,
    transport: &RpcTransport,
    wire: &[u8],
    label: &str,
) -> Result<String> {
    let sig = transport
        .send_txv1_wire(wire)
        .await
        .with_context(|| format!("send_txv1_wire failed for {label}"))?;
    let sig_str = sig.to_string();
    for _ in 0..80 {
        let res = rpc_call(
            client,
            rpc,
            "getSignatureStatuses",
            serde_json::json!([[sig_str], {"searchTransactionHistory": true}]),
        )
        .await?;
        let st = &res["value"][0];
        if !st.is_null() {
            if !st["err"].is_null() {
                bail!("tx {label} ({sig_str}) failed on-chain: {}", st["err"]);
            }
            let conf = st["confirmationStatus"].as_str().unwrap_or("");
            if conf == "confirmed" || conf == "finalized" {
                return Ok(sig_str);
            }
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    bail!("timed out waiting for confirmation of {label} ({sig_str})")
}

async fn fetch_tx_v1(
    client: &reqwest::Client,
    rpc: &str,
    sig: &str,
) -> Result<serde_json::Value> {
    for _ in 0..40 {
        let res = rpc_call(
            client,
            rpc,
            "getTransaction",
            serde_json::json!([
                sig,
                {
                    "encoding": "base64",
                    "commitment": "confirmed",
                    "maxSupportedTransactionVersion": 1
                }
            ]),
        )
        .await?;
        if !res.is_null() {
            return Ok(res);
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    bail!("getTransaction returned null for {sig}")
}

async fn get_balance(client: &reqwest::Client, rpc: &str, pubkey: &Address) -> Result<u64> {
    let res = rpc_call(
        client,
        rpc,
        "getBalance",
        serde_json::json!([pubkey.to_string(), {"commitment": "confirmed"}]),
    )
    .await?;
    res["value"]
        .as_u64()
        .ok_or_else(|| anyhow!("missing balance value"))
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let payer = load_keypair_file(&args.payer_keypair)?;
    let manifest_prog = Address::from_str(&args.manifest_program_id)?;
    let manifest_pda = Address::from_str(&args.manifest_pda)?;
    let reflex_prog = Address::from_str(&args.reflex_program_id)?;
    let oracle_prog = Address::from_str(&args.oracle_program_id)?;
    let system_prog = Address::new_from_array([0u8; 32]);
    let sysvar_ixs = Address::from_str(SYSVAR_INSTRUCTIONS_ID_STR)?;

    let weights_blob = fs::read(&args.weights_file)?;
    if weights_blob.len() != REFLEX_WEIGHTS_BLOB_SIZE {
        bail!(
            "weights file must be {} bytes, got {}",
            REFLEX_WEIGHTS_BLOB_SIZE,
            weights_blob.len()
        );
    }

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(20))
        .build()?;
    let transport = RpcTransport::new(args.rpc.clone(), None);

    // =========================================================================
    // PART 1: Reflex sBPFv3 BitNet Upload (18 txv1 chunks) + Freeze + InferSync
    // =========================================================================
    let (reflex_pda, reflex_bump) = Address::find_program_address(
        &[REFLEX_SEED_PREFIX, &args.model_id.to_le_bytes()],
        &reflex_prog,
    );
    let distill_sha = sha256_bytes(&weights_blob);
    let mut init_data = Vec::with_capacity(76);
    init_data.push(IX_REFLEX_INIT);
    init_data.extend_from_slice(&args.model_id.to_le_bytes());
    init_data.push(reflex_bump);
    init_data.extend_from_slice(&distill_sha);
    init_data.extend_from_slice(manifest_prog.as_ref());
    init_data.extend_from_slice(&0u64.to_le_bytes()); // toll_lamports = 0

    let init_ix = Instruction {
        program_id: reflex_prog,
        accounts: vec![
            AccountMeta::new(payer.pubkey(), true),
            AccountMeta::new(reflex_pda, false),
            AccountMeta::new_readonly(manifest_pda, false),
            AccountMeta::new_readonly(system_prog, false),
        ],
        data: init_data,
    };
    let bh = transport.get_latest_blockhash().await?;
    let wire_init = compile_txv1(&payer, &[&payer], &[init_ix], bh, 60_000, 256_000)?;
    send_and_confirm(&client, &args.rpc, &transport, &wire_init, "InitReflexPda").await?;

    let chunk_size = 3_872usize;
    let mut offset = 0usize;
    let mut chunk_txs = 0usize;
    while offset < weights_blob.len() {
        let end = (offset + chunk_size).min(weights_blob.len());
        let slice = &weights_blob[offset..end];
        let mut ix_data = Vec::with_capacity(5 + slice.len());
        ix_data.push(IX_REFLEX_WRITE_CHUNK);
        ix_data.extend_from_slice(&(offset as u32).to_le_bytes());
        ix_data.extend_from_slice(slice);

        let ix = Instruction {
            program_id: reflex_prog,
            accounts: vec![
                AccountMeta::new_readonly(payer.pubkey(), true),
                AccountMeta::new(reflex_pda, false),
            ],
            data: ix_data,
        };
        let bh = transport.get_latest_blockhash().await?;
        let wire = compile_txv1(&payer, &[&payer], &[ix], bh, 60_000, 256_000)?;
        send_and_confirm(
            &client,
            &args.rpc,
            &transport,
            &wire,
            &format!("WriteReflexChunk[{chunk_txs}]"),
        )
        .await?;
        offset = end;
        chunk_txs += 1;
    }

    let freeze_ix = Instruction {
        program_id: reflex_prog,
        accounts: vec![
            AccountMeta::new_readonly(payer.pubkey(), true),
            AccountMeta::new(reflex_pda, false),
        ],
        data: vec![IX_REFLEX_FREEZE],
    };
    let bh = transport.get_latest_blockhash().await?;
    let wire_freeze = compile_txv1(&payer, &[&payer], &[freeze_ix], bh, 30_000, 256_000)?;
    send_and_confirm(&client, &args.rpc, &transport, &wire_freeze, "FreezeReflexPda").await?;

    // Build deterministic 256-feature i8 vector and verify on-chain returnData == local eval_reflex_bitnet
    let mut features = [0i8; REFLEX_IN_DIM];
    for (i, f) in features.iter_mut().enumerate() {
        *f = (((i as i32 * 41 + 19) % 240) - 120) as i8;
    }
    let expected_logits = eval_reflex_bitnet(&weights_blob, &features)
        .map_err(|e| anyhow!("local eval_reflex_bitnet failed: {e:?}"))?;

    let mut infer_data = Vec::with_capacity(1 + REFLEX_IN_DIM);
    infer_data.push(IX_REFLEX_INFER_SYNC);
    for &f in &features {
        infer_data.push(f as u8);
    }
    let infer_ix = Instruction {
        program_id: reflex_prog,
        accounts: vec![AccountMeta::new_readonly(reflex_pda, false)],
        data: infer_data,
    };
    let bh = transport.get_latest_blockhash().await?;
    let wire_infer = compile_txv1(
        &payer,
        &[&payer],
        &[infer_ix],
        bh,
        args.reflex_cu_limit,
        256_000,
    )?;
    let infer_sig =
        send_and_confirm(&client, &args.rpc, &transport, &wire_infer, "InferSync").await?;
    let infer_tx = fetch_tx_v1(&client, &args.rpc, &infer_sig).await?;
    let infer_cus = infer_tx["meta"]["computeUnitsConsumed"]
        .as_u64()
        .unwrap_or(0);
    let ret_b64 = infer_tx["meta"]["returnData"]["data"][0]
        .as_str()
        .ok_or_else(|| anyhow!("InferSync tx missing meta.returnData"))?;
    let ret_bytes = base64::engine::general_purpose::STANDARD.decode(ret_b64)?;
    let onchain_logits = decode_reflex_logits(&ret_bytes)
        .map_err(|e| anyhow!("failed to decode 32B reflex returnData: {e:?}"))?;
    if onchain_logits != expected_logits {
        bail!(
            "Reflex on-chain logits {:?} != local reference {:?}",
            onchain_logits,
            expected_logits
        );
    }

    // =========================================================================
    // PART 2: Oracle RegisterEnclave + RequestInference + 2-ix Ed25519 Fulfill
    // =========================================================================
    let enclave_kp = Keypair::new();
    let refund_to = Keypair::new();
    let burn_vault = Address::new_from_array(CANONICAL_BURN_VAULT);

    // Seed refund_to (and canonical burn_vault on fresh localnet) with 1,000,000 lamports
    let bh = transport.get_latest_blockhash().await?;
    let seed_wire = compile_txv1(
        &payer,
        &[&payer],
        &[
            system_transfer_ix(&payer.pubkey(), &burn_vault, 1_000_000),
            system_transfer_ix(&payer.pubkey(), &refund_to.pubkey(), 1_000_000),
        ],
        bh,
        20_000,
        32_768,
    )?;
    send_and_confirm(&client, &args.rpc, &transport, &seed_wire, "SeedOracleAccounts").await?;

    // 2a. RegisterEnclave (requires authorized registrar == CANONICAL_PROTOCOL_AUTHORITY)
    let (enclave_pda, enclave_bump) = Address::find_program_address(
        &[ENCLAVE_SEED_PREFIX, enclave_kp.pubkey().as_ref()],
        &oracle_prog,
    );
    let mut reg_data = Vec::with_capacity(59);
    reg_data.push(IX_ORACLE_REGISTER_ENCLAVE);
    reg_data.push(enclave_bump);
    reg_data.push(HW_TYPE_DETERMINISTIC_OPTIMISTIC);
    reg_data.extend_from_slice(&500u64.to_le_bytes());
    reg_data.extend_from_slice(manifest_prog.as_ref());
    reg_data.extend_from_slice(&[0xEEu8; 16]);

    let reg_ix = Instruction {
        program_id: oracle_prog,
        accounts: vec![
            AccountMeta::new_readonly(payer.pubkey(), true), // authorized registrar
            AccountMeta::new(payer.pubkey(), true),          // payout_authority
            AccountMeta::new_readonly(enclave_kp.pubkey(), true),
            AccountMeta::new(enclave_pda, false),
            AccountMeta::new_readonly(manifest_pda, false),
            AccountMeta::new_readonly(system_prog, false),
        ],
        data: reg_data,
    };
    let bh = transport.get_latest_blockhash().await?;
    let wire_reg = compile_txv1(
        &payer,
        &[&payer, &enclave_kp],
        &[reg_ix],
        bh,
        50_000,
        65_536,
    )?;
    send_and_confirm(&client, &args.rpc, &transport, &wire_reg, "RegisterEnclave").await?;

    // 2b. RequestInference (4,000,000 lamports fee + rent)
    let nonce: u64 = 42;
    let fee_lamports: u64 = 4_000_000;
    let seed: u64 = 1337;
    let prompt = b"Offline local-validator drill: verify Token-2022 mint and freeze authority.";
    let (req_pda, req_bump) = Address::find_program_address(
        &[
            REQUEST_SEED_PREFIX,
            payer.pubkey().as_ref(),
            &nonce.to_le_bytes(),
        ],
        &oracle_prog,
    );
    let mut req_data = Vec::with_capacity(78 + prompt.len());
    req_data.push(IX_ORACLE_REQUEST_INFERENCE);
    req_data.extend_from_slice(&nonce.to_le_bytes());
    req_data.extend_from_slice(&fee_lamports.to_le_bytes());
    req_data.extend_from_slice(&150u64.to_le_bytes());
    req_data.extend_from_slice(&seed.to_le_bytes());
    req_data.extend_from_slice(&512u16.to_le_bytes());
    req_data.push(req_bump);
    req_data.extend_from_slice(&[0u8; 32]); // no external callback program in drill
    req_data.extend_from_slice(&[0u8; 8]);
    req_data.extend_from_slice(&(prompt.len() as u16).to_le_bytes());
    req_data.extend_from_slice(prompt);

    let req_ix = Instruction {
        program_id: oracle_prog,
        accounts: vec![
            AccountMeta::new(payer.pubkey(), true),
            AccountMeta::new_readonly(refund_to.pubkey(), false),
            AccountMeta::new(req_pda, false),
            AccountMeta::new_readonly(system_prog, false),
            AccountMeta::new_readonly(enclave_pda, false),
        ],
        data: req_data,
    };
    let bh = transport.get_latest_blockhash().await?;
    let wire_req = compile_txv1(&payer, &[&payer], &[req_ix], bh, 60_000, 65_536)?;
    send_and_confirm(&client, &args.rpc, &transport, &wire_req, "RequestInference").await?;

    let req_escrow_total = get_balance(&client, &args.rpc, &req_pda).await?;
    let expected_rent_refund = req_escrow_total
        .checked_sub(fee_lamports)
        .ok_or_else(|| anyhow!("req_pda balance {} < fee {}", req_escrow_total, fee_lamports))?;
    let burn_before = get_balance(&client, &args.rpc, &burn_vault).await?;
    let refund_before = get_balance(&client, &args.rpc, &refund_to.pubkey()).await?;

    // 2c. 2-Instruction txv1: Ed25519SigVerify + FulfillInference (1,600B output)
    let output_bytes: Vec<u8> = (0..1_600)
        .map(|i| b"DRILL-AUDIT-PASS:NO-FREEZE-AUTHORITY-DETECTED|"[i % 46])
        .collect();
    let thinking_sha = sha256_bytes(b"");
    let output_sha = sha256_bytes(&output_bytes);
    let prompt_sha = sha256_bytes(prompt);

    let fulfill_msg = OracleFulfillMessage {
        request_pda: *req_pda.as_array(),
        manifest_pda: *manifest_pda.as_array(),
        prompt_sha256: prompt_sha,
        thinking_sha256: thinking_sha,
        output_sha256: output_sha,
        seed,
    }
    .encode();

    let enclave_sk = SigningKey::from_bytes(enclave_kp.secret_bytes());
    let enclave_pk: [u8; 32] = enclave_sk.verifying_key().to_bytes();
    let sig_bytes: [u8; 64] = enclave_sk.sign(&fulfill_msg).to_bytes();

    let (oracle_auth_pda, oracle_auth_bump) =
        Address::find_program_address(&[ORACLE_AUTH_SEED_PREFIX], &oracle_prog);

    let mut fulfill_data = Vec::with_capacity(36 + output_bytes.len());
    fulfill_data.push(IX_ORACLE_FULFILL_INFERENCE);
    fulfill_data.push(oracle_auth_bump);
    fulfill_data.extend_from_slice(&thinking_sha);
    fulfill_data.extend_from_slice(&(output_bytes.len() as u16).to_le_bytes());
    fulfill_data.extend_from_slice(&output_bytes);

    let ed_ix = build_ed25519_precompile_ix(&enclave_pk, &sig_bytes, &fulfill_msg);
    let fulfill_ix = Instruction {
        program_id: oracle_prog,
        accounts: vec![
            AccountMeta::new_readonly(enclave_pda, false),
            AccountMeta::new(req_pda, false),
            AccountMeta::new(burn_vault, false),
            AccountMeta::new(payer.pubkey(), false),
            AccountMeta::new(refund_to.pubkey(), false),
            AccountMeta::new_readonly(sysvar_ixs, false),
            AccountMeta::new_readonly(oracle_auth_pda, false),
        ],
        data: fulfill_data,
    };

    let bh = transport.get_latest_blockhash().await?;
    let wire_fulfill = compile_txv1(
        &payer,
        &[&payer],
        &[ed_ix, fulfill_ix],
        bh,
        120_000,
        65_536,
    )?;
    let fulfill_sig = send_and_confirm(
        &client,
        &args.rpc,
        &transport,
        &wire_fulfill,
        "FulfillInference",
    )
    .await?;
    let fulfill_tx = fetch_tx_v1(&client, &args.rpc, &fulfill_sig).await?;
    let fulfill_cus = fulfill_tx["meta"]["computeUnitsConsumed"]
        .as_u64()
        .unwrap_or(0);

    // Note: CANONICAL_BURN_VAULT (`1nc1nerator11111111111111111111111111111111`) is Solana's native
    // incinerator, which destroys credited lamports at slot end. Verify exact credit from tx meta!
    let parsed_tx: VersionedTransaction = wincode::deserialize(&wire_fulfill)?;
    let burn_idx = match &parsed_tx.message {
        VersionedMessage::V1(m) => m
            .account_keys
            .iter()
            .position(|k| *k == burn_vault)
            .ok_or_else(|| anyhow!("burn_vault missing from fulfill tx keys"))?,
        _ => bail!("expected txv1 message"),
    };
    let pre_burn = fulfill_tx["meta"]["preBalances"][burn_idx]
        .as_u64()
        .ok_or_else(|| anyhow!("missing preBalances[{burn_idx}]"))?;
    let post_burn = fulfill_tx["meta"]["postBalances"][burn_idx]
        .as_u64()
        .ok_or_else(|| anyhow!("missing postBalances[{burn_idx}]"))?;
    let burn_credit = post_burn.saturating_sub(pre_burn);
    let _ = burn_before;

    let refund_after = get_balance(&client, &args.rpc, &refund_to.pubkey()).await?;
    let req_after = get_balance(&client, &args.rpc, &req_pda).await?;

    if burn_credit != fee_lamports / 2 {
        bail!(
            "BurnVault split mismatch: got {}, expected {}",
            burn_credit,
            fee_lamports / 2
        );
    }
    if refund_after - refund_before != expected_rent_refund {
        bail!(
            "Rent refund mismatch: got {}, expected {}",
            refund_after - refund_before,
            expected_rent_refund
        );
    }
    if req_after != 0 {
        bail!("PromptRequestPDA was not closed (remaining {} lamports)", req_after);
    }

    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "status": "verified",
            "reflex": {
                "reflex_pda": reflex_pda.to_string(),
                "upload_txv1_chunks": chunk_txs,
                "infer_sync_sig": infer_sig,
                "infer_sync_cus": infer_cus,
                "onchain_logits": onchain_logits,
                "local_parity_match": true
            },
            "oracle": {
                "enclave_pda": enclave_pda.to_string(),
                "request_pda": req_pda.to_string(),
                "fulfill_sig": fulfill_sig,
                "fulfill_wire_bytes": wire_fulfill.len(),
                "fulfill_cus": fulfill_cus,
                "burn_vault_credit": burn_credit,
                "rent_refunded": refund_after - refund_before,
                "request_pda_closed": true
            }
        }))?
    );

    Ok(())
}
