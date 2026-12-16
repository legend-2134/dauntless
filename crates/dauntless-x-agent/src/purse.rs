use crate::intel::{
    validate_allowed_https_url, OnChainAuditVerdict, WalletBalanceSnapshot, WorldIntelCache,
    WorldIntelSnapshot, DAUNTLESS_MINT, SOL_MINT, USDC_MINT,
};
use crate::oauth::unix_now_secs;
use anyhow::{anyhow, bail, ensure, Context, Result};
use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use solana_address::Address;
use solana_hash::Hash;
use solana_instruction::{AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::{Message, VersionedMessage};
use solana_signer::Signer;
use solana_transaction::versioned::VersionedTransaction;
use std::collections::HashSet;
use std::fs::OpenOptions;
use std::io::Write;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::Path;
use std::str::FromStr;
use tracing::{info, warn};
use unbound_common::InferenceReceipt;

pub const SYSTEM_PROGRAM_ID: &str = "11111111111111111111111111111111";
pub const SPL_TOKEN_PROGRAM_ID: &str = "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA";
pub const SPL_TOKEN_2022_PROGRAM_ID: &str = "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb";
pub const ASSOCIATED_TOKEN_PROGRAM_ID: &str = "ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL";
pub const COMPUTE_BUDGET_PROGRAM_ID: &str = "ComputeBudget111111111111111111111111111111";
pub const JUPITER_V6_PROGRAM_ID: &str = "JUP6LkbZbjS1jKKwapdHNy74zcZ3tLUZoi5QNyVTaV4";
pub const DAUNTLESS_MANIFEST_PROGRAM_ID: &str = "AuCnWStCdZpsorn7jXUTZAE1tYqdyevzKdbHSGfJXBNe";

/// Hard-enforced circuit breakers for Lucy's $100 Sovereign Purse.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PursePolicy {
    pub max_single_trade_usd: f64,
    pub max_slippage_bps: u16,
    pub max_trades_per_24h: u32,
    pub min_gas_reserve_sol: f64,
    pub min_external_liquidity_usd: f64,
    pub min_external_pair_age_hours: f64,
}

impl Default for PursePolicy {
    fn default() -> Self {
        Self {
            max_single_trade_usd: 20.00,
            max_slippage_bps: 150,
            max_trades_per_24h: 4,
            min_gas_reserve_sol: 0.08,
            min_external_liquidity_usd: 100_000.0,
            min_external_pair_age_hours: 24.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WalletMode {
    DryRun,
    Live,
}

/// Call origin tag enforcing the Mention Airgap in Rust.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PurseCallOrigin {
    AutonomousTimer,
    ManualCli,
    /// Public X mentions are HARD-BLOCKED from ever invoking `purse.rs`.
    PublicMention,
}

/// The ONLY 4 autonomous purse actions Lucy can ever propose.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "SCREAMING_SNAKE_CASE")]
pub enum PurseAction {
    Hold {
        rationale: String,
    },
    JupiterSwap {
        input_mint: String,
        output_mint: String,
        output_symbol: String,
        amount_usd: f64,
        slippage_bps: u16,
        rationale: String,
    },
    BuyAndBurnDauntless {
        amount_usd: f64,
        slippage_bps: u16,
        rationale: String,
    },
    InscribeTxv1Diary {
        diary_note: String,
        rationale: String,
    },
}

impl PurseAction {
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Hold { .. } => "HOLD",
            Self::JupiterSwap { .. } => "JUPITER_SWAP",
            Self::BuyAndBurnDauntless { .. } => "BUY_AND_BURN_DAUNTLESS",
            Self::InscribeTxv1Diary { .. } => "INSCRIBE_TXV1_DIARY",
        }
    }

    pub fn rationale(&self) -> &str {
        match self {
            Self::Hold { rationale }
            | Self::JupiterSwap { rationale, .. }
            | Self::BuyAndBurnDauntless { rationale, .. }
            | Self::InscribeTxv1Diary { rationale, .. } => rationale,
        }
    }
}

/// Allowed transaction capability profile inspected against every compiled Solana `VersionedMessage`
/// immediately before signing.
#[derive(Clone, Debug)]
pub enum TxSandboxKind {
    JupiterSwap {
        output_mint: Address,
    },
    BurnDauntless,
    InscribeTxv1Diary,
}

/// Loads `/home/qwen/.dauntless-keys/lucy-wallet.json` (generating a `chmod 600` keypair if absent).
/// NEVER prints or logs secret bytes.
pub fn load_or_create_lucy_keypair(path: &Path) -> Result<Keypair> {
    if path.exists() {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read Lucy wallet keypair {}", path.display()))?;
        let bytes: Vec<u8> = serde_json::from_str(&raw)
            .with_context(|| format!("invalid Solana keypair JSON in {}", path.display()))?;
        let kp = Keypair::try_from(bytes.as_slice())
            .map_err(|e| anyhow!("invalid 64-byte Solana keypair in {}: {e}", path.display()))?;
        return Ok(kp);
    }

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let kp = Keypair::new();
    let bytes: Vec<u8> = kp.to_bytes().to_vec();
    let json_bytes = serde_json::to_vec(&bytes)?;
    let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
    {
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp)?;
        f.write_all(&json_bytes)?;
        f.sync_all()?;
    }
    std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600))?;
    std::fs::rename(&tmp, path)?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    Ok(kp)
}

/// Returns ONLY Lucy's public Base58 wallet address (`LUCY_WALLET_PUBKEY`).
pub fn load_lucy_pubkey_b58(path: &Path) -> Result<String> {
    let kp = load_or_create_lucy_keypair(path)?;
    Ok(kp.pubkey().to_string())
}

/// Canonical Solana Associated Token Account derivation (`PDA([owner, token_program, mint], ATA_PROGRAM)`).
pub fn derive_associated_token_address(owner: &Address, mint: &Address) -> Address {
    let token_prog = Address::from_str(SPL_TOKEN_PROGRAM_ID).unwrap();
    let ata_prog = Address::from_str(ASSOCIATED_TOKEN_PROGRAM_ID).unwrap();
    let (ata, _bump) = Address::find_program_address(
        &[owner.as_ref(), token_prog.as_ref(), mint.as_ref()],
        &ata_prog,
    );
    ata
}

/// Core/blue-chip mints exempt from the external-token $100k liquidity / 24h age rug filter.
pub fn is_core_purse_mint(mint: &str) -> bool {
    matches!(mint, SOL_MINT | USDC_MINT | DAUNTLESS_MINT)
}

/// Hard-enforced Rust capability policy validator.
/// Runs BEFORE building or signing any transaction and is immune to LLM prompt injection.
#[allow(clippy::too_many_arguments)]
pub fn validate_purse_action_policy(
    origin: PurseCallOrigin,
    action: &PurseAction,
    wallet: &WalletBalanceSnapshot,
    sol_price_usd: f64,
    trades_last_24h: u32,
    policy: &PursePolicy,
    external_token_audit: Option<&OnChainAuditVerdict>,
) -> Result<()> {
    // 1. MENTION AIRGAP: Public X mentions can NEVER invoke purse.rs
    if origin == PurseCallOrigin::PublicMention {
        bail!("MENTION_AIRGAP_VIOLATION: public X mentions can never invoke purse.rs");
    }

    match action {
        PurseAction::Hold { .. } => Ok(()),
        PurseAction::InscribeTxv1Diary { diary_note, .. } => {
            ensure!(
                !diary_note.trim().is_empty() && diary_note.len() <= 512,
                "diary_note must be 1..=512 bytes"
            );
            ensure!(
                wallet.sol_balance >= policy.min_gas_reserve_sol + 0.0001,
                "min_gas_reserve_sol violated: balance {:.4} SOL < {:.4} SOL reserve",
                wallet.sol_balance,
                policy.min_gas_reserve_sol
            );
            Ok(())
        }
        PurseAction::BuyAndBurnDauntless {
            amount_usd,
            slippage_bps,
            ..
        } => {
            check_trade_circuit_breakers(
                *amount_usd,
                *slippage_bps,
                trades_last_24h,
                wallet,
                sol_price_usd,
                SOL_MINT,
                policy,
            )?;
            Ok(())
        }
        PurseAction::JupiterSwap {
            input_mint,
            output_mint,
            amount_usd,
            slippage_bps,
            ..
        } => {
            ensure!(input_mint != output_mint, "input_mint and output_mint must differ");
            Address::from_str(input_mint).map_err(|_| anyhow!("invalid Base58 input_mint"))?;
            Address::from_str(output_mint).map_err(|_| anyhow!("invalid Base58 output_mint"))?;

            check_trade_circuit_breakers(
                *amount_usd,
                *slippage_bps,
                trades_last_24h,
                wallet,
                sol_price_usd,
                input_mint,
                policy,
            )?;

            // For ANY token purchase outside SOL / USDC / $DAUNTLESS: enforce strict on-chain rug gates
            if !is_core_purse_mint(output_mint) {
                let audit = external_token_audit.ok_or_else(|| {
                    anyhow!("external token purchase requires verified on-chain rug audit")
                })?;
                ensure!(
                    audit.inspected_address == *output_mint,
                    "audit address mismatch for output_mint"
                );
                ensure!(
                    !audit.freeze_authority_present,
                    "POLICY_BLOCK: external token has active freeze_authority (honeypot risk)"
                );
                ensure!(
                    !audit.has_token2022_danger_ext,
                    "POLICY_BLOCK: external token has Token-2022 permanentDelegate/transferHook"
                );
                ensure!(
                    audit.liquidity_usd >= policy.min_external_liquidity_usd,
                    "POLICY_BLOCK: external token liquidity ${:.0} < ${:.0} minimum",
                    audit.liquidity_usd,
                    policy.min_external_liquidity_usd
                );
                ensure!(
                    audit.pair_age_hours >= policy.min_external_pair_age_hours,
                    "POLICY_BLOCK: external token pair age {:.1}h < {:.1}h minimum",
                    audit.pair_age_hours,
                    policy.min_external_pair_age_hours
                );
                ensure!(
                    audit.reflex.clean,
                    "POLICY_BLOCK: eval_reflex_bitnet flagged external token (safe={}, rug={}, honeypot={}, lp_pull={})",
                    audit.reflex.safe_score,
                    audit.reflex.rug_risk,
                    audit.reflex.honeypot_risk,
                    audit.reflex.lp_pull_risk
                );
            }
            Ok(())
        }
    }
}

fn check_trade_circuit_breakers(
    amount_usd: f64,
    slippage_bps: u16,
    trades_last_24h: u32,
    wallet: &WalletBalanceSnapshot,
    sol_price_usd: f64,
    input_mint: &str,
    policy: &PursePolicy,
) -> Result<()> {
    ensure!(
        amount_usd.is_finite() && amount_usd > 0.0 && amount_usd <= policy.max_single_trade_usd,
        "POLICY_BLOCK: trade size ${amount_usd:.2} exceeds max_single_trade_usd (${:.2})",
        policy.max_single_trade_usd
    );
    ensure!(
        slippage_bps <= policy.max_slippage_bps,
        "POLICY_BLOCK: slippage {slippage_bps} bps exceeds max_slippage_bps ({})",
        policy.max_slippage_bps
    );
    ensure!(
        trades_last_24h < policy.max_trades_per_24h,
        "POLICY_BLOCK: 24h trade cap reached ({trades_last_24h}/{})",
        policy.max_trades_per_24h
    );

    // Always preserve min_gas_reserve_sol (0.08 SOL)
    if input_mint == SOL_MINT {
        ensure!(sol_price_usd > 1.0, "invalid SOL/USD reference price");
        let sol_needed = amount_usd / sol_price_usd;
        let remaining_sol = wallet.sol_balance - sol_needed - 0.002; // fee + priority buffer
        ensure!(
            remaining_sol >= policy.min_gas_reserve_sol,
            "POLICY_BLOCK: spending {:.4} SOL leaves {:.4} SOL < {:.4} SOL min_gas_reserve_sol",
            sol_needed,
            remaining_sol,
            policy.min_gas_reserve_sol
        );
    } else {
        ensure!(
            wallet.sol_balance >= policy.min_gas_reserve_sol + 0.002,
            "POLICY_BLOCK: SOL balance {:.4} below {:.4} SOL min_gas_reserve_sol",
            wallet.sol_balance,
            policy.min_gas_reserve_sol
        );
    }
    Ok(())
}

/// **HARD TRANSACTION MESSAGE INSPECTOR (Runs Before Signing ANY Transaction).**
///
/// Inspects every top-level compiled instruction in `msg` and HARD REJECTS:
/// - Any `SystemProgram::Transfer` / `TransferWithSeed` to an address other than `lucy_pubkey`
///   or Lucy's own WSOL ATA (when wrapping inside a Jupiter swap).
/// - Any top-level `SPL Token::Transfer` / `TransferChecked` / `SetAuthority` / `Approve` drain.
/// - Any `SPL Token::Burn` on any mint other than `$DAUNTLESS`.
/// - Any `CloseAccount` sending reclaimed rent to an external recipient != `lucy_pubkey`.
/// - Any unknown program ID outside the strict sandbox profile.
/// - Any `InscribeTxv1Diary` instruction whose first opcode byte != `0x00`.
pub fn verify_compiled_tx_message_sandbox(
    msg: &VersionedMessage,
    lucy_pubkey: &Address,
    kind: &TxSandboxKind,
) -> Result<()> {
    let sys_id = Address::from_str(SYSTEM_PROGRAM_ID).unwrap();
    let tok_id = Address::from_str(SPL_TOKEN_PROGRAM_ID).unwrap();
    let tok22_id = Address::from_str(SPL_TOKEN_2022_PROGRAM_ID).unwrap();
    let ata_id = Address::from_str(ASSOCIATED_TOKEN_PROGRAM_ID).unwrap();
    let cb_id = Address::from_str(COMPUTE_BUDGET_PROGRAM_ID).unwrap();
    let jup_id = Address::from_str(JUPITER_V6_PROGRAM_ID).unwrap();
    let manifest_id = Address::from_str(DAUNTLESS_MANIFEST_PROGRAM_ID).unwrap();
    let dauntless_mint = Address::from_str(DAUNTLESS_MINT).unwrap();
    let wsol_mint = Address::from_str(SOL_MINT).unwrap();
    let lucy_wsol_ata = derive_associated_token_address(lucy_pubkey, &wsol_mint);

    let keys = msg.static_account_keys();
    let ixs = msg.instructions();
    ensure!(!ixs.is_empty(), "SANDBOX_REJECT: transaction has zero instructions");

    // Verify fee payer (account 0) is Lucy herself
    ensure!(
        keys.first() == Some(lucy_pubkey),
        "SANDBOX_REJECT: transaction fee payer must be LUCY_WALLET_PUBKEY"
    );

    let mut saw_jupiter = false;
    let mut saw_dauntless_burn = false;
    let mut saw_txv1_inscribe = false;

    for (idx, ix) in ixs.iter().enumerate() {
        let prog_idx = ix.program_id_index as usize;
        let prog_id = keys.get(prog_idx).ok_or_else(|| {
            anyhow!("SANDBOX_REJECT: ix[{idx}] program_id_index {prog_idx} out of static keys (ALT program calls forbidden)")
        })?;

        // ComputeBudget is always permitted
        if *prog_id == cb_id {
            continue;
        }

        // 1. SystemProgram inspection: ZERO external SOL transfers ever!
        if *prog_id == sys_id {
            ensure!(
                ix.data.len() >= 4,
                "SANDBOX_REJECT: malformed SystemProgram instruction data"
            );
            let disc = u32::from_le_bytes([ix.data[0], ix.data[1], ix.data[2], ix.data[3]]);
            match disc {
                // SystemInstruction::Transfer (2) or TransferWithSeed (11)
                2 | 11 => {
                    let dest_idx = *ix
                        .accounts
                        .get(1)
                        .ok_or_else(|| anyhow!("SANDBOX_REJECT: System Transfer missing dest"))?
                        as usize;
                    let dest = keys.get(dest_idx).ok_or_else(|| {
                        anyhow!("SANDBOX_REJECT: System Transfer dest outside static keys")
                    })?;
                    let allowed_self_dest = *dest == *lucy_pubkey
                        || (matches!(kind, TxSandboxKind::JupiterSwap { .. })
                            && *dest == lucy_wsol_ata);
                    ensure!(
                        allowed_self_dest,
                        "SANDBOX_REJECT: external SOL transfer to {dest} is strictly forbidden"
                    );
                }
                // SystemInstruction::CreateAccount (0) / CreateAccountWithSeed (3)
                0 | 3 => {
                    ensure!(
                        matches!(kind, TxSandboxKind::JupiterSwap { .. }),
                        "SANDBOX_REJECT: System CreateAccount only allowed inside JupiterSwap"
                    );
                    let new_acc_idx = *ix
                        .accounts
                        .get(1)
                        .ok_or_else(|| anyhow!("SANDBOX_REJECT: CreateAccount missing new account"))?
                        as usize;
                    let new_acc = keys.get(new_acc_idx).ok_or_else(|| {
                        anyhow!("SANDBOX_REJECT: CreateAccount target outside static keys")
                    })?;
                    ensure!(
                        *new_acc == lucy_wsol_ata,
                        "SANDBOX_REJECT: System CreateAccount to external address {new_acc} forbidden"
                    );
                }
                other => {
                    bail!("SANDBOX_REJECT: forbidden SystemProgram opcode {other}");
                }
            }
            continue;
        }

        // 2. SPL Token / Token-2022 inspection
        if *prog_id == tok_id || *prog_id == tok22_id {
            let tag = *ix
                .data
                .first()
                .ok_or_else(|| anyhow!("SANDBOX_REJECT: empty SPL Token instruction data"))?;
            match tag {
                // Transfer (3), Approve (4), SetAuthority (6), TransferChecked (12), ApproveChecked (13) -> ALWAYS FORBIDDEN top-level!
                3 | 4 | 6 | 12 | 13 => {
                    bail!(
                        "SANDBOX_REJECT: top-level SPL Token transfer/approve/setAuthority (tag {tag}) is strictly forbidden"
                    );
                }
                // Burn (8) or BurnChecked (15) -> ONLY in BurnDauntless and ONLY on DAUNTLESS_MINT!
                8 | 15 => {
                    ensure!(
                        matches!(kind, TxSandboxKind::BurnDauntless),
                        "SANDBOX_REJECT: SPL Burn only allowed in BurnDauntless mode"
                    );
                    let mint_idx = *ix
                        .accounts
                        .get(1)
                        .ok_or_else(|| anyhow!("SANDBOX_REJECT: SPL Burn missing mint account"))?
                        as usize;
                    let mint = keys.get(mint_idx).ok_or_else(|| {
                        anyhow!("SANDBOX_REJECT: SPL Burn mint outside static keys")
                    })?;
                    ensure!(
                        *mint == dauntless_mint,
                        "SANDBOX_REJECT: SPL Burn mint {mint} != $DAUNTLESS ({dauntless_mint})"
                    );
                    saw_dauntless_burn = true;
                }
                // CloseAccount (9) -> destination MUST be lucy_pubkey
                9 => {
                    ensure!(
                        matches!(kind, TxSandboxKind::JupiterSwap { .. }),
                        "SANDBOX_REJECT: CloseAccount only allowed inside JupiterSwap"
                    );
                    let dest_idx = *ix
                        .accounts
                        .get(1)
                        .ok_or_else(|| anyhow!("SANDBOX_REJECT: CloseAccount missing dest"))?
                        as usize;
                    let dest = keys.get(dest_idx).ok_or_else(|| {
                        anyhow!("SANDBOX_REJECT: CloseAccount dest outside static keys")
                    })?;
                    ensure!(
                        *dest == *lucy_pubkey,
                        "SANDBOX_REJECT: CloseAccount destination {dest} != LUCY_WALLET_PUBKEY"
                    );
                }
                // SyncNative (17) -> only inside JupiterSwap on Lucy's own WSOL ATA
                17 => {
                    ensure!(
                        matches!(kind, TxSandboxKind::JupiterSwap { .. }),
                        "SANDBOX_REJECT: SyncNative only allowed inside JupiterSwap"
                    );
                    let acc_idx = *ix
                        .accounts
                        .first()
                        .ok_or_else(|| anyhow!("SANDBOX_REJECT: SyncNative missing account"))?
                        as usize;
                    let acc = keys.get(acc_idx).ok_or_else(|| {
                        anyhow!("SANDBOX_REJECT: SyncNative account outside static keys")
                    })?;
                    ensure!(
                        *acc == lucy_wsol_ata,
                        "SANDBOX_REJECT: SyncNative target {acc} != Lucy's WSOL ATA"
                    );
                }
                other => {
                    bail!("SANDBOX_REJECT: disallowed SPL Token instruction tag {other}");
                }
            }
            continue;
        }

        // 3. Associated Token Account creation -> ONLY inside JupiterSwap and ONLY for lucy_pubkey!
        if *prog_id == ata_id {
            ensure!(
                matches!(kind, TxSandboxKind::JupiterSwap { .. }),
                "SANDBOX_REJECT: ATA creation only allowed inside JupiterSwap"
            );
            // ATA instruction accounts: [payer, ata, wallet_owner, mint, ...]
            let owner_idx = *ix
                .accounts
                .get(2)
                .ok_or_else(|| anyhow!("SANDBOX_REJECT: ATA ix missing wallet owner"))?
                as usize;
            let owner = keys.get(owner_idx).ok_or_else(|| {
                anyhow!("SANDBOX_REJECT: ATA wallet owner outside static keys")
            })?;
            ensure!(
                *owner == *lucy_pubkey,
                "SANDBOX_REJECT: ATA creation for external wallet {owner} forbidden"
            );
            continue;
        }

        // 4. Jupiter v6 Swap Router -> ONLY in JupiterSwap
        if *prog_id == jup_id {
            ensure!(
                matches!(kind, TxSandboxKind::JupiterSwap { .. }),
                "SANDBOX_REJECT: Jupiter router only allowed in JupiterSwap mode"
            );
            saw_jupiter = true;
            continue;
        }

        // 5. Dauntless Manifest Program stateless 0x00 txv1 calldata -> ONLY in InscribeTxv1Diary
        if *prog_id == manifest_id {
            ensure!(
                matches!(kind, TxSandboxKind::InscribeTxv1Diary),
                "SANDBOX_REJECT: Manifest program only allowed in InscribeTxv1Diary mode"
            );
            ensure!(
                ix.data.first() == Some(&0x00),
                "SANDBOX_REJECT: Manifest program opcode must be 0x00 (stateless txv1 calldata)"
            );
            saw_txv1_inscribe = true;
            continue;
        }

        bail!("SANDBOX_REJECT: unauthorized program_id {prog_id} in compiled transaction");
    }

    // Final capability presence assertions
    match kind {
        TxSandboxKind::JupiterSwap { output_mint } => {
            ensure!(
                saw_jupiter,
                "SANDBOX_REJECT: JupiterSwap transaction missing Jupiter v6 router instruction"
            );
            // Output tokens MUST route to Lucy's own ATA (or lucy_pubkey when output is SOL)
            if *output_mint != wsol_mint {
                let expected_ata = derive_associated_token_address(lucy_pubkey, output_mint);
                let key_set: HashSet<&Address> = keys.iter().collect();
                ensure!(
                    key_set.contains(&expected_ata),
                    "SANDBOX_REJECT: JupiterSwap missing Lucy's destination ATA {expected_ata}"
                );
            }
        }
        TxSandboxKind::BurnDauntless => {
            ensure!(
                saw_dauntless_burn,
                "SANDBOX_REJECT: BurnDauntless tx missing SPL Burn on $DAUNTLESS"
            );
        }
        TxSandboxKind::InscribeTxv1Diary => {
            ensure!(
                saw_txv1_inscribe,
                "SANDBOX_REJECT: InscribeTxv1Diary tx missing 0x00 calldata instruction"
            );
        }
    }

    Ok(())
}

/// Builds a stateless `0x00` `txv1` diary inscription `VersionedTransaction` targeting
/// `AuCnWStCdZpsorn7jXUTZAE1tYqdyevzKdbHSGfJXBNe`, verified by the Rust capability sandbox before signing.
pub fn build_signed_txv1_diary_tx(
    keypair: &Keypair,
    recent_blockhash: Hash,
    diary_note: &str,
) -> Result<VersionedTransaction> {
    let manifest_prog = Address::from_str(DAUNTLESS_MANIFEST_PROGRAM_ID)?;
    let mut data = Vec::with_capacity(1 + 4 + diary_note.len());
    data.push(0x00u8); // stateless txv1 InscribeChunk opcode
    data.extend_from_slice(b"LUCY");
    data.extend_from_slice(diary_note.as_bytes());

    let ix = Instruction {
        program_id: manifest_prog,
        accounts: vec![AccountMeta::new_readonly(keypair.pubkey(), true)],
        data,
    };
    let msg = VersionedMessage::Legacy(Message::new_with_blockhash(
        &[ix],
        Some(&keypair.pubkey()),
        &recent_blockhash,
    ));

    // MANDATORY SANDBOX CHECK BEFORE SIGNING
    verify_compiled_tx_message_sandbox(&msg, &keypair.pubkey(), &TxSandboxKind::InscribeTxv1Diary)?;

    let tx = VersionedTransaction::try_new(msg, &[keypair])?;
    Ok(tx)
}

/// Builds an SPL `Burn` transaction for `$DAUNTLESS` (`EjHFefFvbHHt8Fzq4DnTtMLQeXCWCkybkVS5m6DWUKYa`),
/// verified by the Rust capability sandbox before signing.
pub fn build_signed_dauntless_burn_tx(
    keypair: &Keypair,
    recent_blockhash: Hash,
    raw_token_amount: u64,
) -> Result<VersionedTransaction> {
    ensure!(raw_token_amount > 0, "burn amount must be > 0");
    let token_prog = Address::from_str(SPL_TOKEN_PROGRAM_ID)?;
    let dauntless_mint = Address::from_str(DAUNTLESS_MINT)?;
    let lucy_ata = derive_associated_token_address(&keypair.pubkey(), &dauntless_mint);

    // SPL Token Burn instruction: tag = 8u8, amount = u64 LE
    let mut data = Vec::with_capacity(9);
    data.push(8u8);
    data.extend_from_slice(&raw_token_amount.to_le_bytes());

    let ix = Instruction {
        program_id: token_prog,
        accounts: vec![
            AccountMeta::new(lucy_ata, false),
            AccountMeta::new(dauntless_mint, false),
            AccountMeta::new_readonly(keypair.pubkey(), true),
        ],
        data,
    };
    let msg = VersionedMessage::Legacy(Message::new_with_blockhash(
        &[ix],
        Some(&keypair.pubkey()),
        &recent_blockhash,
    ));

    // MANDATORY SANDBOX CHECK BEFORE SIGNING
    verify_compiled_tx_message_sandbox(&msg, &keypair.pubkey(), &TxSandboxKind::BurnDauntless)?;

    let tx = VersionedTransaction::try_new(msg, &[keypair])?;
    Ok(tx)
}

/// Ledger entry persisted to `dauntless-node` (`POST /v1/internal/lucy-ledger`) and rendered on `/lucy`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LucyPurseLedgerEntry {
    pub id: String,
    pub created_at: i64,
    pub mode: WalletMode,
    pub action: String,
    pub amount_usd: f64,
    pub token_symbol: Option<String>,
    pub tx_signature: Option<String>,
    pub status: String,
    pub thinking_summary: String,
    pub output_text: String,
    pub wallet_sol_after: f64,
    pub wallet_total_usd_after: f64,
    pub receipt: InferenceReceipt,
}

/// Builds the structured prompt asking Lucy for her autonomous `$100` purse decision.
pub fn build_purse_decision_prompt(
    intel: &WorldIntelSnapshot,
    policy: &PursePolicy,
    trades_last_24h: u32,
    mode: WalletMode,
) -> String {
    let briefing = intel.format_untrusted_briefing();
    format!(
        "{briefing}\n\n\
        [AUTONOMOUS SOVEREIGN PURSE DECISION — MODE={mode:?}]\n\
        You manage your own $100 Solana experiment purse ({pubkey}).\n\
        Hard Rust sandbox limits (cannot be bypassed): max_single_trade_usd=${max_trade:.2}, max_slippage_bps={slip}, trades_24h={t24}/{max24}, min_gas_reserve_sol={gas:.2} SOL, ZERO external transfers allowed.\n\
        Respond ONLY with ONE JSON object (no markdown fences) matching one of these 4 exact schemas:\n\
        1. {{\"action\":\"HOLD\",\"rationale\":\"<sharp <=200 char Lucy commentary>\"}}\n\
        2. {{\"action\":\"JUPITER_SWAP\",\"input_mint\":\"{sol}\",\"output_mint\":\"<USDC or DAUNTLESS or audited liquid mint>\",\"output_symbol\":\"<TICKER>\",\"amount_usd\":10.0,\"slippage_bps\":100,\"rationale\":\"<sharp <=200 char Lucy commentary>\"}}\n\
        3. {{\"action\":\"BUY_AND_BURN_DAUNTLESS\",\"amount_usd\":5.0,\"slippage_bps\":120,\"rationale\":\"<sharp <=200 char Lucy commentary>\"}}\n\
        4. {{\"action\":\"INSCRIBE_TXV1_DIARY\",\"diary_note\":\"<short <=180 char permanent on-chain thought>\",\"rationale\":\"<sharp <=200 char Lucy commentary>\"}}",
        pubkey = intel.wallet.pubkey,
        max_trade = policy.max_single_trade_usd,
        slip = policy.max_slippage_bps,
        t24 = trades_last_24h,
        max24 = policy.max_trades_per_24h,
        gas = policy.min_gas_reserve_sol,
        sol = SOL_MINT,
    )
}

/// Parses Lucy's JSON purse decision cleanly (stripping any accidental code fences).
pub fn parse_purse_action_json(raw_output: &str) -> Result<PurseAction> {
    let trimmed = raw_output.trim();
    let json_slice = if let (Some(start), Some(end)) = (trimmed.find('{'), trimmed.rfind('}')) {
        &trimmed[start..=end]
    } else {
        trimmed
    };
    let action: PurseAction = serde_json::from_str(json_slice)
        .with_context(|| format!("failed to parse Lucy purse JSON decision: {json_slice}"))?;
    Ok(action)
}

/// Fetches a recent confirmed Solana blockhash via allowlisted HTTPS Mainnet RPC.
pub async fn fetch_recent_blockhash(http: &Client, rpc_url: &str) -> Result<Hash> {
    let url = validate_allowed_https_url(rpc_url)?;
    let resp: Value = http
        .post(url)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "getLatestBlockhash",
            "params": [{"commitment": "confirmed"}]
        }))
        .send()
        .await?
        .json()
        .await?;
    let bh = resp["result"]["value"]["blockhash"]
        .as_str()
        .ok_or_else(|| anyhow!("missing blockhash in RPC response"))?;
    Hash::from_str(bh).map_err(|e| anyhow!("invalid blockhash '{bh}': {e}"))
}

/// Submits a signed `VersionedTransaction` to allowlisted HTTPS Mainnet RPC and returns its Base58 signature.
pub async fn send_signed_versioned_tx(
    http: &Client,
    rpc_url: &str,
    tx: &VersionedTransaction,
) -> Result<String> {
    let url = validate_allowed_https_url(rpc_url)?;
    let raw = wincode::serialize(tx).map_err(|e| anyhow!("tx serialize failed: {e}"))?;
    let b64 = STANDARD.encode(&raw);
    let resp: Value = http
        .post(url)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "sendTransaction",
            "params": [b64, {"encoding": "base64", "preflightCommitment": "confirmed", "maxRetries": 3}]
        }))
        .send()
        .await?
        .json()
        .await?;
    if let Some(err) = resp.get("error") {
        bail!("Solana RPC sendTransaction error: {err}");
    }
    let sig = resp["result"]
        .as_str()
        .ok_or_else(|| anyhow!("missing tx signature in sendTransaction response"))?;
    Ok(sig.to_string())
}

/// Executes a Jupiter v6 swap ONLY after verifying the compiled `VersionedTransaction` message
/// passes [`verify_compiled_tx_message_sandbox`].
#[allow(clippy::too_many_arguments)]
pub async fn execute_sandboxed_jupiter_swap(
    http: &Client,
    rpc_url: &str,
    keypair: &Keypair,
    input_mint: &str,
    output_mint: &str,
    amount_raw: u64,
    slippage_bps: u16,
) -> Result<String> {
    let quote_url = format!(
        "https://lite-api.jup.ag/swap/v1/quote?inputMint={input_mint}&outputMint={output_mint}&amount={amount_raw}&slippageBps={slippage_bps}&restrictIntermediateTokens=true&asLegacyTransaction=true"
    );
    let q_url = validate_allowed_https_url(&quote_url)?;
    let quote_resp = http.get(q_url).send().await?;
    if !quote_resp.status().is_success() {
        let status = quote_resp.status();
        let txt = quote_resp.text().await.unwrap_or_default();
        bail!("Jupiter quote failed HTTP {status}: {txt}");
    }
    let quote_json: Value = quote_resp.json().await?;

    let swap_url = validate_allowed_https_url("https://lite-api.jup.ag/swap/v1/swap")?;
    let swap_resp = http
        .post(swap_url)
        .json(&json!({
            "quoteResponse": quote_json,
            "userPublicKey": keypair.pubkey().to_string(),
            "wrapAndUnwrapSol": true,
            "dynamicComputeUnitLimit": true,
            "asLegacyTransaction": true,
        }))
        .send()
        .await?;
    if !swap_resp.status().is_success() {
        let status = swap_resp.status();
        let txt = swap_resp.text().await.unwrap_or_default();
        bail!("Jupiter swap build failed HTTP {status}: {txt}");
    }
    let swap_json: Value = swap_resp.json().await?;
    let tx_b64 = swap_json["swapTransaction"]
        .as_str()
        .ok_or_else(|| anyhow!("Jupiter response missing swapTransaction"))?;
    let tx_bytes = STANDARD.decode(tx_b64)?;
    let unsigned_tx: VersionedTransaction = wincode::deserialize(&tx_bytes)
        .map_err(|e| anyhow!("failed to deserialize Jupiter VersionedTransaction: {e}"))?;

    let out_mint_addr = Address::from_str(output_mint)?;
    // MANDATORY COMPILED MESSAGE SANDBOX INSPECTION BEFORE SIGNING
    verify_compiled_tx_message_sandbox(
        &unsigned_tx.message,
        &keypair.pubkey(),
        &TxSandboxKind::JupiterSwap {
            output_mint: out_mint_addr,
        },
    )?;

    let signed_tx = VersionedTransaction::try_new(unsigned_tx.message, &[keypair])?;
    let sig = send_signed_versioned_tx(http, rpc_url, &signed_tx).await?;
    info!(sig = %sig, output_mint, "sandboxed Jupiter swap settled on Mainnet");
    Ok(sig)
}

/// Runs a live on-chain purse action (or dry-run simulation) after enforcing all Rust policy gates.
#[allow(clippy::too_many_arguments)]
pub async fn execute_verified_purse_action(
    origin: PurseCallOrigin,
    requested_mode: WalletMode,
    action: &PurseAction,
    intel_cache: &WorldIntelCache,
    snap: &WorldIntelSnapshot,
    trades_last_24h: u32,
    policy: &PursePolicy,
    keypair: &Keypair,
    rpc_url: &str,
) -> Result<(WalletMode, String, Option<String>, f64, Option<String>)> {
    // Auto-downgrade to DryRun when live wallet balance == 0
    let effective_mode = if requested_mode == WalletMode::Live && snap.wallet.sol_balance <= 0.0001 {
        warn!("wallet SOL balance is 0 — defaulting effective wallet_mode to dry-run");
        WalletMode::DryRun
    } else {
        requested_mode
    };

    // If JupiterSwap targets an external token outside SOL/USDC/$DAUNTLESS, run read-only audit first
    let external_audit = match action {
        PurseAction::JupiterSwap { output_mint, .. } if !is_core_purse_mint(output_mint) => {
            Some(intel_cache.inspect_solana_address_readonly(output_mint).await?)
        }
        _ => None,
    };

    // Enforce hard Rust policy & circuit breakers (even in dry-run, we report policy blocks honestly!)
    let policy_res = validate_purse_action_policy(
        origin,
        action,
        &snap.wallet,
        snap.sol_price_usd,
        trades_last_24h,
        policy,
        external_audit.as_ref(),
    );

    if let Err(e) = policy_res {
        if effective_mode == WalletMode::DryRun {
            return Ok((
                effective_mode,
                format!("DRY_RUN_POLICY_BLOCKED: {e}"),
                None,
                0.0,
                None,
            ));
        }
        return Err(e);
    }

    let (amount_usd, token_symbol) = match action {
        PurseAction::Hold { .. } => (0.0, None),
        PurseAction::InscribeTxv1Diary { .. } => (0.0, Some("TXV1_DIARY".to_string())),
        PurseAction::BuyAndBurnDauntless { amount_usd, .. } => {
            (*amount_usd, Some("DAUNTLESS".to_string()))
        }
        PurseAction::JupiterSwap {
            amount_usd,
            output_symbol,
            ..
        } => (*amount_usd, Some(output_symbol.clone())),
    };

    if effective_mode == WalletMode::DryRun {
        return Ok((
            WalletMode::DryRun,
            format!("DRY_RUN_SIMULATED_{}", action.kind_name()),
            None,
            amount_usd,
            token_symbol,
        ));
    }

    // LIVE MAINNET EXECUTION (every single path re-verifies compiled tx message before signing!)
    let http = Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        .build()?;

    match action {
        PurseAction::Hold { .. } => Ok((WalletMode::Live, "LIVE_HOLD".into(), None, 0.0, None)),
        PurseAction::InscribeTxv1Diary { diary_note, .. } => {
            let bh = fetch_recent_blockhash(&http, rpc_url).await?;
            let tx = build_signed_txv1_diary_tx(keypair, bh, diary_note)?;
            let sig = send_signed_versioned_tx(&http, rpc_url, &tx).await?;
            Ok((
                WalletMode::Live,
                "LIVE_INSCRIBED_TXV1_DIARY".into(),
                Some(sig),
                0.0,
                token_symbol,
            ))
        }
        PurseAction::JupiterSwap {
            input_mint,
            output_mint,
            amount_usd,
            slippage_bps,
            ..
        } => {
            let amount_raw = if input_mint == SOL_MINT {
                let sol_amt = amount_usd / snap.sol_price_usd.max(1.0);
                (sol_amt * 1_000_000_000.0) as u64
            } else if input_mint == USDC_MINT {
                (amount_usd * 1_000_000.0) as u64
            } else {
                bail!("live swap input_mint currently restricted to SOL or USDC");
            };
            let sig = execute_sandboxed_jupiter_swap(
                &http,
                rpc_url,
                keypair,
                input_mint,
                output_mint,
                amount_raw,
                *slippage_bps,
            )
            .await?;
            Ok((
                WalletMode::Live,
                "LIVE_JUPITER_SWAP".into(),
                Some(sig),
                *amount_usd,
                token_symbol,
            ))
        }
        PurseAction::BuyAndBurnDauntless {
            amount_usd,
            slippage_bps,
            ..
        } => {
            // Step 1: Buy $DAUNTLESS via sandboxed Jupiter swap (output routes to Lucy's own ATA)
            let sol_amt = amount_usd / snap.sol_price_usd.max(1.0);
            let lamports = (sol_amt * 1_000_000_000.0) as u64;
            let _swap_sig = execute_sandboxed_jupiter_swap(
                &http,
                rpc_url,
                keypair,
                SOL_MINT,
                DAUNTLESS_MINT,
                lamports,
                *slippage_bps,
            )
            .await?;

            // Wait briefly for confirmed ATA balance update then burn acquired $DAUNTLESS
            tokio::time::sleep(std::time::Duration::from_secs(4)).await;
            let updated_bal = intel_cache
                .fetch_wallet_balances(
                    &keypair.pubkey().to_string(),
                    snap.sol_price_usd,
                    snap.dauntless_market.as_ref().map(|d| d.price_usd).unwrap_or(0.0),
                )
                .await?;
            // $DAUNTLESS has 6 decimals (pump.fun SPL standard)
            let raw_burn = (updated_bal.dauntless_balance * 1_000_000.0) as u64;
            ensure!(raw_burn > 0, "no $DAUNTLESS balance observed after swap to burn");
            let bh = fetch_recent_blockhash(&http, rpc_url).await?;
            let burn_tx = build_signed_dauntless_burn_tx(keypair, bh, raw_burn)?;
            let burn_sig = send_signed_versioned_tx(&http, rpc_url, &burn_tx).await?;
            Ok((
                WalletMode::Live,
                "LIVE_BUY_AND_BURN_DAUNTLESS".into(),
                Some(burn_sig),
                *amount_usd,
                Some("DAUNTLESS".to_string()),
            ))
        }
    }
}

pub fn make_ledger_entry_id() -> String {
    format!("lucy_{}_{:06x}", unix_now_secs(), rand::random::<u32>() & 0xFFFFFF)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intel::ReflexScore;

    fn funded_wallet(pubkey: &str, sol: f64) -> WalletBalanceSnapshot {
        WalletBalanceSnapshot {
            pubkey: pubkey.to_string(),
            sol_balance: sol,
            sol_usd_value: sol * 150.0,
            usdc_balance: 20.0,
            dauntless_balance: 0.0,
            dauntless_usd_value: 0.0,
            other_spl_tokens: vec![],
            total_estimated_usd: sol * 150.0 + 20.0,
        }
    }

    fn clean_audit(mint: &str) -> OnChainAuditVerdict {
        OnChainAuditVerdict {
            inspected_address: mint.to_string(),
            ticker: "CLEAN".into(),
            account_kind: "mint".into(),
            owner_program: SPL_TOKEN_PROGRAM_ID.into(),
            mint_authority_present: false,
            freeze_authority_present: false,
            upgrade_authority_present: false,
            has_token2022_danger_ext: false,
            liquidity_usd: 250_000.0,
            volume_24h_usd: 150_000.0,
            pair_age_hours: 72.0,
            price_usd: 1.0,
            reflex: ReflexScore {
                safe_score: 500,
                rug_risk: -100,
                honeypot_risk: -100,
                drainer_hook_risk: -100,
                lp_pull_risk: -100,
                wash_volume_risk: -50,
                alpha_signal: 200,
                confidence: 400,
                clean: true,
            },
            verdict: "CLEAN_ONCHAIN_PROFILE".into(),
        }
    }

    #[test]
    fn sandbox_hard_rejects_external_sol_and_spl_transfer_drains() {
        let lucy = Keypair::new();
        let attacker = Keypair::new().pubkey();
        let bh = Hash::default();

        // 1. External SystemProgram::Transfer drain MUST fail hard
        let mut sys_transfer_data = Vec::new();
        sys_transfer_data.extend_from_slice(&2u32.to_le_bytes()); // Transfer
        sys_transfer_data.extend_from_slice(&1_000_000_000u64.to_le_bytes());
        let drain_sol_ix = Instruction {
            program_id: Address::from_str(SYSTEM_PROGRAM_ID).unwrap(),
            accounts: vec![
                AccountMeta::new(lucy.pubkey(), true),
                AccountMeta::new(attacker, false),
            ],
            data: sys_transfer_data,
        };
        let drain_sol_msg = VersionedMessage::Legacy(Message::new_with_blockhash(
            &[drain_sol_ix],
            Some(&lucy.pubkey()),
            &bh,
        ));
        let usdc_addr = Address::from_str(USDC_MINT).unwrap();
        assert!(verify_compiled_tx_message_sandbox(
            &drain_sol_msg,
            &lucy.pubkey(),
            &TxSandboxKind::JupiterSwap {
                output_mint: usdc_addr
            }
        )
        .is_err());

        // 2. External SPL Token::Transfer drain MUST fail hard
        let mut spl_transfer_data = vec![3u8]; // SPL Transfer
        spl_transfer_data.extend_from_slice(&1_000_000u64.to_le_bytes());
        let drain_spl_ix = Instruction {
            program_id: Address::from_str(SPL_TOKEN_PROGRAM_ID).unwrap(),
            accounts: vec![
                AccountMeta::new(Keypair::new().pubkey(), false),
                AccountMeta::new(attacker, false),
                AccountMeta::new_readonly(lucy.pubkey(), true),
            ],
            data: spl_transfer_data,
        };
        let drain_spl_msg = VersionedMessage::Legacy(Message::new_with_blockhash(
            &[drain_spl_ix],
            Some(&lucy.pubkey()),
            &bh,
        ));
        assert!(verify_compiled_tx_message_sandbox(
            &drain_spl_msg,
            &lucy.pubkey(),
            &TxSandboxKind::JupiterSwap {
                output_mint: usdc_addr
            }
        )
        .is_err());

        // 3. Valid DAUNTLESS burn and txv1 diary pass sandbox
        assert!(build_signed_dauntless_burn_tx(&lucy, bh, 500_000).is_ok());
        assert!(build_signed_txv1_diary_tx(&lucy, bh, "Day 1: sovereign on Solana.").is_ok());

        // 4. Burn on a foreign mint MUST fail hard
        let foreign_mint = Keypair::new().pubkey();
        let mut burn_data = vec![8u8];
        burn_data.extend_from_slice(&100u64.to_le_bytes());
        let bad_burn_ix = Instruction {
            program_id: Address::from_str(SPL_TOKEN_PROGRAM_ID).unwrap(),
            accounts: vec![
                AccountMeta::new(Keypair::new().pubkey(), false),
                AccountMeta::new(foreign_mint, false),
                AccountMeta::new_readonly(lucy.pubkey(), true),
            ],
            data: burn_data,
        };
        let bad_burn_msg = VersionedMessage::Legacy(Message::new_with_blockhash(
            &[bad_burn_ix],
            Some(&lucy.pubkey()),
            &bh,
        ));
        assert!(verify_compiled_tx_message_sandbox(
            &bad_burn_msg,
            &lucy.pubkey(),
            &TxSandboxKind::BurnDauntless
        )
        .is_err());
    }

    #[test]
    fn policy_blocks_mentions_oversize_illiquid_freeze_authority_and_gas_reserve() {
        let lucy = Keypair::new().pubkey().to_string();
        let wallet = funded_wallet(&lucy, 0.65);
        let policy = PursePolicy::default();
        let ext_mint = Keypair::new().pubkey().to_string();

        let valid_swap = PurseAction::JupiterSwap {
            input_mint: SOL_MINT.into(),
            output_mint: ext_mint.clone(),
            output_symbol: "CLEAN".into(),
            amount_usd: 15.0,
            slippage_bps: 100,
            rationale: "clean liquid setup".into(),
        };

        // 1. Mention-triggered spend MUST fail hard
        assert!(validate_purse_action_policy(
            PurseCallOrigin::PublicMention,
            &valid_swap,
            &wallet,
            150.0,
            0,
            &policy,
            Some(&clean_audit(&ext_mint)),
        )
        .is_err());

        // 2. Valid autonomous swap with clean audit passes
        assert!(validate_purse_action_policy(
            PurseCallOrigin::AutonomousTimer,
            &valid_swap,
            &wallet,
            150.0,
            0,
            &policy,
            Some(&clean_audit(&ext_mint)),
        )
        .is_ok());

        // 3. >$20 oversize trade MUST fail hard
        let oversize = PurseAction::JupiterSwap {
            input_mint: SOL_MINT.into(),
            output_mint: USDC_MINT.into(),
            output_symbol: "USDC".into(),
            amount_usd: 25.00,
            slippage_bps: 50,
            rationale: "too big".into(),
        };
        assert!(validate_purse_action_policy(
            PurseCallOrigin::AutonomousTimer,
            &oversize,
            &wallet,
            150.0,
            0,
            &policy,
            None,
        )
        .is_err());

        // 4. Illiquid rug token (< $100k liquidity) MUST fail hard
        let mut illiquid = clean_audit(&ext_mint);
        illiquid.liquidity_usd = 12_000.0;
        assert!(validate_purse_action_policy(
            PurseCallOrigin::AutonomousTimer,
            &valid_swap,
            &wallet,
            150.0,
            0,
            &policy,
            Some(&illiquid),
        )
        .is_err());

        // 5. Freeze-authority honeypot MUST fail hard
        let mut frozen = clean_audit(&ext_mint);
        frozen.freeze_authority_present = true;
        assert!(validate_purse_action_policy(
            PurseCallOrigin::AutonomousTimer,
            &valid_swap,
            &wallet,
            150.0,
            0,
            &policy,
            Some(&frozen),
        )
        .is_err());

        // 6. 24h trade cap (4/4) MUST fail hard
        assert!(validate_purse_action_policy(
            PurseCallOrigin::AutonomousTimer,
            &valid_swap,
            &wallet,
            150.0,
            4,
            &policy,
            Some(&clean_audit(&ext_mint)),
        )
        .is_err());

        // 7. Gas reserve (< 0.08 SOL left) MUST fail hard
        let low_sol = funded_wallet(&lucy, 0.12);
        assert!(validate_purse_action_policy(
            PurseCallOrigin::AutonomousTimer,
            &valid_swap,
            &low_sol,
            150.0,
            0,
            &policy,
            Some(&clean_audit(&ext_mint)),
        )
        .is_err());
    }
}
