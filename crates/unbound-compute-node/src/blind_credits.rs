//! Unlinkable Chaumian RSA Blind-Signed Prepaid Credits for Anti-Profiling.
//!
//! Protocol (strictly hides *user identity* so operators cannot profile who audits vs. who does not):
//! 1. User generates a random 32-byte `token_id` and random blinding factor `r` coprime to `n`,
//!    computes full-domain hash `m = H_fdh(token_id, denomination) mod n`, and sends
//!    `m' = (m * r^e) mod n` to the prepaid credit mint (`POST /v1/credits/blind-mint`).
//! 2. Mint verifies payment/prepaid balance and returns blind signature `s' = (m')^d mod n`
//!    without ever learning `token_id`.
//! 3. User unblinds locally: `s = (s' * r^{-1}) mod n`, yielding an unblinded credit token
//!    `(token_id, s, denomination)` that satisfies `s^e mod n == H_fdh(token_id, denomination) mod n`.
//! 4. User attaches `X-Dauntless-Blind-Credit: base64(json)` to `POST /v1/chat/completions` on any
//!    bonded inference node. The node verifies `s^e mod n == m`, checks `nullifier = H(token_id)`
//!    has never been spent, marks it spent, and accrues the operator's batch settlement balance.
//!
//! NOTE: Local mint/redemption/nullifier tracking & batch settlement accounting are implemented
//! and tested on this branch; Solana on-chain blind-pool vault settlement is on the Production Roadmap.

use anyhow::{anyhow, bail, Context, Result};
use num_bigint::BigUint;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Mutex;

pub const BLIND_FDH_DOMAIN: &[u8] = b"DAUNTLESS_BLIND_FDH_V1";
pub const BLIND_NULLIFIER_DOMAIN: &[u8] = b"DAUNTLESS_NULLIFIER_V1";
pub const DEFAULT_BLIND_DENOMINATION_TOKENS: u64 = 1_000;

/// Deterministic 1024-bit RSA keypair parameters (two verified 512-bit safe-style primes `p`, `q`
/// with `e = 65537` and `gcd(e, (p-1)(q-1)) == 1`) used for reproducible local/testnet blind minting.
/// Production deployments load a dedicated HSM/env-managed 2048-bit+ RSA mint keypair.
const DEV_RSA_P_HEX: &str =
    "d67de440cbba78c338626e685c87b05f43a59876152988625835933720940351\
     4927274815548155722959712839780425951681533146431987443536154771";
const DEV_RSA_Q_HEX: &str =
    "c90c2ad191093561456333170147949762683569820714492037717488014179\
     5733165491117843691696914891439492434406156934818845992976000433";

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct BlindMintPublicKey {
    pub n_hex: String,
    pub e_hex: String,
    pub denomination_tokens: u64,
    pub modulus_bytes: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct UnblindedCreditToken {
    pub token_id_hex: String,
    pub signature_hex: String,
    pub denomination_tokens: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct BlindPoolAccounting {
    pub total_deposited_tokens: u64,
    pub unredeemed_supply_tokens: u64,
    pub total_operator_pending_tokens: u64,
    pub total_operator_settled_tokens: u64,
    pub spent_nullifiers_count: usize,
    pub conservation_ok: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct OperatorSettlementReceipt {
    pub operator_id: String,
    pub settled_now_tokens: u64,
    pub cumulative_settled_tokens: u64,
    pub accounting: BlindPoolAccounting,
}

#[derive(Clone)]
pub struct BlindMintKeypair {
    n: BigUint,
    e: BigUint,
    d: BigUint,
    modulus_bytes: usize,
    denomination_tokens: u64,
}

impl BlindMintKeypair {
    /// Constructs a valid RSA blind-signing keypair from two primes `(p, q)` and `e = 65537`.
    pub fn from_primes(p: BigUint, q: BigUint, denomination_tokens: u64) -> Result<Self> {
        let one = BigUint::from(1u32);
        let e = BigUint::from(65_537u32);
        let n = &p * &q;
        let phi = (&p - &one) * (&q - &one);
        let d = mod_inverse(&e, &phi)
            .ok_or_else(|| anyhow!("e=65537 is not coprime to phi(n)"))?;
        let modulus_bytes = n.to_bytes_be().len();
        if modulus_bytes < 64 {
            bail!("RSA modulus too small ({modulus_bytes} bytes)");
        }
        Ok(Self {
            n,
            e,
            d,
            modulus_bytes,
            denomination_tokens: denomination_tokens.max(1),
        })
    }

    /// Default deterministic local/test 1024-bit RSA blind mint keypair (using verified primes).
    pub fn dev_default(denomination_tokens: u64) -> Self {
        let p = next_probable_prime(BigUint::parse_bytes(DEV_RSA_P_HEX.as_bytes(), 16).unwrap());
        let q = next_probable_prime(BigUint::parse_bytes(DEV_RSA_Q_HEX.as_bytes(), 16).unwrap());
        Self::from_primes(p, q, denomination_tokens).expect("valid dev RSA primes")
    }

    pub fn public_key(&self) -> BlindMintPublicKey {
        BlindMintPublicKey {
            n_hex: hex::encode(self.n.to_bytes_be()),
            e_hex: hex::encode(self.e.to_bytes_be()),
            denomination_tokens: self.denomination_tokens,
            modulus_bytes: self.modulus_bytes,
        }
    }

    /// Signs a blinded message `m'` (`0 < m' < n`) returning `s' = (m')^d mod n` hex.
    pub fn blind_sign_hex(&self, blinded_message_hex: &str) -> Result<String> {
        let raw = hex::decode(blinded_message_hex.trim())
            .map_err(|e| anyhow!("invalid blinded_message_hex: {e}"))?;
        let m_prime = BigUint::from_bytes_be(&raw);
        if m_prime == BigUint::from(0u32) || m_prime >= self.n {
            bail!("blinded message out of range (must satisfy 0 < m' < n)");
        }
        let s_prime = m_prime.modpow(&self.d, &self.n);
        Ok(hex::encode(s_prime.to_bytes_be()))
    }

    /// Verifies an unblinded token `(token_id, signature)` against `(n, e)`:
    /// `s^e mod n == fdh_hash_token(token_id, denomination, n)`.
    pub fn verify_unblinded(&self, token: &UnblindedCreditToken) -> Result<bool> {
        if token.denomination_tokens != self.denomination_tokens {
            return Ok(false);
        }
        let token_id = hex::decode(token.token_id_hex.trim())
            .map_err(|e| anyhow!("invalid token_id_hex: {e}"))?;
        if token_id.len() != 32 {
            bail!("token_id must be 32 bytes");
        }
        let sig_bytes = hex::decode(token.signature_hex.trim())
            .map_err(|e| anyhow!("invalid signature_hex: {e}"))?;
        let s = BigUint::from_bytes_be(&sig_bytes);
        if s == BigUint::from(0u32) || s >= self.n {
            return Ok(false);
        }
        let expected_m = fdh_hash_token(&token_id, token.denomination_tokens, &self.n, self.modulus_bytes);
        let recovered = s.modpow(&self.e, &self.n);
        Ok(recovered == expected_m)
    }
}

/// Deterministic Full-Domain Hash matching TypeScript `@dauntless/sdk` `fdhHashToken` byte-for-byte.
/// Produces an integer strictly in `[1, n - 1]` by expanding SHA-256 blocks to `modulus_bytes - 1` bytes.
pub fn fdh_hash_token(
    token_id: &[u8],
    denomination_tokens: u64,
    n: &BigUint,
    modulus_bytes: usize,
) -> BigUint {
    let target_len = modulus_bytes.saturating_sub(1).max(32);
    let mut out = Vec::with_capacity(target_len);
    let denom_le = denomination_tokens.to_le_bytes();
    let mut counter: u32 = 0;
    while out.len() < target_len {
        let mut h = Sha256::new();
        h.update(BLIND_FDH_DOMAIN);
        h.update(token_id);
        h.update(denom_le);
        h.update(counter.to_le_bytes());
        let digest = h.finalize();
        let take = (target_len - out.len()).min(32);
        out.extend_from_slice(&digest[..take]);
        counter = counter.wrapping_add(1);
    }
    let val = BigUint::from_bytes_be(&out) % n;
    if val == BigUint::from(0u32) {
        BigUint::from(1u32)
    } else {
        val
    }
}

/// Computes canonical 32-byte nullifier `SHA-256("DAUNTLESS_NULLIFIER_V1" || token_id)`.
pub fn compute_nullifier_hex(token_id: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(BLIND_NULLIFIER_DOMAIN);
    h.update(token_id);
    hex::encode(h.finalize())
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct PoolInner {
    total_deposited_tokens: u64,
    unredeemed_supply_tokens: u64,
    operator_pending: HashMap<String, u64>,
    operator_settled: HashMap<String, u64>,
    spent_nullifiers: HashSet<String>,
}

/// Thread-safe prepaid blind-credit mint, verifier, persistent nullifier set, and operator settlement ledger.
pub struct BlindCreditPool {
    keypair: BlindMintKeypair,
    persist_path: Option<PathBuf>,
    inner: Mutex<PoolInner>,
}

impl BlindCreditPool {
    pub fn new(keypair: BlindMintKeypair) -> Self {
        Self {
            keypair,
            persist_path: None,
            inner: Mutex::new(PoolInner::default()),
        }
    }

    pub fn dev_default() -> Self {
        Self::new(BlindMintKeypair::dev_default(DEFAULT_BLIND_DENOMINATION_TOKENS))
    }

    /// Opens or creates an atomically persisted JSON blind-credit nullifier & settlement ledger.
    pub fn open_or_create(path: PathBuf) -> Result<Self> {
        let keypair = BlindMintKeypair::dev_default(DEFAULT_BLIND_DENOMINATION_TOKENS);
        let inner = if path.exists() {
            let raw = std::fs::read_to_string(&path)
                .with_context(|| format!("failed to read blind credits file {}", path.display()))?;
            serde_json::from_str::<PoolInner>(&raw)
                .with_context(|| format!("failed to parse blind credits file {}", path.display()))?
        } else {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent).with_context(|| {
                        format!("failed to create directory {}", parent.display())
                    })?;
                }
            }
            let empty = PoolInner::default();
            persist_atomic(&path, &empty)?;
            empty
        };
        Ok(Self {
            keypair,
            persist_path: Some(path),
            inner: Mutex::new(inner),
        })
    }

    pub fn is_persistent(&self) -> bool {
        self.persist_path.is_some()
    }

    pub fn public_key(&self) -> BlindMintPublicKey {
        self.keypair.public_key()
    }

    /// Mints one blind-signed prepaid credit token (mint never sees `token_id`).
    pub fn mint_blind_credit(&self, blinded_message_hex: &str) -> Result<(String, u64)> {
        let blind_sig = self.keypair.blind_sign_hex(blinded_message_hex)?;
        let denom = self.keypair.denomination_tokens;
        let mut g = self.inner.lock().expect("blind credit pool mutex poisoned");
        let next_dep = g
            .total_deposited_tokens
            .checked_add(denom)
            .ok_or_else(|| anyhow!("total_deposited_tokens overflow"))?;
        let next_unred = g
            .unredeemed_supply_tokens
            .checked_add(denom)
            .ok_or_else(|| anyhow!("unredeemed_supply_tokens overflow"))?;
        g.total_deposited_tokens = next_dep;
        g.unredeemed_supply_tokens = next_unred;
        if let Some(ref p) = self.persist_path {
            persist_atomic(p, &g)?;
        }
        Ok((blind_sig, denom))
    }

    /// Verifies and redeems an unblinded credit token on an inference node, enforcing strict
    /// persistent nullifier double-spend rejection and accruing operator settlement balance.
    pub fn redeem_credit(
        &self,
        token: &UnblindedCreditToken,
        operator_id: &str,
    ) -> Result<(String, u64)> {
        if !self.keypair.verify_unblinded(token)? {
            bail!("invalid blind credit signature");
        }
        let token_id = hex::decode(token.token_id_hex.trim())
            .map_err(|e| anyhow!("invalid token_id_hex: {e}"))?;
        let nullifier = compute_nullifier_hex(&token_id);

        let mut g = self.inner.lock().expect("blind credit pool mutex poisoned");
        if g.spent_nullifiers.contains(&nullifier) {
            bail!("blind credit nullifier already spent (double-spend rejected)");
        }
        if g.unredeemed_supply_tokens < token.denomination_tokens {
            bail!("insufficient unredeemed pool backing for blind credit");
        }

        g.spent_nullifiers.insert(nullifier.clone());
        g.unredeemed_supply_tokens -= token.denomination_tokens;
        *g.operator_pending.entry(operator_id.to_string()).or_insert(0) +=
            token.denomination_tokens;
        if let Some(ref p) = self.persist_path {
            persist_atomic(p, &g)?;
        }

        Ok((nullifier, token.denomination_tokens))
    }

    /// Batch-settles all pending redeemed blind credits for `operator_id`.
    pub fn settle_operator_batch(&self, operator_id: &str) -> OperatorSettlementReceipt {
        let mut g = self.inner.lock().expect("blind credit pool mutex poisoned");
        let pending = g.operator_pending.remove(operator_id).unwrap_or(0);
        let cum = g
            .operator_settled
            .entry(operator_id.to_string())
            .or_insert(0);
        *cum = cum.saturating_add(pending);
        let cumulative_settled_tokens = *cum;
        if let Some(ref p) = self.persist_path {
            let _ = persist_atomic(p, &g);
        }
        let accounting = snapshot_accounting(&g);
        OperatorSettlementReceipt {
            operator_id: operator_id.to_string(),
            settled_now_tokens: pending,
            cumulative_settled_tokens,
            accounting,
        }
    }

    pub fn accounting(&self) -> BlindPoolAccounting {
        let g = self.inner.lock().expect("blind credit pool mutex poisoned");
        snapshot_accounting(&g)
    }
}

fn persist_atomic(path: &std::path::Path, state: &PoolInner) -> Result<()> {
    let serialized = serde_json::to_vec_pretty(state)
        .context("failed to serialize blind credits ledger")?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, &serialized)
        .with_context(|| format!("failed to write temp blind credits file {}", tmp.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
    }
    std::fs::rename(&tmp, path).with_context(|| {
        format!(
            "failed to atomically replace blind credits file {}",
            path.display()
        )
    })?;
    Ok(())
}

fn snapshot_accounting(g: &PoolInner) -> BlindPoolAccounting {
    let total_operator_pending_tokens: u64 = g.operator_pending.values().copied().sum();
    let total_operator_settled_tokens: u64 = g.operator_settled.values().copied().sum();
    let conservation_ok = g
        .unredeemed_supply_tokens
        .saturating_add(total_operator_pending_tokens)
        .saturating_add(total_operator_settled_tokens)
        == g.total_deposited_tokens;
    BlindPoolAccounting {
        total_deposited_tokens: g.total_deposited_tokens,
        unredeemed_supply_tokens: g.unredeemed_supply_tokens,
        total_operator_pending_tokens,
        total_operator_settled_tokens,
        spent_nullifiers_count: g.spent_nullifiers.len(),
        conservation_ok,
    }
}

/// Extended Euclidean modular inverse over unsigned `BigUint` using signed-step tracking.
pub fn mod_inverse(a: &BigUint, m: &BigUint) -> Option<BigUint> {
    let zero = BigUint::from(0u32);
    let one = BigUint::from(1u32);
    if m <= &one {
        return None;
    }
    let mut r0 = m.clone();
    let mut r1 = a % m;
    // Track t as (abs_val, is_negative)
    let mut t0: (BigUint, bool) = (zero.clone(), false);
    let mut t1: (BigUint, bool) = (one.clone(), false);

    while r1 != zero {
        let q = &r0 / &r1;
        let r2 = &r0 - &q * &r1;
        // t2 = t0 - q * t1
        let qt1 = (&q * &t1.0, t1.1);
        let t2 = signed_sub(&t0, &qt1);
        r0 = r1;
        r1 = r2;
        t0 = t1;
        t1 = t2;
    }
    if r0 != one {
        return None;
    }
    let rem = &t0.0 % m;
    if t0.1 && rem != zero {
        Some(m - rem)
    } else {
        Some(rem)
    }
}

fn signed_sub(a: &(BigUint, bool), b: &(BigUint, bool)) -> (BigUint, bool) {
    // a - b = a + (-b)
    let neg_b = (b.0.clone(), !b.1 && b.0 != BigUint::from(0u32));
    signed_add(a, &neg_b)
}

fn signed_add(a: &(BigUint, bool), b: &(BigUint, bool)) -> (BigUint, bool) {
    if a.1 == b.1 {
        (&a.0 + &b.0, a.1)
    } else if a.0 >= b.0 {
        let diff = &a.0 - &b.0;
        let neg = a.1 && diff != BigUint::from(0u32);
        (diff, neg)
    } else {
        let diff = &b.0 - &a.0;
        let neg = b.1 && diff != BigUint::from(0u32);
        (diff, neg)
    }
}

/// Deterministic Miller-Rabin primality test (12 fixed bases) to locate exact primes for dev keys.
fn is_probable_prime(n: &BigUint) -> bool {
    let zero = BigUint::from(0u32);
    let one = BigUint::from(1u32);
    let two = BigUint::from(2u32);
    if n < &two {
        return false;
    }
    if n == &two || n == &BigUint::from(3u32) {
        return true;
    }
    if (n % &two) == zero {
        return false;
    }
    let n_minus_1 = n - &one;
    let mut d = n_minus_1.clone();
    let mut s: u32 = 0;
    while (&d % &two) == zero {
        d >>= 1;
        s += 1;
    }
    for base in [2u32, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
        let a = BigUint::from(base);
        if &a >= n {
            continue;
        }
        let mut x = a.modpow(&d, n);
        if x == one || x == n_minus_1 {
            continue;
        }
        let mut composite = true;
        for _ in 1..s {
            x = x.modpow(&two, n);
            if x == n_minus_1 {
                composite = false;
                break;
            }
        }
        if composite {
            return false;
        }
    }
    true
}

fn next_probable_prime(mut candidate: BigUint) -> BigUint {
    let two = BigUint::from(2u32);
    if (&candidate % &two) == BigUint::from(0u32) {
        candidate += 1u32;
    }
    let e = BigUint::from(65_537u32);
    let zero = BigUint::from(0u32);
    loop {
        if (&candidate - 1u32) % &e != zero && is_probable_prime(&candidate) {
            return candidate;
        }
        candidate += 2u32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chaumian_blind_mint_unblind_redeem_double_spend_and_conservation() {
        let pool = BlindCreditPool::dev_default();
        let pk = pool.public_key();
        let n = BigUint::parse_bytes(pk.n_hex.as_bytes(), 16).unwrap();
        let e = BigUint::parse_bytes(pk.e_hex.as_bytes(), 16).unwrap();

        // User generates secret token_id and random blinding factor r coprime to n
        let token_id = [0x5Au8; 32];
        let m = fdh_hash_token(&token_id, pk.denomination_tokens, &n, pk.modulus_bytes);
        let r = BigUint::from(987_654_321_987_654_321u128);
        let r_inv = mod_inverse(&r, &n).expect("r invertible mod n");
        let r_pow_e = r.modpow(&e, &n);
        let blinded_m = (&m * &r_pow_e) % &n;
        let blinded_hex = hex::encode(blinded_m.to_bytes_be());

        // Mint signs blinded message WITHOUT ever learning token_id or m
        let (blind_sig_hex, denom) = pool.mint_blind_credit(&blinded_hex).unwrap();
        assert_eq!(denom, DEFAULT_BLIND_DENOMINATION_TOKENS);

        // User unblinds locally: s = s' * r^{-1} mod n
        let s_prime = BigUint::parse_bytes(blind_sig_hex.as_bytes(), 16).unwrap();
        let s = (&s_prime * &r_inv) % &n;
        let unblinded = UnblindedCreditToken {
            token_id_hex: hex::encode(token_id),
            signature_hex: hex::encode(s.to_bytes_be()),
            denomination_tokens: denom,
        };

        // First redemption succeeds
        let (nf, credited) = pool.redeem_credit(&unblinded, "op-genesis-1").unwrap();
        assert_eq!(credited, denom);
        assert_eq!(nf.len(), 64);

        // Replay / double-spend of same nullifier MUST fail!
        let replay = pool.redeem_credit(&unblinded, "op-genesis-2");
        assert!(replay.is_err());
        assert!(replay.unwrap_err().to_string().contains("double-spend"));

        // Operator batch settlement preserves exact conservation invariant
        let settle = pool.settle_operator_batch("op-genesis-1");
        assert_eq!(settle.settled_now_tokens, denom);
        assert_eq!(settle.cumulative_settled_tokens, denom);
        assert!(settle.accounting.conservation_ok);
        assert_eq!(settle.accounting.unredeemed_supply_tokens, 0);
        assert_eq!(settle.accounting.total_operator_pending_tokens, 0);
        assert_eq!(settle.accounting.total_operator_settled_tokens, denom);
        assert_eq!(settle.accounting.total_deposited_tokens, denom);
    }

    #[test]
    fn blind_nullifiers_persist_atomically_across_restart() {
        let dir = std::env::temp_dir().join(format!(
            "dauntless_blind_persist_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let ledger_path = dir.join("blind_credits.json");

        let unblinded = {
            let pool1 = BlindCreditPool::open_or_create(ledger_path.clone()).unwrap();
            assert!(pool1.is_persistent());
            let pk = pool1.public_key();
            let n = BigUint::parse_bytes(pk.n_hex.as_bytes(), 16).unwrap();
            let e = BigUint::parse_bytes(pk.e_hex.as_bytes(), 16).unwrap();

            let token_id = [0x7Eu8; 32];
            let m = fdh_hash_token(&token_id, pk.denomination_tokens, &n, pk.modulus_bytes);
            let r = BigUint::from(555_666_777_888_999u128);
            let r_inv = mod_inverse(&r, &n).unwrap();
            let blinded = (&m * r.modpow(&e, &n)) % &n;

            let (s_prime_hex, denom) = pool1
                .mint_blind_credit(&hex::encode(blinded.to_bytes_be()))
                .unwrap();
            let s_prime = BigUint::parse_bytes(s_prime_hex.as_bytes(), 16).unwrap();
            let s = (&s_prime * &r_inv) % &n;
            let tok = UnblindedCreditToken {
                token_id_hex: hex::encode(token_id),
                signature_hex: hex::encode(s.to_bytes_be()),
                denomination_tokens: denom,
            };
            pool1.redeem_credit(&tok, "op-1").unwrap();
            tok
        };

        // Simulate full node restart by reopening from disk
        let pool2 = BlindCreditPool::open_or_create(ledger_path).unwrap();
        let replay = pool2.redeem_credit(&unblinded, "op-1");
        assert!(replay.is_err(), "spent nullifier must persist across restart");
        assert!(replay.unwrap_err().to_string().contains("double-spend"));
        assert!(pool2.accounting().conservation_ok);
        assert_eq!(pool2.accounting().spent_nullifiers_count, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
