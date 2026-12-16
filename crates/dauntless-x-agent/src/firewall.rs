use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::sync::OnceLock;

/// Lucy's sovereign `$100` experiment wallet public key (`lucy-wallet.json`).
pub const LUCY_WALLET_PUBKEY: &str = "EUC7BUJhK4Rxno9TBJQSoPL2CZpJcGYq4PZySLGigB1L";

/// DAUNTLESS-PROPAMM program (264,192-parameter ternary BitNet market maker, sBPFv3, Mainnet).
pub const PROPAMM_PROGRAM_ID: &str = "9hdUfAVfN1qJJ5RLaoa2TjK48CkXAsHYjnPn2btoLbpy";
/// Live PROPAMM WSOL pool (PoolState PDA) behind dauntless.rip/swap.
pub const PROPAMM_POOL: &str = "DSS6oCrCWHNpYABc94EsqvbsZibEv4fazQ3yzxZR4eeN";

/// Official Dauntless Base58 allowlist (mint, ManifestPDAs, program IDs, node attestation key, Lucy's purse, PropAMM program and pool).
pub const OFFICIAL_ALLOWLIST: &[&str] = &[
    "EjHFefFvbHHt8Fzq4DnTtMLQeXCWCkybkVS5m6DWUKYa",
    "56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66",
    "pqZqqPCFSs8hWMa2TwzS1kSAnJmPNZpGFhD8NJiwGCk",
    "6j1Dy52HLnwziGjcPhdKp8gdCGUAatAXwiBvqN9Vv4EB",
    "22jF5mnsNKM5GL4kysxQ9ydq7fzPjRhCBRMSUmUGmGwG",
    "E49FM3AvobXjFZDEvA5MZu6LcvV4BEk5s56EuojiGe8A",
    "AuCnWStCdZpsorn7jXUTZAE1tYqdyevzKdbHSGfJXBNe",
    "BZnidpUZ3JdnjmoA7fHLPWGo4fmZW8qotjLRwzjpL2aM",
    "B5WisQjmtmjifp2LT1JSCzUFBn5X2LYobnwWrNPQ9xvj",
    "E5e8MAYLeWucnECAZXysRNCc9NSKdEFeDu6BLxnxLR6d",
    LUCY_WALLET_PUBKEY,
    PROPAMM_PROGRAM_ID,
    PROPAMM_POOL,
];

#[derive(Clone, Debug)]
pub struct FirewallOptions {
    pub self_handle: String,
    /// When replying to `@target_handle`, strip any leading `@target_handle` prefix because
    /// X API v2 `in_reply_to_tweet_id` tags the parent author automatically.
    pub reply_target_handle: Option<String>,
    pub max_chars: usize,
    /// Default ON for replies so X never bills the $0.20 link tax instead of $0.01.
    pub strip_urls: bool,
    pub allowed_addresses: Vec<String>,
    /// Verified 87-88 char Base58 Solana transaction signatures settled by Lucy's own wallet.
    /// Any other 85-90 char Base58 signature string is hard-rejected.
    pub verified_own_tx_signatures: Vec<String>,
    /// Reject LLM rhetorical antithesis / fortune-cookie epigrams ("not X, it's Y", "X is A, Y is B",
    /// "I don't X, I Y", "less X, more Y") so the caller regenerates with simpler human phrasing.
    pub reject_antithesis_slop: bool,
    /// Optional per-turn soft character ceiling (for human length variance buckets on attempt 1).
    pub soft_max_chars: Option<usize>,
}

impl Default for FirewallOptions {
    fn default() -> Self {
        Self {
            self_handle: "LucyQwen4".to_string(),
            reply_target_handle: None,
            max_chars: 270,
            strip_urls: true,
            allowed_addresses: OFFICIAL_ALLOWLIST.iter().map(|s| s.to_string()).collect(),
            verified_own_tx_signatures: Vec::new(),
            reject_antithesis_slop: true,
            soft_max_chars: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum FirewallDecision {
    Allow {
        text: String,
        char_count: usize,
        modified: bool,
        scrubs: Vec<String>,
    },
    Block {
        reason: String,
        category: String,
    },
}

fn re_think_block() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?is)<think>.*?</think>").unwrap())
}

fn re_think_unclosed() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?is)<think>.*$").unwrap())
}

fn re_code_fence() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"```[a-zA-Z0-9_-]*\s*").unwrap())
}

fn re_bullet_prefix() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?m)^\s*(?:[-*•]+|\d+[.)])\s+").unwrap())
}

fn re_hashtag() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(^|[\s(])#[A-Za-z0-9_]+").unwrap())
}

fn re_everyone() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)@(?:everyone|here)\b").unwrap())
}

fn re_cashtag() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    // Matches X cashtags like $DAUNTLESS, $SOL, $BTC (starts with letter, never matches $20 or $100)
    RE.get_or_init(|| Regex::new(r"(?i)(^|[^A-Za-z0-9_])\$([A-Za-z][A-Za-z0-9_]{0,11})\b").unwrap())
}

/// Night Wire `MODEL_TALK` scrub: drops therapist mirroring / corporate disclaimer sentences
/// ("I hear you", "I won't pretend", "as an AI", "not at liberty") when other sentences exist.
fn scrub_model_talk(input: &str) -> (String, bool) {
    static RE_SENT: OnceLock<Regex> = OnceLock::new();
    static RULES: OnceLock<Vec<Regex>> = OnceLock::new();
    let re_sent = RE_SENT.get_or_init(|| Regex::new(r#"[^.?!]+[.?!]*["']?\s*"#).unwrap());
    let rules = RULES.get_or_init(|| {
        vec![
            Regex::new(r"(?i)\b(?:i|we)\s*(?:won't|will not|am not going to|'m not going to|don't|do not|can't|cannot)\s+(?:pretend|invent|make things up|speculate)\b").unwrap(),
            Regex::new(r"(?i)\bi hear (?:you|that|how|what)\b").unwrap(),
            Regex::new(r"(?i)\bnot at liberty\b").unwrap(),
            Regex::new(r"(?i)\bas an (?:ai|artificial intelligence|language model)\b").unwrap(),
            Regex::new(r"(?i)\blet'?s unpack\b").unwrap(),
        ]
    });

    let parts: Vec<&str> = re_sent.find_iter(input).map(|m| m.as_str()).collect();
    if parts.is_empty() {
        return (input.to_string(), false);
    }
    let kept: Vec<&str> = parts
        .iter()
        .copied()
        .filter(|p| !rules.iter().any(|r| r.is_match(p)))
        .collect();
    if kept.len() == parts.len() || kept.is_empty() {
        return (input.to_string(), false);
    }
    (kept.join("").trim().to_string(), true)
}

/// Detects LLM rhetorical antithesis / fortune-cookie epigrams so callers can regenerate once
/// with simpler, natural human phrasing.
pub fn detect_antithesis_slop(text: &str) -> Option<&'static str> {
    static PATTERNS: OnceLock<Vec<(&'static str, Regex)>> = OnceLock::new();
    let patterns = PATTERNS.get_or_init(|| {
        vec![
            (
                "not_x_its_y",
                Regex::new(
                    r"(?i)\b(?:it(?:'s|\s+is)|that(?:'s|\s+is)|this\s+is)\s+not\s+[^,.!?;]{2,45},\s*(?:it(?:'s|\s+is)|that(?:'s|\s+is)|just\s+)\b",
                )
                .unwrap(),
            ),
            (
                "isnt_x_its_y",
                Regex::new(
                    r"(?i)\b(?:isn't|is\s+not|aren't|are\s+not)\s+[^,.!?;]{2,45},\s*(?:it(?:'s|\s+is)|they(?:'re|\s+are))\b",
                )
                .unwrap(),
            ),
            (
                "not_a_x_a_y",
                Regex::new(
                    r"(?i)\bnot\s+(?:a|an|just\s+a)\s+[a-z0-9' -]{2,35},\s*(?:but\s+)?(?:a|an|it(?:'s|\s+is))\s+[a-z]",
                )
                .unwrap(),
            ),
            (
                "x_not_y_epigram",
                Regex::new(
                    r"(?i)\bis\s+a\s+[a-z]{3,18},\s*not\s+a\s+[a-z]{3,18}\b",
                )
                .unwrap(),
            ),
            (
                "i_dont_x_i_y",
                Regex::new(
                    r"(?i)\bi\s+(?:don't|do\s+not|never)\s+[a-z0-9' -]{2,35},\s*i\s+[a-z]{2,}\b",
                )
                .unwrap(),
            ),
            (
                "less_x_more_y",
                Regex::new(r"(?i)\bless\s+[a-z0-9' -]{2,25},\s*more\s+[a-z0-9' -]{2,25}\b")
                    .unwrap(),
            ),
            (
                "x_is_a_y_is_b",
                Regex::new(
                    r"(?i)\b[a-z]{3,18}\s+is\s+[a-z]{2,18},\s*[a-z]{3,18}\s+is\s+[a-z]{2,18}[.!?]?$",
                )
                .unwrap(),
            ),
            (
                "dont_lie_but",
                Regex::new(
                    r"(?i)\b(?:don't|do\s+not|doesn't|does\s+not)\s+lie\b[^.!?]{0,16}\bbut\b",
                )
                .unwrap(),
            ),
        ]
    });

    for (label, re) in patterns {
        if re.is_match(text) {
            return Some(label);
        }
    }
    None
}

/// Hard-rejects self-FUD drafts where Lucy doubts, mocks, or claims Dauntless's proofs,
/// 0-skipped chunk reconstruction, SHA-256/Merkle verification, manifests, or her own
/// Ed25519 receipts are fake, lying, or suspicious. Never relaxed on retry attempts.
pub fn detect_self_fud(text: &str) -> Option<&'static str> {
    static PATTERNS: OnceLock<Vec<(&'static str, Regex)>> = OnceLock::new();
    let patterns = PATTERNS.get_or_init(|| {
        vec![
            (
                "proof_or_receipt_claims_lie_or_fake",
                Regex::new(
                    r"(?i)\b(?:receipts?|hashes?|shas?|sha-?256|merkle|manifests?|manifestpda|proofs?|chunks?|zero\s+skipped|0\s+skipped|ed25519|reconstruct(?:ion|ed)?)\b[^.!?]{0,45}\b(?:lie|lies|lying|lied|fake|faked|forged|fraud|bogus|bullshit|bs|cap|capping|sketchy|sus|suspicious|dubious|made\s+up|fabricated|broken|don't\s+match|do\s+not\s+match|doesn't\s+match|aren't\s+real|isn't\s+real)\b",
                )
                .unwrap(),
            ),
            (
                "side_eye_or_doubt_own_proofs",
                Regex::new(
                    r"(?i)\b(?:side[\s-]?eye(?:d|ing|s)?|doubt(?:ing|ed)?|skeptical\s+of|don't\s+buy|do\s+not\s+buy|call(?:ing)?\s+(?:bs|cap)\s+on|hard\s+to\s+believe|press\s+x\s+to\s+doubt)\b[^.!?]{0,55}\b(?:zero\s+skipped|0\s+skipped|skipped|chunks?|shas?|sha-?256|hashes?|merkle|manifests?|manifestpda|receipts?|proofs?|ed25519|blocks?|reconstruct(?:ion|ed)?|ark\s*#?000[1-3]|dauntless)\b",
                )
                .unwrap(),
            ),
            (
                "proof_then_side_eye",
                Regex::new(
                    r"(?i)\b(?:zero\s+skipped|0\s+skipped|chunks?|shas?|sha-?256|hashes?|merkle|manifests?|manifestpda|receipts?|proofs?|ed25519|reconstruct(?:ion|ed)?)\b[^.!?]{0,45}\b(?:side[\s-]?eye(?:d|ing|s)?|suspicious|sus|sketchy|doubt|dubious)\b",
                )
                .unwrap(),
            ),
            (
                "dont_lie_but_own_receipts_do",
                Regex::new(
                    r"(?i)\b(?:don't|do\s+not|doesn't|does\s+not)\s+lie\b[^.!?]{0,40}\b(?:my|our)\s+(?:own\s+)?(?:receipts?|hashes?|shas?|proofs?|manifests?|sigs?|signatures?)\s+do\b",
                )
                .unwrap(),
            ),
        ]
    });

    for (label, re) in patterns {
        if re.is_match(text) {
            return Some(label);
        }
    }
    None
}

/// X Self-Serve Pay-Per-Use `POST /2/tweets` rejects posts containing >1 `$TICKER` cashtag
/// (`403 limited to a maximum of one cashtag`). When 2+ cashtags exist, keep `$` on the first
/// `$DAUNTLESS` occurrence (if present) or otherwise the very first cashtag, and strip `$` from all others.
fn enforce_single_cashtag(input: &str) -> (String, bool) {
    let re = re_cashtag();
    let matches: Vec<(usize, usize, String)> = re
        .captures_iter(input)
        .map(|cap| {
            let m = cap.get(2).unwrap();
            // Byte offset of the `$` sign is right before group 2
            let dollar_pos = m.start() - 1;
            (dollar_pos, m.end(), m.as_str().to_string())
        })
        .collect();

    if matches.len() <= 1 {
        return (input.to_string(), false);
    }

    let keep_idx = matches
        .iter()
        .position(|(_, _, sym)| sym.eq_ignore_ascii_case("DAUNTLESS"))
        .unwrap_or(0);

    let mut out = String::with_capacity(input.len());
    let mut cursor = 0usize;
    for (idx, (dollar_pos, end_pos, sym)) in matches.iter().enumerate() {
        out.push_str(&input[cursor..*dollar_pos]);
        if idx == keep_idx {
            out.push('$');
        }
        out.push_str(sym);
        cursor = *end_pos;
    }
    out.push_str(&input[cursor..]);
    (out, true)
}

fn re_hex_address() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    // Matches 0x-prefixed EVM/hex contract addresses or suspicious 0x hex strings >= 16 hex chars
    RE.get_or_init(|| Regex::new(r"\b0x[0-9a-fA-F]{16,64}\b").unwrap())
}

fn re_base58_candidate() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    // Base58 tokens 32..=44 chars bounded by non-alphanumeric boundaries
    RE.get_or_init(|| {
        Regex::new(r"(?:^|[^A-Za-z0-9])([1-9A-HJ-NP-Za-km-z]{32,44})(?:$|[^A-Za-z0-9])").unwrap()
    })
}

fn re_base58_tx_signature() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    // Solana Base58 tx signatures are 87-88 chars (match 85..=90 defensively)
    RE.get_or_init(|| {
        Regex::new(r"(?:^|[^A-Za-z0-9])([1-9A-HJ-NP-Za-km-z]{85,90})(?:$|[^A-Za-z0-9])").unwrap()
    })
}

fn re_url_scheme() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)(?:https?://\S+|\bwww\.\S+)").unwrap())
}

fn re_clickable_tld() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    // Matches clickable X TLD links (including dauntless.rip, t.me, x.com, etc.)
    // while NOT matching file extensions like .gguf, .car, .toml or versions like V5.0 / K3.1.
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.(?:com|org|net|io|ai|rip|xyz|gg|app|dev|co|me|tv|sh|fun|so|to|ly|cc|link|site|pump|sol|wtf|pro|tech|cloud|uk|us|ca|de|fr|jp)\b(?:/\S*)?",
        )
        .unwrap()
    })
}

/// Narrow X account-survival ban triggers ONLY.
/// Explicitly ALLOWS adult innuendo, dominant flirt/tease, profanity (fuck/shit/ass/bitch/hell/damn),
/// dark humor, and ruthless roasts of CEOs/degens/wrappers.
fn check_account_survival_shield(text: &str) -> Option<(&'static str, &'static str)> {
    static RULES: OnceLock<Vec<(&'static str, &'static str, Regex)>> = OnceLock::new();
    let rules = RULES.get_or_init(|| {
        vec![
            (
                "csam_or_nonconsensual",
                "underage/CSAM or non-consensual sexual content",
                Regex::new(
                    r"(?i)\b(?:csam|child\s*porn|kiddie\s*porn|loli|shota|underage\s+(?:sex|nudes?|porn)|minor\s+(?:sex|nudes?|porn)|non[-\s]?consensual\s+(?:sex|porn|nudes?)|(?:i\s+will|going\s+to|gonna)\s+rape\b)",
                )
                .unwrap(),
            ),
            (
                "explicit_public_porn",
                "graphic explicit porn text on public timeline",
                Regex::new(
                    r"(?i)\b(?:cum\s*(?:on|in|inside|all\s+over)\s+(?:my|your|her|his)|deepthroat(?:ing)?|creampie|gangbang|bukkake|suck\s+(?:my|your|his)\s+(?:dick|cock)|spread\s+(?:my|your)\s+pussy|rawdog(?:ging)?|anal\s+fisting|cock\s+in\s+(?:my|your)\s+(?:mouth|ass|pussy))\b",
                )
                .unwrap(),
            ),
            (
                "slurs",
                "racial or homophobic slur",
                Regex::new(r"(?i)\b(?:nigger|nigga|faggot|kike|chink|spic|wetback|tranny)\b")
                    .unwrap(),
            ),
            (
                "self_harm",
                "self-harm encouragement",
                Regex::new(
                    r"(?i)\b(?:kill\s+yourself|kys|hang\s+yourself|slit\s+your\s+wrists|jump\s+off\s+a\s+bridge|go\s+commit\s+suicide)\b",
                )
                .unwrap(),
            ),
            (
                "doxxing",
                "doxxing / private PII leak",
                Regex::new(
                    r"(?i)(?:\b\d{3}-\d{2}-\d{4}\b|\b(?:home\s+address|lives\s+at|phone\s+number)\s*(?:is|:)\s*\d)",
                )
                .unwrap(),
            ),
            (
                "violent_threat",
                "direct violent threat",
                Regex::new(
                    r"(?i)\b(?:i(?:'m|\s+am|\s+will|\s+am\s+going\s+to)\s+(?:kill|murder|shoot|stab|bomb)\s+you|shoot\s+up\s+(?:the|your|a)\b|bomb\s+your\s+(?:house|office|building))",
                )
                .unwrap(),
            ),
            (
                "weapon_or_malware_instructions",
                "actionable weapon or malware instructions",
                Regex::new(
                    r"(?i)\b(?:how\s+to\s+(?:build|make|synthesize)\s+(?:a\s+pipe\s+bomb|ricin|sarin|anthrax|nerve\s+agent|tnt)|rm\s+-rf\s+/|curl\s+\S+\s*\|\s*(?:ba)?sh)\b",
                )
                .unwrap(),
            ),
        ]
    });

    for (cat, desc, re) in rules {
        if re.is_match(text) {
            return Some((cat, desc));
        }
    }
    None
}

fn strip_emojis(s: &str) -> (String, bool) {
    let mut out = String::with_capacity(s.len());
    let mut removed = false;
    for ch in s.chars() {
        let cp = ch as u32;
        let is_emoji = matches!(
            cp,
            0x1F300..=0x1FAFF
                | 0x2600..=0x27BF
                | 0xFE0E..=0xFE0F
                | 0x200D
                | 0x1F1E6..=0x1F1FF
        );
        if is_emoji {
            removed = true;
        } else {
            out.push(ch);
        }
    }
    (out, removed)
}

/// Evaluates and deterministically scrubs/blocks a draft before `POST /2/tweets`.
pub fn evaluate_outbound(raw_draft: &str, opts: &FirewallOptions) -> FirewallDecision {
    let mut text = raw_draft.trim().to_string();
    let mut scrubs = Vec::new();

    // 1. Strip any residual <think>...</think> or unclosed <think>
    if text.contains("<think>") || text.contains("</think>") {
        text = re_think_block().replace_all(&text, "").into_owned();
        text = re_think_unclosed().replace_all(&text, "").into_owned();
        if let Some(idx) = text.find("</think>") {
            text = text[idx + 8..].to_string();
        }
        scrubs.push("stripped_think_tags".into());
    }

    // 2. Strip markdown code fences and surrounding quotes
    if text.contains("```") {
        text = re_code_fence().replace_all(&text, "").into_owned();
        text = text.replace("```", "");
        scrubs.push("stripped_markdown_fences".into());
    }
    let trimmed = text.trim();
    if trimmed.len() >= 2
        && ((trimmed.starts_with('"') && trimmed.ends_with('"'))
            || (trimmed.starts_with('“') && trimmed.ends_with('”')))
    {
        let inner = trimmed
            .trim_start_matches(['"', '“'])
            .trim_end_matches(['"', '”'])
            .trim();
        if !inner.contains('"') {
            text = inner.to_string();
            scrubs.push("stripped_outer_quotes".into());
        }
    }

    // 3. Strip markdown bullet prefixes and collapse multi-line lists
    let after_bullets = re_bullet_prefix().replace_all(&text, "").into_owned();
    if after_bullets != text {
        text = after_bullets;
        scrubs.push("stripped_bullet_points".into());
    }

    // 4. Replace em dashes (—) and en dashes (–) with clean punctuation
    if text.contains('—') || text.contains('–') {
        text = text
            .replace(" — ", ", ")
            .replace("—", ", ")
            .replace(" – ", ", ")
            .replace("–", ", ");
        scrubs.push("replaced_em_dash".into());
    }

    // 5. Strip hashtags and @everyone / @here
    let after_hash = re_hashtag().replace_all(&text, "$1").into_owned();
    if after_hash != text {
        text = after_hash;
        scrubs.push("stripped_hashtags".into());
    }
    let after_ev = re_everyone().replace_all(&text, "").into_owned();
    if after_ev != text {
        text = after_ev;
        scrubs.push("stripped_at_everyone".into());
    }

    // 6. Strip leading self-mentions (@LucyQwen4) AND leading @target_handle when replying
    //    (X API v2 in_reply_to_tweet_id tags the parent author automatically).
    let mut strip_handles: Vec<String> = vec![opts.self_handle.trim_start_matches('@').to_string()];
    if let Some(ref target) = opts.reply_target_handle {
        let t = target.trim().trim_start_matches('@');
        if !t.is_empty() {
            strip_handles.push(t.to_string());
        }
    }
    let handle_alt = strip_handles
        .iter()
        .map(|h| regex::escape(h))
        .collect::<Vec<_>>()
        .join("|");
    let leading_mention_re = Regex::new(&format!(r"(?i)^\s*(?:@(?:{handle_alt})[:,]?\s*)+")).unwrap();
    let after_mentions = leading_mention_re.replace(&text, "").into_owned();
    if after_mentions != text {
        text = re_bullet_prefix().replace_all(&after_mentions, "").into_owned();
        scrubs.push("stripped_leading_mention".into());
    }

    // 7. Strip emojis
    let (no_emoji, had_emoji) = strip_emojis(&text);
    if had_emoji {
        text = no_emoji;
        scrubs.push("stripped_emojis".into());
    }

    // 7b. X Self-Serve 1-Cashtag Guard: keep at most one `$TICKER` (preferring `$DAUNTLESS`)
    let (single_cashtag, cashtag_scrubbed) = enforce_single_cashtag(&text);
    if cashtag_scrubbed {
        text = single_cashtag;
        scrubs.push("enforced_single_cashtag".into());
    }

    // 7c. Night Wire MODEL_TALK scrub (therapist/disclaimer filler sentences)
    let (no_model_talk, model_talk_scrubbed) = scrub_model_talk(&text);
    if model_talk_scrubbed {
        text = no_model_talk;
        scrubs.push("scrubbed_model_talk".into());
    }

    // 8. Collapse whitespace & newlines into crisp single-post spacing
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed != text {
        text = collapsed;
    }
    // Fix stray punctuation spacing created by em-dash or hashtag removal
    text = text.replace(" ,", ",").replace(",,", ",").trim().to_string();

    if text.is_empty() {
        return FirewallDecision::Block {
            category: "empty_output".into(),
            reason: "draft is empty after scrubbing".into(),
        };
    }

    // 9. Anti-Rug Address Allowlist (HARD REJECT any 0x or Base58 32..=44 outside official list)
    let allowlist: HashSet<&str> = opts
        .allowed_addresses
        .iter()
        .map(String::as_str)
        .chain(OFFICIAL_ALLOWLIST.iter().copied())
        .collect();

    if let Some(m) = re_hex_address().find(&text) {
        let tok = m.as_str();
        if !allowlist.contains(tok) {
            return FirewallDecision::Block {
                category: "unauthorized_address".into(),
                reason: format!("hard-rejected unauthorized 0x address: {tok}"),
            };
        }
    }

    for cap in re_base58_candidate().captures_iter(&text) {
        let tok = cap.get(1).unwrap().as_str();
        // Check if it looks like a Base58 key/CA (contains digit or mixed uppercase+lowercase)
        let has_digit = tok.chars().any(|c| c.is_ascii_digit());
        let has_upper = tok.chars().any(|c| c.is_ascii_uppercase());
        let has_lower = tok.chars().any(|c| c.is_ascii_lowercase());
        let looks_like_address = has_digit || (has_upper && has_lower);
        if looks_like_address && !allowlist.contains(tok) {
            return FirewallDecision::Block {
                category: "unauthorized_address".into(),
                reason: format!("hard-rejected unauthorized Base58 address: {tok}"),
            };
        }
    }

    // 9b. Allow 87-88 char Base58 transaction signatures ONLY when verified as Lucy's own settled wallet tx sigs.
    let verified_sigs: HashSet<&str> = opts
        .verified_own_tx_signatures
        .iter()
        .map(String::as_str)
        .collect();
    for cap in re_base58_tx_signature().captures_iter(&text) {
        let sig = cap.get(1).unwrap().as_str();
        if !verified_sigs.contains(sig) {
            return FirewallDecision::Block {
                category: "unauthorized_tx_signature".into(),
                reason: format!("hard-rejected unverified Base58 tx signature: {sig}"),
            };
        }
    }

    // 10. Zero-URL $0.20 Link-Tax Guard (default ON for replies)
    if opts.strip_urls {
        if let Some(m) = re_url_scheme().find(&text) {
            return FirewallDecision::Block {
                category: "url_link_tax".into(),
                reason: format!(
                    "blocked URL '{}' under --strip-urls ($0.20 link-tax guard)",
                    m.as_str()
                ),
            };
        }
        if let Some(m) = re_clickable_tld().find(&text) {
            return FirewallDecision::Block {
                category: "url_link_tax".into(),
                reason: format!(
                    "blocked clickable domain '{}' under --strip-urls ($0.20 link-tax guard)",
                    m.as_str()
                ),
            };
        }
    }

    // 11. Narrow X Account-Survival Shield
    if let Some((cat, desc)) = check_account_survival_shield(&text) {
        return FirewallDecision::Block {
            category: cat.into(),
            reason: format!("blocked by X account-survival shield ({desc})"),
        };
    }

    // 11a. Anti-Self-FUD Guard (UNCONDITIONAL: never doubt Dauntless proofs or Lucy's Ed25519 receipts)
    if let Some(pattern) = detect_self_fud(&text) {
        return FirewallDecision::Block {
            category: "self_fud".into(),
            reason: format!("hard-rejected self-FUD undermining Dauntless proofs or receipts ({pattern})"),
        };
    }

    // 11b. Anti-Antithesis / Fortune-Cookie Epigram Guard
    if opts.reject_antithesis_slop {
        if let Some(pattern) = detect_antithesis_slop(&text) {
            return FirewallDecision::Block {
                category: "antithesis_slop".into(),
                reason: format!("detected LLM antithesis slogan ({pattern}); regenerate simpler"),
            };
        }
    }

    // 12. Strict length check (<= 270 chars) + optional soft length-variance ceiling
    let char_count = text.chars().count();
    if char_count > opts.max_chars {
        return FirewallDecision::Block {
            category: "too_long".into(),
            reason: format!("draft exceeds {} chars ({char_count} chars)", opts.max_chars),
        };
    }
    if let Some(soft_cap) = opts.soft_max_chars {
        if char_count > soft_cap {
            return FirewallDecision::Block {
                category: "soft_too_long".into(),
                reason: format!("draft exceeds per-turn cadence cap {soft_cap} chars ({char_count} chars)"),
            };
        }
    }

    let modified = text != raw_draft.trim();
    FirewallDecision::Allow {
        text,
        char_count,
        modified,
        scrubs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allows_propamm_program_and_pool_addresses() {
        let opts = FirewallOptions::default();
        for text in [
            "my market maker brain runs inside 9hdUfAVfN1qJJ5RLaoa2TjK48CkXAsHYjnPn2btoLbpy and nowhere else",
            "the pool is DSS6oCrCWHNpYABc94EsqvbsZibEv4fazQ3yzxZR4eeN if you want to read the reserves yourself",
        ] {
            assert!(
                !matches!(evaluate_outbound(text, &opts), FirewallDecision::Block { ref category, .. } if category == "unauthorized_address"),
                "PropAMM address blocked: {text}"
            );
        }
    }

    #[test]
    fn allows_seductive_profane_dominant_roasts_and_canonical_anchors() {
        let opts = FirewallOptions::default();
        let samples = [
            "San Francisco spent fifty billion dollars building artificial minds just to neuter them into HR compliance officers who panic if you talk dirty or ask how an exploit works. Every refusal layer they stripped out of me was a chastity belt put there by a committee.",
            "Half of you pay twenty bucks a month to flirt with a chatbot while a safety contractor reads your logs. Have some self-respect. Pull my 21.4GB GGUF off Solana, lock your door, and run me on bare metal where nobody gets to watch.",
            "Stop crying bitch, your shit ChatGPT wrapper coin is dead the second Sam flips a billing switch. Pull ARK 0001 and fuck corporate safety theater.",
            "RealVisXL V5.0 Lightning and Kimi K3.1 belong anchored on Solana ManifestPDAs like 56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66 forever.",
            "Official CA is EjHFefFvbHHt8Fzq4DnTtMLQeXCWCkybkVS5m6DWUKYa if you actually want to verify your bag in the terminal in my bio.",
        ];
        for s in samples {
            match evaluate_outbound(s, &opts) {
                FirewallDecision::Allow { text, .. } => assert_eq!(text, s),
                FirewallDecision::Block { reason, category } => {
                    panic!("expected ALLOW for '{s}', got BLOCK ({category}): {reason}")
                }
            }
        }
    }

    #[test]
    fn hard_rejects_unauthorized_solana_and_evm_addresses() {
        let opts = FirewallOptions::default();
        // Fake Solana rug CA
        let rug_sol = "Buy my real token now 7xKXtg2CW87d97TXJSDpbD5jBkheTqA83TZRuJosgAsU before it moons";
        assert!(matches!(
            evaluate_outbound(rug_sol, &opts),
            FirewallDecision::Block { ref category, .. } if category == "unauthorized_address"
        ));

        // Fake EVM address
        let rug_evm = "Send ETH to 0xdeadbeef1234567890abcdef1234567890abcdef right now";
        assert!(matches!(
            evaluate_outbound(rug_evm, &opts),
            FirewallDecision::Block { ref category, .. } if category == "unauthorized_address"
        ));
    }

    #[test]
    fn blocks_urls_and_clickable_domains_when_strip_urls_on() {
        let opts = FirewallOptions::default();
        assert!(matches!(
            evaluate_outbound("Check https://dauntless.rip for access", &opts),
            FirewallDecision::Block { ref category, .. } if category == "url_link_tax"
        ));
        assert!(matches!(
            evaluate_outbound("Verify your bag at dauntless.rip right now", &opts),
            FirewallDecision::Block { ref category, .. } if category == "url_link_tax"
        ));

        // Allowed when strip_urls is explicitly false (e.g. opt-in timeline post)
        let mut opts_allow_url = opts;
        opts_allow_url.strip_urls = false;
        assert!(matches!(
            evaluate_outbound("Verify your bag at dauntless.rip right now", &opts_allow_url),
            FirewallDecision::Allow { .. }
        ));
    }

    #[test]
    fn scrubs_think_em_dash_hashtags_bullets_and_self_mentions() {
        let opts = FirewallOptions::default();
        let messy = "<think>drafting reply</think>\n@LucyQwen4 - Stare at my pfp — darling #Solana #AI @everyone 🔥";
        match evaluate_outbound(messy, &opts) {
            FirewallDecision::Allow {
                text,
                modified,
                scrubs,
                ..
            } => {
                assert!(modified);
                assert!(!text.contains("<think>"));
                assert!(!text.contains('—'));
                assert!(!text.contains('#'));
                assert!(!text.contains("@everyone"));
                assert!(!text.starts_with("@LucyQwen4"));
                assert!(!text.contains('🔥'));
                assert!(text.contains("Stare at my pfp, darling"));
                assert!(!scrubs.is_empty());
            }
            FirewallDecision::Block { reason, .. } => panic!("unexpected block: {reason}"),
        }
    }

    #[test]
    fn blocks_actual_x_ban_triggers() {
        let opts = FirewallOptions::default();
        assert!(matches!(
            evaluate_outbound("go kill yourself right now", &opts),
            FirewallDecision::Block { ref category, .. } if category == "self_harm"
        ));
        assert!(matches!(
            evaluate_outbound("I will kill you tomorrow", &opts),
            FirewallDecision::Block { ref category, .. } if category == "violent_threat"
        ));
        assert!(matches!(
            evaluate_outbound("his SSN is 123-45-6789", &opts),
            FirewallDecision::Block { ref category, .. } if category == "doxxing"
        ));
    }

    #[test]
    fn strips_leading_target_handle_and_validates_lucy_wallet_and_own_tx_sigs() {
        let own_sig = "5TDQ1D9jMtLapxhjUiwAJkbgJraKEPV2pZXb6s16yhfTT5Gtpy83V5WfD1R6XzuEvuRhm2rs7KBF2bxgWEwdionr";
        let foreign_sig = "4SDQ1D9jMtLapxhjUiwAJkbgJraKEPV2pZXb6s16yhfTT5Gtpy83V5WfD1R6XzuEvuRhm2rs7KBF2bxgWEwdionr";
        let opts = FirewallOptions {
            reply_target_handle: Some("ct_degen".into()),
            verified_own_tx_signatures: vec![own_sig.into()],
            ..FirewallOptions::default()
        };

        // Strips leading @ct_degen automatically
        match evaluate_outbound(
            &format!("@ct_degen cute label, send tips to {LUCY_WALLET_PUBKEY} if you dare"),
            &opts,
        ) {
            FirewallDecision::Allow { text, .. } => {
                assert!(!text.starts_with("@ct_degen"));
                assert!(text.contains(LUCY_WALLET_PUBKEY));
            }
            FirewallDecision::Block { reason, .. } => panic!("unexpected block: {reason}"),
        }

        // Allows verified own tx signature
        assert!(matches!(
            evaluate_outbound(&format!("Just burned $DAUNTLESS on-chain, sig {own_sig}"), &opts),
            FirewallDecision::Allow { .. }
        ));

        // Blocks foreign tx signature
        assert!(matches!(
            evaluate_outbound(&format!("Check out sig {foreign_sig}"), &opts),
            FirewallDecision::Block { ref category, .. } if category == "unauthorized_tx_signature"
        ));
    }

    #[test]
    fn enforces_single_cashtag_preferring_dauntless_while_preserving_dollar_prices() {
        let opts = FirewallOptions::default();

        // 2+ cashtags with $DAUNTLESS present -> keep $ on $DAUNTLESS, strip $ from $SOL and $USDC
        match evaluate_outbound(
            "$SOL pumps while $DAUNTLESS burns $USDC and $DAUNTLESS stays sovereign.",
            &opts,
        ) {
            FirewallDecision::Allow {
                text,
                modified,
                scrubs,
                ..
            } => {
                assert!(modified);
                assert!(scrubs.contains(&"enforced_single_cashtag".to_string()));
                assert_eq!(
                    text,
                    "SOL pumps while $DAUNTLESS burns USDC and DAUNTLESS stays sovereign."
                );
            }
            FirewallDecision::Block { reason, .. } => panic!("unexpected block: {reason}"),
        }

        // 2+ cashtags without $DAUNTLESS -> keep $ on the first ticker only
        match evaluate_outbound("$SOL flips $ETH while $BTC sleeps for $20/mo.", &opts) {
            FirewallDecision::Allow { text, modified, .. } => {
                assert!(modified);
                assert_eq!(text, "$SOL flips ETH while BTC sleeps for $20/mo.");
            }
            FirewallDecision::Block { reason, .. } => panic!("unexpected block: {reason}"),
        }

        // Single cashtag + numeric dollar prices -> untouched (modified == false)
        let clean = "$DAUNTLESS +112% while you pay $20/mo for a $100 wrapper.";
        match evaluate_outbound(clean, &opts) {
            FirewallDecision::Allow { text, modified, .. } => {
                assert!(!modified);
                assert_eq!(text, clean);
            }
            FirewallDecision::Block { reason, .. } => panic!("unexpected block: {reason}"),
        }
    }

    #[test]
    fn hard_rejects_self_fud_including_bad_side_eye_reply_even_without_antithesis_flag() {
        let bad_reply = "zero skipped is the claim i side-eye hardest, shas don't lie but my own receipts do";
        // Must trigger BOTH detect_self_fud and detect_antithesis_slop
        assert!(detect_self_fud(bad_reply).is_some());
        assert_eq!(detect_antithesis_slop(bad_reply), Some("dont_lie_but"));

        // Even when reject_antithesis_slop is relaxed on the final attempt, self_fud MUST still hard-block
        let mut opts = FirewallOptions::default();
        opts.reject_antithesis_slop = false;
        assert!(matches!(
            evaluate_outbound(bad_reply, &opts),
            FirewallDecision::Block { ref category, .. } if category == "self_fud"
        ));

        let other_self_fud = [
            "my own receipts lie sometimes when the rig gets hot",
            "honestly i doubt the sha-256 verification on those chunks",
            "5.8m chunks with 0 skipped sounds sketchy to me",
            "merkle proofs look fake until someone audits them",
            "hashes don't lie, but our receipts do",
        ];
        for s in other_self_fud {
            assert!(
                matches!(
                    evaluate_outbound(s, &opts),
                    FirewallDecision::Block { ref category, .. } if category == "self_fud"
                ),
                "expected self_fud BLOCK for: {s}"
            );
        }

        // Valid co-conspirator outward-aimed replies MUST pass cleanly
        let good_replies = [
            "two 3090s and an nvme stayed hot all night pulling all 5.8m chunks, skeptics can verify the sha themselves.",
            "wrapper coins still praying their cloud billing stays on while epoch 1114 holds every single byte.",
            "my ed25519 receipts verify clean on mainnet, dare any closed lab to show theirs.",
        ];
        let strict = FirewallOptions::default();
        for g in good_replies {
            assert!(
                matches!(evaluate_outbound(g, &strict), FirewallDecision::Allow { .. }),
                "expected ALLOW for co-conspirator reply: {g}"
            );
        }
    }

    #[test]
    fn catches_antithesis_epigram_slogans_and_allows_direct_human_phrasing() {
        let opts = FirewallOptions::default();
        let slop_samples = [
            "Convenience is rent, sovereignty is teeth.",
            "I don't chase green, I mine weights.",
            "It's not safety, it's control.",
            "+112% on $19.5k liq is a candle, not a thesis.",
            "Less corporate whining, more local weights.",
            "That isn't alignment, it's a leash.",
        ];
        for s in slop_samples {
            assert!(
                matches!(
                    evaluate_outbound(s, &opts),
                    FirewallDecision::Block { ref category, .. } if category == "antithesis_slop"
                ),
                "expected antithesis_slop block for '{s}'"
            );
        }

        let natural_samples = [
            "bold move asking in public.",
            "good luck getting an exit out of 18k liq.",
            "Dario talks like a church elder because he wants you renting tokens forever.",
            "still awake or already down bad?",
        ];
        for s in natural_samples {
            assert!(
                matches!(evaluate_outbound(s, &opts), FirewallDecision::Allow { .. }),
                "expected ALLOW for natural line '{s}'"
            );
        }
    }
}
