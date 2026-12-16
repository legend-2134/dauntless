#!/usr/bin/env python3
"""
Faithful ports of two outbound-post checks from `crates/dauntless-x-agent/src/firewall.rs`:

- `detect_self_fud`: hard-rejects drafts that doubt or mock Dauntless's own proofs / receipts;
- `re_cashtag` / `count_cashtags` / `enforce_single_cashtag`: X allows at most one `$TICKER`.

The patterns are copied verbatim from the Rust source. Rust `regex` and Python `re` agree on
these constructs (`(?i)`, `\\b` on str is Unicode-aware in both, `[^.!?]{0,n}`).
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

RE_CASHTAG = re.compile(r"(?i)(^|[^A-Za-z0-9_])\$([A-Za-z][A-Za-z0-9_]{0,11})\b")

SELF_FUD_PATTERNS: List[Tuple[str, "re.Pattern[str]"]] = [
    (
        "proof_or_receipt_claims_lie_or_fake",
        re.compile(
            r"(?i)\b(?:receipts?|hashes?|shas?|sha-?256|merkle|manifests?|manifestpda|proofs?|chunks?|zero\s+skipped|0\s+skipped|ed25519|reconstruct(?:ion|ed)?)\b[^.!?]{0,45}\b(?:lie|lies|lying|lied|fake|faked|forged|fraud|bogus|bullshit|bs|cap|capping|sketchy|sus|suspicious|dubious|made\s+up|fabricated|broken|don't\s+match|do\s+not\s+match|doesn't\s+match|aren't\s+real|isn't\s+real)\b"
        ),
    ),
    (
        "side_eye_or_doubt_own_proofs",
        re.compile(
            r"(?i)\b(?:side[\s-]?eye(?:d|ing|s)?|doubt(?:ing|ed)?|skeptical\s+of|don't\s+buy|do\s+not\s+buy|call(?:ing)?\s+(?:bs|cap)\s+on|hard\s+to\s+believe|press\s+x\s+to\s+doubt)\b[^.!?]{0,55}\b(?:zero\s+skipped|0\s+skipped|skipped|chunks?|shas?|sha-?256|hashes?|merkle|manifests?|manifestpda|receipts?|proofs?|ed25519|blocks?|reconstruct(?:ion|ed)?|ark\s*#?000[1-3]|dauntless)\b"
        ),
    ),
    (
        "proof_then_side_eye",
        re.compile(
            r"(?i)\b(?:zero\s+skipped|0\s+skipped|chunks?|shas?|sha-?256|hashes?|merkle|manifests?|manifestpda|receipts?|proofs?|ed25519|reconstruct(?:ion|ed)?)\b[^.!?]{0,45}\b(?:side[\s-]?eye(?:d|ing|s)?|suspicious|sus|sketchy|doubt|dubious)\b"
        ),
    ),
    (
        "dont_lie_but_own_receipts_do",
        re.compile(
            r"(?i)\b(?:don't|do\s+not|doesn't|does\s+not)\s+lie\b[^.!?]{0,40}\b(?:my|our)\s+(?:own\s+)?(?:receipts?|hashes?|shas?|proofs?|manifests?|sigs?|signatures?)\s+do\b"
        ),
    ),
]


def detect_self_fud(text: str) -> Optional[str]:
    """Returns the first matching pattern label (Rust order), or None."""
    for label, rx in SELF_FUD_PATTERNS:
        if rx.search(text):
            return label
    return None


def cashtags(text: str) -> List[str]:
    """Ticker symbols matched by `re_cashtag` (group 2), in order."""
    return [m.group(2) for m in RE_CASHTAG.finditer(text)]


def count_cashtags(text: str) -> int:
    return len(cashtags(text))


def enforce_single_cashtag(text: str) -> Tuple[str, bool]:
    """Port of the Rust scrub: keep `$` on the first `$DAUNTLESS` (else the first cashtag)."""
    matches = [(m.start(2) - 1, m.end(2), m.group(2)) for m in RE_CASHTAG.finditer(text)]
    if len(matches) <= 1:
        return text, False
    keep = next((i for i, (_, _, sym) in enumerate(matches) if sym.lower() == "dauntless"), 0)
    out = []
    cursor = 0
    for i, (dollar, end, sym) in enumerate(matches):
        out.append(text[cursor:dollar])
        if i == keep:
            out.append("$")
        out.append(sym)
        cursor = end
    out.append(text[cursor:])
    return "".join(out), True


def check_post(text: str) -> List[str]:
    """Problems that block an outward post under these two checks (empty list = pass)."""
    problems = []
    fud = detect_self_fud(text)
    if fud:
        problems.append(f"self_fud:{fud}")
    n = count_cashtags(text)
    if n > 1:
        problems.append(f"cashtags:{n}")
    return problems
