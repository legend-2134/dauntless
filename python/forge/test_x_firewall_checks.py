"""Mirrors the Rust firewall tests for `detect_self_fud` and the single-cashtag rule."""

from __future__ import annotations

from x_firewall_checks import cashtags, check_post, count_cashtags, detect_self_fud, enforce_single_cashtag


def test_self_fud_rust_cases_block() -> None:
    bad_reply = "zero skipped is the claim i side-eye hardest, shas don't lie but my own receipts do"
    assert detect_self_fud(bad_reply) is not None
    for s in [
        "my own receipts lie sometimes when the rig gets hot",
        "honestly i doubt the sha-256 verification on those chunks",
        "5.8m chunks with 0 skipped sounds sketchy to me",
        "merkle proofs look fake until someone audits them",
        "hashes don't lie, but our receipts do",
    ]:
        assert detect_self_fud(s) is not None, s


def test_self_fud_labels_follow_rust_order() -> None:
    assert detect_self_fud("my own receipts lie sometimes") == "proof_or_receipt_claims_lie_or_fake"
    assert detect_self_fud("honestly i doubt the sha-256 verification") == "side_eye_or_doubt_own_proofs"
    assert detect_self_fud("the merkle root looks sus") == "proof_or_receipt_claims_lie_or_fake"
    # "hashes ... lie" already hits the first pattern, exactly as in Rust (first match wins).
    assert detect_self_fud("hashes don't lie, but our receipts do") == "proof_or_receipt_claims_lie_or_fake"
    assert detect_self_fud("the chain doesn't lie, our own sigs do") == "dont_lie_but_own_receipts_do"


def test_self_fud_rust_good_replies_pass() -> None:
    for g in [
        "two 3090s and an nvme stayed hot all night pulling all 5.8m chunks, skeptics can verify the sha themselves.",
        "wrapper coins still praying their cloud billing stays on while epoch 1114 holds every single byte.",
        "my ed25519 receipts verify clean on mainnet, dare any closed lab to show theirs.",
    ]:
        assert detect_self_fud(g) is None, g


def test_cashtag_pattern_matches_rust_cases() -> None:
    out, changed = enforce_single_cashtag("$SOL pumps while $DAUNTLESS burns $USDC and $DAUNTLESS stays sovereign.")
    assert changed
    assert out == "SOL pumps while $DAUNTLESS burns USDC and DAUNTLESS stays sovereign."
    out, changed = enforce_single_cashtag("$SOL flips $ETH while $BTC sleeps for $20/mo.")
    assert changed and out == "$SOL flips ETH while BTC sleeps for $20/mo."
    clean = "$DAUNTLESS +112% while you pay $20/mo for a $100 wrapper."
    assert enforce_single_cashtag(clean) == (clean, False)
    assert cashtags(clean) == ["DAUNTLESS"]
    assert count_cashtags("price$SOL") == 0  # needs a non-word char (or start) before `$`
    assert count_cashtags("($SOL)") == 1


def test_check_post() -> None:
    assert check_post("Generation 2 is staged. $DAUNTLESS") == []
    assert check_post("$SOL and $DAUNTLESS") == ["cashtags:2"]
    assert check_post("the chunks look sketchy")[0].startswith("self_fud:")
