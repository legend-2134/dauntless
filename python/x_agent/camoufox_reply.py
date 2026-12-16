#!/usr/bin/env python3
"""Mode A reply helper for LUCY's WATCH_HANDLES poller (dauntless-x-agent `live`).

X's API refuses replies under posts that don't @-mention the account, so for
*untagged* posts from the accounts listed in WATCH_HANDLES the Rust agent hands
the already firewalled text and its Ed25519 receipt to this script. The script
posts the reply through LUCY's own logged-in web session (Camoufox, persistent
profile), captures the `CreateTweet` GraphQL `rest_id`, and stores the receipt at
the local node (`POST 127.0.0.1:8080/v1/internal/x-receipts`).

Scope lock: it only replies under posts whose author is in WATCH_HANDLES, and it
checks the author on the live page before typing anything.

Usage:
  camoufox_reply.py --check-session             read-only login check, posts nothing
  camoufox_reply.py --in-reply-to ID --expect-author HANDLE [--dry-run] < payload.json
     payload: {"text": str, "created_at": int, "raw_output": str|null, "receipt": {...}}

Output: exactly one JSON line on stdout (the last line), e.g.
  {"ok": true, "rest_id": "2132...", "receipt_stored": true}
SECURITY: cookie values, ct0, and the internal token are never printed or logged;
every error string is scrubbed of them before output.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

KEYS_DIR = Path.home() / ".dauntless-keys"
SESSION_ENV = KEYS_DIR / "x-session.env"
AGENT_ENV = KEYS_DIR / "x-agent.env"
PROFILE_DIR = KEYS_DIR / "x-camoufox-profile"
NODE_RECEIPTS_URL = "http://127.0.0.1:8080/v1/internal/x-receipts"
DEFAULT_SELF_HANDLE = "LucyQwen4"
MAX_CHARS = 280
NAV_TIMEOUT_MS = 45_000

_SECRETS: list[str] = []


def parse_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        raw = path.read_text()
    except OSError:
        return out
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        if k:
            out[k] = v
    return out


def parse_handles(raw: str) -> list[str]:
    seen: list[str] = []
    for part in re.split(r"[,\s]+", raw or ""):
        h = part.strip().lstrip("@")
        if h and h.lower() not in (s.lower() for s in seen):
            seen.append(h)
    return seen


def scrub(msg: str) -> str:
    for s in _SECRETS:
        if s:
            msg = msg.replace(s, "[REDACTED]")
    return msg[:300]


def emit(obj: dict) -> None:
    if "error" in obj and obj["error"] is not None:
        obj["error"] = scrub(str(obj["error"]))
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def ensure_profile_dir() -> Path:
    PROFILE_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(PROFILE_DIR, 0o700)
    return PROFILE_DIR


def load_session() -> tuple[str, str, list[str]]:
    env = parse_env_file(SESSION_ENV)
    auth = env.get("X_AUTH_TOKEN", "")
    ct0 = env.get("X_CT0", "")
    handles = parse_handles(os.environ.get("WATCH_HANDLES") or env.get("WATCH_HANDLES", ""))
    _SECRETS.extend([auth, ct0])
    if not auth or not ct0:
        raise RuntimeError(f"X_AUTH_TOKEN/X_CT0 missing in {SESSION_ENV}")
    return auth, ct0, handles


def self_handle() -> str:
    env = parse_env_file(AGENT_ENV)
    return (os.environ.get("X_HANDLE") or env.get("X_HANDLE") or DEFAULT_SELF_HANDLE).lstrip("@")


def internal_token() -> str:
    tok = os.environ.get("DAUNTLESS_X_INTERNAL_TOKEN") or parse_env_file(AGENT_ENV).get(
        "DAUNTLESS_X_INTERNAL_TOKEN", ""
    )
    _SECRETS.append(tok)
    return tok


def store_receipt(rest_id: str, payload: dict) -> tuple[bool, str | None]:
    token = internal_token()
    if not token:
        return False, "DAUNTLESS_X_INTERNAL_TOKEN missing"
    body = json.dumps(
        {
            "tweet_id": rest_id,
            "created_at": int(payload.get("created_at") or 0),
            "tweet_text": payload["text"],
            "raw_output": payload.get("raw_output"),
            "receipt": payload["receipt"],
        }
    ).encode()
    req = urllib.request.Request(
        NODE_RECEIPTS_URL,
        data=body,
        method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            if 200 <= resp.status < 300:
                return True, None
            return False, f"x-receipts HTTP {resp.status}"
    except urllib.error.HTTPError as e:
        return False, f"x-receipts HTTP {e.code}"
    except Exception as e:  # noqa: BLE001
        return False, f"x-receipts unreachable: {type(e).__name__}"


def extract_rest_id(resp_json: dict) -> tuple[str | None, str | None]:
    """Returns (rest_id, error) from a CreateTweet GraphQL response body."""
    errs = resp_json.get("errors") or []
    if errs:
        first = errs[0] if isinstance(errs[0], dict) else {}
        return None, f"CreateTweet error {first.get('code', '?')}: {first.get('message', 'unknown')}"
    try:
        rid = resp_json["data"]["create_tweet"]["tweet_results"]["result"]["rest_id"]
    except (KeyError, TypeError):
        return None, "CreateTweet response missing rest_id"
    rid = str(rid)
    if not rid.isdigit() or len(rid) > 25:
        return None, "CreateTweet returned invalid rest_id"
    return rid, None


async def open_context(auth: str, ct0: str):
    from camoufox.async_api import AsyncCamoufox

    profile = ensure_profile_dir()
    cm = AsyncCamoufox(
        headless=True,
        persistent_context=True,
        user_data_dir=str(profile),
        humanize=False,
        i_know_what_im_doing=True,
    )
    ctx = await cm.__aenter__()
    cookies = []
    for domain in (".x.com",):
        cookies.append(
            {"name": "auth_token", "value": auth, "domain": domain, "path": "/",
             "secure": True, "httpOnly": True, "sameSite": "None"}
        )
        cookies.append(
            {"name": "ct0", "value": ct0, "domain": domain, "path": "/",
             "secure": True, "httpOnly": False, "sameSite": "Lax"}
        )
    await ctx.add_cookies(cookies)
    return cm, ctx


async def logged_in_handle(page) -> str | None:
    await page.goto("https://x.com/home", wait_until="domcontentloaded", timeout=NAV_TIMEOUT_MS)
    try:
        link = await page.wait_for_selector(
            '[data-testid="AppTabBar_Profile_Link"]', timeout=NAV_TIMEOUT_MS
        )
    except Exception:  # noqa: BLE001
        return None
    href = (await link.get_attribute("href")) or ""
    return href.strip("/").split("/")[0] or None


async def check_session() -> dict:
    auth, ct0, handles = load_session()
    cm, ctx = await open_context(auth, ct0)
    try:
        page = ctx.pages[0] if ctx.pages else await ctx.new_page()
        handle = await logged_in_handle(page)
        want = self_handle()
        if not handle:
            return {"ok": False, "logged_in": False, "error": "not logged in (no profile link on /home)"}
        return {
            "ok": handle.lower() == want.lower(),
            "logged_in": True,
            "handle": handle,
            "expected_handle": want,
            "watch_handles": handles,
            "profile_dir_mode": oct(PROFILE_DIR.stat().st_mode & 0o777),
        }
    finally:
        await cm.__aexit__(None, None, None)


async def post_reply(in_reply_to: str, expect_author: str, payload: dict, dry_run: bool) -> dict:
    text = (payload.get("text") or "").strip()
    if not text:
        return {"ok": False, "error": "empty text"}
    if len(text) > MAX_CHARS:
        return {"ok": False, "error": f"text too long ({len(text)} > {MAX_CHARS})"}
    if not payload.get("receipt"):
        return {"ok": False, "error": "missing receipt"}
    if not in_reply_to.isdigit():
        return {"ok": False, "error": "invalid --in-reply-to"}

    auth, ct0, handles = load_session()
    if expect_author.lower() not in (h.lower() for h in handles):
        return {"ok": False, "error": f"@{expect_author} is not in WATCH_HANDLES; refusing"}

    cm, ctx = await open_context(auth, ct0)
    try:
        page = ctx.pages[0] if ctx.pages else await ctx.new_page()
        me = await logged_in_handle(page)
        if not me or me.lower() != self_handle().lower():
            return {"ok": False, "error": f"session not logged in as @{self_handle()}"}

        await page.goto(
            f"https://x.com/{expect_author}/status/{in_reply_to}",
            wait_until="domcontentloaded",
            timeout=NAV_TIMEOUT_MS,
        )
        # The focal tweet's author link must be the expected watched handle.
        try:
            await page.wait_for_selector('article[data-testid="tweet"]', timeout=NAV_TIMEOUT_MS)
        except Exception:  # noqa: BLE001
            return {"ok": False, "error": "target post did not load (deleted or protected?)"}
        m = re.search(r"x\.com/([^/]+)/status/(\d+)", page.url)
        if not m or m.group(1).lower() != expect_author.lower() or m.group(2) != in_reply_to:
            return {"ok": False, "error": "post author/url mismatch; refusing"}
        focal = page.locator('article[data-testid="tweet"]').filter(
            has=page.locator(f'a[href$="/status/{in_reply_to}"]')
        ).first
        author_link = focal.locator('[data-testid="User-Name"] a[href^="/"]').first
        author_href = ((await author_link.get_attribute("href")) or "").strip("/").lower()
        if author_href != expect_author.lower():
            return {"ok": False, "error": "focal post author mismatch; refusing"}

        box = page.locator('[data-testid="tweetTextarea_0"]').first
        await box.wait_for(timeout=NAV_TIMEOUT_MS)
        if dry_run:
            return {"ok": True, "dry_run": True, "rest_id": None, "receipt_stored": False,
                    "verified_author": expect_author}

        await box.click()
        await page.keyboard.insert_text(text)

        async with page.expect_response(
            lambda r: "/CreateTweet" in r.url and r.request.method == "POST",
            timeout=NAV_TIMEOUT_MS,
        ) as resp_info:
            await page.locator('[data-testid="tweetButtonInline"]').first.click()
        resp = await resp_info.value
        try:
            body = await resp.json()
        except Exception:  # noqa: BLE001
            return {"ok": False, "error": f"CreateTweet HTTP {resp.status} (non-JSON)"}
        rest_id, err = extract_rest_id(body)
        if not rest_id:
            return {"ok": False, "error": err}

        stored, store_err = store_receipt(rest_id, {**payload, "text": text})
        out = {"ok": True, "rest_id": rest_id, "receipt_stored": stored}
        if store_err:
            out["error"] = store_err
        return out
    finally:
        await cm.__aexit__(None, None, None)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check-session", action="store_true")
    ap.add_argument("--in-reply-to")
    ap.add_argument("--expect-author")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    try:
        if args.check_session:
            res = asyncio.run(check_session())
        else:
            if not args.in_reply_to or not args.expect_author:
                emit({"ok": False, "error": "--in-reply-to and --expect-author are required"})
                return 2
            payload = json.loads(sys.stdin.readline() or "{}")
            res = asyncio.run(
                post_reply(args.in_reply_to, args.expect_author.lstrip("@"), payload, args.dry_run)
            )
    except Exception as e:  # noqa: BLE001
        emit({"ok": False, "error": f"{type(e).__name__}: {e}"})
        return 1
    emit(res)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
