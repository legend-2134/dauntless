"""Offline tests for camoufox_reply.py (no browser, no network)."""
import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camoufox_reply as cr  # noqa: E402


class PureHelpers(unittest.TestCase):
    def test_parse_handles(self):
        self.assertEqual(cr.parse_handles("DauntlessLLM, @solanazaplabs ,dauntlessllm"),
                         ["DauntlessLLM", "solanazaplabs"])
        self.assertEqual(cr.parse_handles(""), [])

    def test_extract_rest_id(self):
        ok = {"data": {"create_tweet": {"tweet_results": {"result": {"rest_id": "2132940861235204501"}}}}}
        self.assertEqual(cr.extract_rest_id(ok), ("2132940861235204501", None))
        rid, err = cr.extract_rest_id({"errors": [{"code": 226, "message": "automated"}]})
        self.assertIsNone(rid)
        self.assertIn("226", err)
        self.assertEqual(cr.extract_rest_id({"data": {}})[0], None)
        bad = {"data": {"create_tweet": {"tweet_results": {"result": {"rest_id": "12x"}}}}}
        self.assertIsNone(cr.extract_rest_id(bad)[0])

    def test_scrub_redacts_secrets(self):
        cr._SECRETS[:] = ["sekrit-cookie-value"]
        self.assertEqual(cr.scrub("boom sekrit-cookie-value end"), "boom [REDACTED] end")
        cr._SECRETS[:] = []


class ScopeLock(unittest.TestCase):
    def test_refuses_author_outside_watch_handles_without_launching_browser(self):
        with tempfile.TemporaryDirectory() as d:
            env = Path(d) / "x-session.env"
            env.write_text("WATCH_HANDLES=DauntlessLLM\nX_AUTH_TOKEN=a1\nX_CT0=c1\n")
            orig = cr.SESSION_ENV
            cr.SESSION_ENV = env
            try:
                async def boom(*_a, **_k):
                    raise AssertionError("browser must not launch")
                orig_open = cr.open_context
                cr.open_context = boom
                payload = {"text": "dry aside", "receipt": {"x": 1}}
                res = asyncio.run(cr.post_reply("123", "randomperson", payload, False))
                self.assertFalse(res["ok"])
                self.assertIn("not in WATCH_HANDLES", res["error"])
            finally:
                cr.SESSION_ENV = orig
                cr.open_context = orig_open
                cr._SECRETS[:] = []

    def test_validates_payload_before_anything(self):
        res = asyncio.run(cr.post_reply("123", "DauntlessLLM", {"text": "", "receipt": {}}, False))
        self.assertEqual(res, {"ok": False, "error": "empty text"})
        res = asyncio.run(cr.post_reply("123", "DauntlessLLM", {"text": "x" * 281, "receipt": {"a": 1}}, False))
        self.assertIn("too long", res["error"])
        res = asyncio.run(cr.post_reply("12a", "DauntlessLLM", {"text": "hi", "receipt": {"a": 1}}, False))
        self.assertIn("in-reply-to", res["error"])

    def test_emit_scrubs_error(self):
        import io, contextlib
        cr._SECRETS[:] = ["ct0-secret"]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cr.emit({"ok": False, "error": "failed with ct0-secret"})
        cr._SECRETS[:] = []
        self.assertNotIn("ct0-secret", buf.getvalue())
        self.assertEqual(json.loads(buf.getvalue())["error"], "failed with [REDACTED]")


if __name__ == "__main__":
    unittest.main()
