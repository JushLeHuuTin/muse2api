"""Offline unit tests for chat SSE heartbeat (keepalive).

Background: a detailed video question needs >100s before the first token,
but the tunnel/proxy between the client and the server drops the connection
after ~100s with no data (measured: video question breaks at 104-105s in
both stream and non-stream mode, while a long answer with continuously
flowing tokens survives past 126s). safe_chat_stream therefore yields a
_HEARTBEAT sentinel whenever its queue stays empty for
_CHAT_HEARTBEAT_INTERVAL seconds; each streaming endpoint turns the
sentinel into an SSE comment ": ping", which standard SSE clients
(EventSource, httpx-sse, the OpenAI SDK) ignore per the SSE spec, and
non-stream joins skip it.

Run: python tests/test_chat_heartbeat.py  (no live account, browser or network)
"""
import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
HOME = tempfile.TemporaryDirectory(prefix="muse-chat-heartbeat-test-")
os.environ.update(MUSE2API_HOME=HOME.name, MUSE2API_PROFILE_ROOT=HOME.name,
                  MUSE2API_KEY="chat-heartbeat-test-key", MUSE2API_AUTO_UPDATE="0")
import app  # noqa: E402
from fastapi import Response  # noqa: E402

HB = app._HEARTBEAT


async def drain(streaming) -> list[str]:
    out = []
    async for chunk in streaming.body_iterator:
        out.append(chunk if isinstance(chunk, str) else chunk.decode())
    return out


def sse_text(lines: list[str]) -> str:
    """Join the content of data: lines, ignoring SSE comments."""
    out = []
    for line in lines:
        for part in line.split("\n"):
            if part.startswith("data: ") and "content" in part:
                try:
                    delta = json.loads(part[6:])["choices"][0]["delta"]
                    out.append(delta.get("content", ""))
                except Exception:
                    pass
    return "".join(out)


def event_datas(lines: list[str]) -> list[dict]:
    """Parse the JSON payload of every `data:` line in _sse_event output
    (each yielded string is "event: <name>\\ndata: {...}\\n\\n")."""
    out = []
    for line in lines:
        for part in line.split("\n"):
            if part.startswith("data: "):
                try:
                    out.append(json.loads(part[6:]))
                except Exception:
                    pass
    return out


class SafeChatStreamHeartbeatTests(unittest.TestCase):
    """Real safe_chat_stream consumer loop: a slow worker must produce
    heartbeat sentinels while silent, and the text must arrive intact."""

    def test_heartbeat_while_worker_silent(self):
        lock = SimpleNamespace(acquire=lambda timeout=None: True,
                               release=lambda: None)

        def slow_stream(cookies, prompt, expires, timeout, account_id=None,
                        stop_event=None, images=None, videos=None):
            time.sleep(0.3)
            yield "你好"

        fake_engine = SimpleNamespace(
            start=lambda: None,
            close_current_page=lambda: None,
            chat_stream=slow_stream)

        patches = [patch.object(app, "engine", fake_engine),
                   patch.object(app, "GEN_LOCK", lock),
                   patch.object(app, "_clear_account_proxy", lambda: None),
                   patch.object(app, "_CHAT_HEARTBEAT_INTERVAL", 0.05)]
        for p in patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in reversed(patches)])

        got = list(app.safe_chat_stream({}, "prompt", None, 30,
                                        account_id=None))
        beats = [c for c in got if c is HB]
        text = [c for c in got if c is not HB]
        self.assertEqual(text, ["你好"])
        self.assertGreaterEqual(len(beats), 2,
                                f"expected heartbeats while silent, got {got!r}")
        self.assertEqual("".join(c for c in got if c is not HB), "你好")

    def test_no_heartbeat_when_data_flows(self):
        lock = SimpleNamespace(acquire=lambda timeout=None: True,
                               release=lambda: None)
        fake_engine = SimpleNamespace(
            start=lambda: None,
            close_current_page=lambda: None,
            chat_stream=lambda *a, **k: iter(["a", "b", "c"]))

        patches = [patch.object(app, "engine", fake_engine),
                   patch.object(app, "GEN_LOCK", lock),
                   patch.object(app, "_clear_account_proxy", lambda: None),
                   patch.object(app, "_CHAT_HEARTBEAT_INTERVAL", 5.0)]
        for p in patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in reversed(patches)])

        got = list(app.safe_chat_stream({}, "prompt", None, 30,
                                        account_id=None))
        self.assertEqual(got, ["a", "b", "c"])


class _HandlerMixin:
    def setUp(self):
        app.store.accounts = []
        app.store.tasks = {}
        app.store.add_account({"hatch_sess": "x"}, "a")
        self.patches = [patch.object(app.CFG, "estimate_usage", False)]
        for p in self.patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in reversed(self.patches)])

    def _fake_stream(self, chunks):
        def fake(cookies, prompt, expires, timeout, account_id=None,
                 images=None, videos=None):
            yield from chunks
        return patch.object(app, "safe_chat_stream", side_effect=fake)


class ChatCompletionsHeartbeatTests(_HandlerMixin, unittest.TestCase):
    def test_stream_heartbeat_becomes_sse_comment(self):
        with self._fake_stream([HB, "你", HB, "有病啊"]):
            streaming = asyncio.run(app.chat_completions(
                app.ChatRequest(model="muse-spark",
                                messages=[{"role": "user", "content": "hi"}],
                                stream=True),
                Response()))
            lines = asyncio.run(drain(streaming))
        pings = [ln for ln in lines if ln == ": ping\n\n"]
        self.assertEqual(len(pings), 2)
        # No data: line may carry a heartbeat, and the text stays intact.
        self.assertNotIn("ping", "".join(
            ln for ln in lines if ln.startswith("data: ")))
        self.assertEqual(sse_text(lines), "你有病啊")
        self.assertIn("data: [DONE]", "".join(lines))

    def test_stream_tool_mode_heartbeat_kept_out_of_buffer(self):
        tool = [{"type": "function",
                 "function": {"name": "get_weather", "description": "x"}}]
        with (self._fake_stream([HB, "今天", "晴天"]),
              patch.object(app.CFG, "tool_protocol", True)):
            streaming = asyncio.run(app.chat_completions(
                app.ChatRequest(model="muse-spark",
                                messages=[{"role": "user", "content": "hi"}],
                                stream=True, tools=tool),
                Response()))
            lines = asyncio.run(drain(streaming))
        self.assertEqual([ln for ln in lines if ln == ": ping\n\n"],
                         [": ping\n\n"])
        self.assertEqual(sse_text(lines), "今天晴天")

    def test_non_stream_skips_heartbeat(self):
        with self._fake_stream([HB, "你好", HB]):
            body = asyncio.run(app.chat_completions(
                app.ChatRequest(model="muse-spark",
                                messages=[{"role": "user", "content": "hi"}]),
                Response()))
        self.assertEqual(body["choices"][0]["message"]["content"], "你好")


class ResponsesHeartbeatTests(_HandlerMixin, unittest.TestCase):
    def test_stream_heartbeat_kept_out_of_full_text(self):
        with self._fake_stream([HB, "hello", HB]):
            streaming = asyncio.run(app.responses_api(
                app.ResponsesRequest(input="hi", stream=True), Response()))
            lines = asyncio.run(drain(streaming))
        self.assertIn(": ping\n\n", lines)
        done = [d for d in event_datas(lines)
                if d.get("type") == "response.output_text.done"]
        self.assertEqual(len(done), 1)
        self.assertEqual(done[0]["text"], "hello")

    def test_non_stream_skips_heartbeat(self):
        with self._fake_stream([HB, "hello"]):
            body = asyncio.run(app.responses_api(
                app.ResponsesRequest(input="hi"), Response()))
        self.assertEqual(body["output"][0]["content"][0]["text"], "hello")


class AnthropicMessagesHeartbeatTests(_HandlerMixin, unittest.TestCase):
    def test_stream_heartbeat_becomes_sse_comment(self):
        with self._fake_stream([HB, "hi"]):
            streaming = asyncio.run(app.anthropic_messages(
                app.AnthropicMessagesRequest(
                    messages=[{"role": "user", "content": "hi"}],
                    stream=True),
                Response()))
            lines = asyncio.run(drain(streaming))
        self.assertIn(": ping\n\n", lines)
        deltas = "".join(
            d["delta"]["text"] for d in event_datas(lines)
            if d.get("type") == "content_block_delta")
        self.assertEqual(deltas, "hi")

    def test_non_stream_skips_heartbeat(self):
        with self._fake_stream([HB, "hi"]):
            body = asyncio.run(app.anthropic_messages(
                app.AnthropicMessagesRequest(
                    messages=[{"role": "user", "content": "hi"}]),
                Response()))
        self.assertEqual(body["content"][0]["text"], "hi")


if __name__ == "__main__":
    unittest.main(verbosity=2)
