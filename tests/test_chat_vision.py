"""Offline unit tests for chat vision (image_url attachments in chat).

Covers the Batch 0 fix: POST /v1/chat/completions with image_url parts must
attach the images to the web chat composer before sending (engine._attach_images,
same mechanism as image-generation reference images) instead of flattening
them to the literal "[图片]" text.

Run: python tests/test_chat_vision.py  (no live account, browser or network)
"""
import asyncio
import os
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
HOME = tempfile.TemporaryDirectory(prefix="muse-chat-vision-test-")
os.environ.update(MUSE2API_HOME=HOME.name, MUSE2API_PROFILE_ROOT=HOME.name,
                  MUSE2API_KEY="chat-vision-test-key", MUSE2API_AUTO_UPDATE="0")
import app  # noqa: E402
from app import MuseGenerationError  # noqa: E402
from engine import MuseEngine  # noqa: E402
from fastapi import Response  # noqa: E402

IMG1 = "data:image/jpeg;base64,/9j/4AAQAAAAA"
IMG2 = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="
PROMPT = "What text is in this image?"

REPLY = ["你", "有病啊"]


async def drain(streaming) -> list[str]:
    out = []
    async for chunk in streaming.body_iterator:
        out.append(chunk if isinstance(chunk, str) else chunk.decode())
    return out


class ChatImagesExtractionTests(unittest.TestCase):
    def test_no_images_text_only(self):
        msgs = [app.ChatMessage(role="user", content="hello")]
        self.assertEqual(app._chat_images(msgs), [])

    def test_single_data_url(self):
        msgs = [app.ChatMessage(role="user", content=[
            {"type": "text", "text": PROMPT},
            {"type": "image_url", "image_url": {"url": IMG1}}])]
        self.assertEqual(app._chat_images(msgs), [IMG1])

    def test_multiple_images_keep_order(self):
        msgs = [app.ChatMessage(role="user", content=[
            {"type": "image_url", "image_url": {"url": IMG1}},
            {"type": "text", "text": "and"},
            {"type": "image_url", "image_url": {"url": IMG2}}])]
        self.assertEqual(app._chat_images(msgs), [IMG1, IMG2])

    def test_image_url_plain_string_form(self):
        msgs = [app.ChatMessage(role="user", content=[
            {"type": "image_url", "image_url": IMG1}])]
        self.assertEqual(app._chat_images(msgs), [IMG1])

    def test_non_image_parts_ignored(self):
        msgs = [app.ChatMessage(role="user", content=[
            {"type": "text", "text": "hi"},
            {"type": "input_text", "text": "hi"},
            {"type": "image_url", "image_url": {"url": "  "}},
            {"type": "image_url", "image_url": {}}])]
        self.assertEqual(app._chat_images(msgs), [])


class ChatCompletionsVisionTests(unittest.TestCase):
    def setUp(self):
        app.store.accounts = []
        app.store.tasks = {}
        app.store.add_account({"hatch_sess": "x"}, "a")
        self.captured = {}

        def fake_stream(cookies, prompt, expires, timeout, account_id=None,
                        images=None, videos=None):
            self.captured["prompt"] = prompt
            self.captured["images"] = images
            self.captured["videos"] = videos
            yield from REPLY

        self.patches = [patch.object(app, "safe_chat_stream",
                                     side_effect=fake_stream),
                        patch.object(app.CFG, "estimate_usage", False)]
        for p in self.patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in reversed(self.patches)])

    def _req(self, content, stream=False):
        return app.ChatRequest(model="muse-spark",
                               messages=[{"role": "user", "content": content}],
                               stream=stream)

    def test_non_stream_passes_images_through(self):
        body = asyncio.run(app.chat_completions(
            self._req([{"type": "text", "text": PROMPT},
                       {"type": "image_url", "image_url": {"url": IMG1}}]),
            Response()))
        self.assertEqual(self.captured["images"], [IMG1])
        self.assertEqual(body["choices"][0]["message"]["content"],
                         "".join(REPLY))
        # The prompt still carries the "[图片]" marker (now truthful: the
        # image really is attached), so downstream text stays the same shape.
        self.assertIn("[图片]", self.captured["prompt"])

    def test_stream_passes_images_through(self):
        streaming = asyncio.run(app.chat_completions(
            self._req([{"type": "image_url", "image_url": {"url": IMG1}},
                       {"type": "image_url", "image_url": {"url": IMG2}}],
                      stream=True),
            Response()))
        asyncio.run(drain(streaming))
        self.assertEqual(self.captured["images"], [IMG1, IMG2])

    def test_text_only_passes_empty_list(self):
        asyncio.run(app.chat_completions(self._req("hello"), Response()))
        self.assertEqual(self.captured["images"], [])
        self.assertEqual(self.captured["videos"], [])


class EngineChatStreamVisionTests(unittest.TestCase):
    """chat_stream must attach images AFTER reset_thread and BEFORE _send,
    and must delete the attachment temp dir when the stream ends."""

    def _engine(self, attach_result="ok"):
        eng = object.__new__(MuseEngine)
        eng.cfg = SimpleNamespace(chat_timeout=300)
        eng.calls = []
        eng.attach_result = attach_result

        def ensure_page(cookies, expires=None, account_id=None):
            eng.calls.append("ensure_page")

        def reset_thread(for_chat=False):
            eng.calls.append("reset_thread")

        def poll():
            eng.calls.append("poll")
            # Baseline call (before _send) sees an empty thread; later calls
            # see the assistant reply. Returning the reply as the baseline
            # would make chat_stream wait for the first token forever.
            if len([c for c in eng.calls if c == "poll"]) == 1:
                return (0, "", False)
            return (1, "你有病啊", False)

        def send(prompt):
            eng.calls.append("send")

        def attach(images):
            eng.calls.append("attach")
            if eng.attach_result == "fail":
                raise MuseGenerationError("找不到上传控件，已停止生成")
            d = tempfile.mkdtemp(prefix="muse-vision-test-")
            eng.tmpdir = d
            return {"dir": d, "hashes": set()}

        eng.ensure_page = ensure_page
        eng.reset_thread = reset_thread
        eng._poll_chat = poll
        eng._send = send
        eng._attach_images = attach
        return eng

    def test_attach_before_send_and_tmpdir_cleaned(self):
        eng = self._engine()
        out = list(eng.chat_stream({}, "prompt", None, 30, images=[IMG1]))
        self.assertEqual(out, ["你有病啊"])
        self.assertEqual(eng.calls[:5],
                         ["ensure_page", "reset_thread", "poll", "attach",
                          "send"])
        self.assertFalse(os.path.exists(eng.tmpdir))

    def test_text_only_no_attach(self):
        eng = self._engine()
        out = list(eng.chat_stream({}, "prompt", None, 30))
        self.assertEqual(out, ["你有病啊"])
        self.assertNotIn("attach", eng.calls)

    def test_attach_failure_is_loud_not_silent_text_fallback(self):
        eng = self._engine(attach_result="fail")
        with self.assertRaises(MuseGenerationError):
            list(eng.chat_stream({}, "prompt", None, 30, images=[IMG1]))
        self.assertNotIn("send", eng.calls)


if __name__ == "__main__":
    unittest.main(verbosity=2)
