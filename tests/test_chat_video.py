"""Offline unit tests for chat video (video_url attachments in chat).

Covers the video-chat endpoint: POST /v1/chat/completions with video_url
parts must attach the video to the web chat composer before sending
(engine._attach_images, same mechanism as image-generation reference videos)
instead of flattening them to the literal "[视频]" text — and the first-token
wait must be relaxed for video (video understanding is slow to start:
a simple question about an 11s clip took ~33s for the first token, a
timestamped subtitle question exceeds the 40s text timeout).

Spike evidence (live, codespace, 2026-12-09): the 11s Chinese-skit clip
attached through the vision path returned a correct description of the
video content ("几个女生用低机位围着一个戴眼…"), proving the composer
accepts video and the model watches it. The detailed subtitle prompt then
hit "等待助手首字响应超时" (502) — the 40s deadline, not a video refusal.

Run: python tests/test_chat_video.py  (no live account, browser or network)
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
HOME = tempfile.TemporaryDirectory(prefix="muse-chat-video-test-")
os.environ.update(MUSE2API_HOME=HOME.name, MUSE2API_PROFILE_ROOT=HOME.name,
                  MUSE2API_KEY="chat-video-test-key", MUSE2API_AUTO_UPDATE="0")
import app  # noqa: E402
from app import MuseGenerationError  # noqa: E402
from engine import MuseEngine  # noqa: E402
from fastapi import Response  # noqa: E402

VID1 = "data:video/mp4;base64,AAAAIGZ0eXBtcDQ0AAAA"
VID2 = "data:video/webm;base64,GkXfo59ChoEBQveBAULygQRC84EIQoKEd2VibQ"
IMG1 = "data:image/jpeg;base64,/9j/4AAQAAAAA"
PROMPT = "列出视频中出现的所有中文字幕和时间。"

REPLY = ["你", "有病啊"]


async def drain(streaming) -> list[str]:
    out = []
    async for chunk in streaming.body_iterator:
        out.append(chunk if isinstance(chunk, str) else chunk.decode())
    return out


class ChatVideosExtractionTests(unittest.TestCase):
    def test_no_videos_text_only(self):
        msgs = [app.ChatMessage(role="user", content="hello")]
        self.assertEqual(app._chat_videos(msgs), [])

    def test_single_data_url(self):
        msgs = [app.ChatMessage(role="user", content=[
            {"type": "text", "text": PROMPT},
            {"type": "video_url", "video_url": {"url": VID1}}])]
        self.assertEqual(app._chat_videos(msgs), [VID1])

    def test_multiple_videos_keep_order(self):
        msgs = [app.ChatMessage(role="user", content=[
            {"type": "video_url", "video_url": {"url": VID1}},
            {"type": "text", "text": "and"},
            {"type": "video_url", "video_url": {"url": VID2}}])]
        self.assertEqual(app._chat_videos(msgs), [VID1, VID2])

    def test_video_url_plain_string_form(self):
        msgs = [app.ChatMessage(role="user", content=[
            {"type": "video_url", "video_url": VID1}])]
        self.assertEqual(app._chat_videos(msgs), [VID1])

    def test_non_video_parts_ignored(self):
        msgs = [app.ChatMessage(role="user", content=[
            {"type": "text", "text": "hi"},
            {"type": "image_url", "image_url": {"url": IMG1}},
            {"type": "video_url", "video_url": {"url": "  "}},
            {"type": "video_url", "video_url": {}}])]
        self.assertEqual(app._chat_videos(msgs), [])

    def test_content_text_video_placeholder(self):
        msgs = [app.ChatMessage(role="user", content=[
            {"type": "text", "text": "看这个"},
            {"type": "video_url", "video_url": {"url": VID1}}])]
        self.assertIn("[视频]", app.build_chat_prompt(msgs))


class ChatCompletionsVideoTests(unittest.TestCase):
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

    def test_non_stream_passes_videos_through(self):
        body = asyncio.run(app.chat_completions(
            self._req([{"type": "text", "text": PROMPT},
                       {"type": "video_url", "video_url": {"url": VID1}}]),
            Response()))
        self.assertEqual(self.captured["videos"], [VID1])
        self.assertEqual(self.captured["images"], [])
        self.assertEqual(body["choices"][0]["message"]["content"],
                         "".join(REPLY))
        # The prompt still carries the "[视频]" marker (now truthful: the
        # video really is attached), so downstream text stays the same shape.
        self.assertIn("[视频]", self.captured["prompt"])

    def test_stream_passes_videos_through(self):
        streaming = asyncio.run(app.chat_completions(
            self._req([{"type": "video_url", "video_url": {"url": VID1}},
                       {"type": "video_url", "video_url": {"url": VID2}}],
                      stream=True),
            Response()))
        asyncio.run(drain(streaming))
        self.assertEqual(self.captured["videos"], [VID1, VID2])

    def test_text_only_passes_empty_lists(self):
        asyncio.run(app.chat_completions(self._req("hello"), Response()))
        self.assertEqual(self.captured["videos"], [])
        self.assertEqual(self.captured["images"], [])

    def test_images_and_videos_both_passed_through(self):
        asyncio.run(app.chat_completions(
            self._req([{"type": "image_url", "image_url": {"url": IMG1}},
                       {"type": "video_url", "video_url": {"url": VID1}}]),
            Response()))
        self.assertEqual(self.captured["images"], [IMG1])
        self.assertEqual(self.captured["videos"], [VID1])


class EngineChatStreamVideoTests(unittest.TestCase):
    """chat_stream must attach videos AFTER reset_thread and BEFORE _send,
    delete the attachment temp dir when the stream ends, and relax the
    first-token wait to 150s for video (40s otherwise)."""

    def _engine(self, attach_result="ok", stub_after_send=False):
        eng = object.__new__(MuseEngine)
        eng.cfg = SimpleNamespace(chat_timeout=300)
        eng.calls = []
        eng.attach_result = attach_result
        eng.after_send_kwargs = None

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

        def attach(media):
            eng.calls.append(("attach", list(media)))
            if eng.attach_result == "fail":
                raise MuseGenerationError("找不到上传控件，已停止生成")
            d = tempfile.mkdtemp(prefix="muse-video-test-")
            eng.tmpdir = d
            return {"dir": d, "hashes": set()}

        def after_send(prompt, base_agent, base_text, timeout, stop_event,
                       first_token_timeout=40.0):
            eng.after_send_kwargs = {"first_token_timeout": first_token_timeout}
            yield "你有病啊"

        eng.ensure_page = ensure_page
        eng.reset_thread = reset_thread
        eng._poll_chat = poll
        eng._send = send
        eng._attach_images = attach
        if stub_after_send:
            eng._chat_stream_after_send = after_send
        return eng

    def test_attach_video_before_send_and_tmpdir_cleaned(self):
        eng = self._engine()
        out = list(eng.chat_stream({}, "prompt", None, 30, videos=[VID1]))
        self.assertEqual(out, ["你有病啊"])
        self.assertEqual(eng.calls[:5],
                         ["ensure_page", "reset_thread", "poll",
                          ("attach", [VID1]), "send"])
        self.assertFalse(os.path.exists(eng.tmpdir))

    def test_images_and_videos_attached_in_one_call(self):
        eng = self._engine()
        list(eng.chat_stream({}, "prompt", None, 30,
                             images=[IMG1], videos=[VID1]))
        self.assertIn(("attach", [IMG1, VID1]), eng.calls)

    def test_text_only_no_attach(self):
        eng = self._engine()
        out = list(eng.chat_stream({}, "prompt", None, 30))
        self.assertEqual(out, ["你有病啊"])
        self.assertTrue(all(c != "attach" and
                            (not isinstance(c, tuple) or c[0] != "attach")
                            for c in eng.calls))

    def test_video_relaxes_first_token_timeout(self):
        eng = self._engine(stub_after_send=True)
        list(eng.chat_stream({}, "prompt", None, 30, videos=[VID1]))
        self.assertEqual(eng.after_send_kwargs,
                         {"first_token_timeout": 150.0})

    def test_text_and_images_keep_40s_first_token_timeout(self):
        eng = self._engine(stub_after_send=True)
        list(eng.chat_stream({}, "prompt", None, 30, images=[IMG1]))
        self.assertEqual(eng.after_send_kwargs,
                         {"first_token_timeout": 40.0})
        eng2 = self._engine(stub_after_send=True)
        list(eng2.chat_stream({}, "prompt", None, 30))
        self.assertEqual(eng2.after_send_kwargs,
                         {"first_token_timeout": 40.0})

    def test_attach_failure_is_loud_not_silent_text_fallback(self):
        eng = self._engine(attach_result="fail")
        with self.assertRaises(MuseGenerationError):
            list(eng.chat_stream({}, "prompt", None, 30, videos=[VID1]))
        self.assertNotIn("send", eng.calls)


if __name__ == "__main__":
    unittest.main(verbosity=2)
