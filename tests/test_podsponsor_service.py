import json
import sqlite3
import subprocess
import tempfile
import time
import unittest
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
from openai import APIConnectionError, APIStatusError

from podsponsor import get_audio_duration
from podsponsor_abs import BOTH, CUT, SUMMARY, Episode, file_digest, has_tag
from podsponsor_media import (
    LLMUnavailable, ReviewRequired, SUMMARY_START, WhisperUnavailable, analyze, clean_transcript, completion,
    episode_providers, original_description, select_cuts, summary_content,
)
from podsponsor_queue import Queue, identity_groups
from podsponsor_service import MAX_ERRORS, POLL_SECONDS, RETRY_WAIT_SECONDS, Service, error_message, in_schedule


def episode(path, id="first", guid="guid", url="https://example.org/audio", added=None):
    return Episode("podcast", id, id, "<p>Özgün</p>", path, guid, url,
                   added if added is not None else time.time(), 20.0)


class Library:
    def __init__(self, entry, tags):
        self.entry = entry
        self.tags = tags
        self.scan_error = False
        self.patch_error = False
        self.patch_calls = 0
        self.scan_calls = 0
        self.duplicate_library_files = False

    def item(self, podcast):
        files = [{"metadata": {"path": str(self.entry.path)}}]
        if self.duplicate_library_files:
            files.append({"metadata": {"path": str(self.entry.path)}})
        return {"media": {"tags": self.tags}, "libraryFiles": files}

    def episodes(self, item):
        return [self.entry]

    def scan(self, podcast):
        self.scan_calls += 1
        if self.scan_error:
            raise RuntimeError("scan failed")
        self.entry = replace(self.entry, duration=get_audio_duration(self.entry.path))

    def update_description(self, target, description):
        self.patch_calls += 1
        self.entry = replace(self.entry, description=description)
        if self.patch_error:
            raise RuntimeError("response lost")


class QueueTests(unittest.TestCase):
    def test_saved_aliases_duplicate_review_and_priority(self):
        queue = Queue(":memory:")
        self.addCleanup(queue.close)
        path = Path("/episode.mp3")
        old = episode(path, added=1)
        current = episode(path.with_name("new.mp3"), "new", "new-guid", "new-url")
        queue.observe([([old, current], True, True)])
        self.assertEqual(queue.pending(True)["episode"], "new")
        changed = replace(old, id="renamed", path=Path("/renamed.mp3"))
        queue.observe([([changed, current], True, True)])
        self.assertEqual(queue.db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0], 2)
        queue.observe([([changed, old, current], True, True)])
        self.assertEqual(queue.status(False, True)["review_count"], 1)
        self.assertEqual(len(identity_groups([old, changed, current])), 2)
        queue.observe([([changed], True, True)])
        self.assertEqual(queue.pending(True)["episode"], "renamed")
        self.assertIsNone(queue.pending(False))
        self.assertEqual(queue.status(False, True)["oldest_new_seconds"], 0)

    def test_title_is_not_identity_and_path_fallback_needs_missing_feed_fields(self):
        first = episode(Path("/same.mp3"))
        self.assertFalse(first.matches(replace(first, id="extra", path=Path("/other.mp3"),
                                               guid="other", url="other")))
        self.assertTrue(first.matches(replace(first, id="extra", guid="", url="other")))

    def test_feedless_copy_of_feed_episode_is_held_for_review(self):
        queue = Queue(":memory:")
        self.addCleanup(queue.close)
        fed = episode(Path("/fed.mp3"), added=1)
        copy = episode(Path("/fed (copy).mp3"), "copy", "", "", added=2)
        copy = replace(copy, title=fed.title + " ✂")
        self.assertTrue(fed.matches(copy))
        queue.observe([([fed, copy], True, True)])
        self.assertEqual(queue.status(False, True)["review_count"], 1)
        self.assertIsNone(queue.pending(True))
        queue.observe([([fed], True, True)])
        self.assertEqual(queue.pending(True)["episode"], fed.id)

    def test_bridge_between_historical_jobs_is_held_for_review(self):
        queue = Queue(":memory:")
        self.addCleanup(queue.close)
        first = episode(Path("/first.mp3"))
        second = episode(Path("/second.mp3"), "second", "second-guid", "second-url")
        queue.observe([([first, second], True, False)])
        queue.observe([([replace(first, url=second.url)], True, False)])
        self.assertIsNone(queue.pending(True))

    def test_schema_migration_adds_errors_and_published_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "queue.sqlite"
            with sqlite3.connect(db_path) as conn:
                conn.executescript("""
                    CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                    CREATE TABLE jobs (
                        id INTEGER PRIMARY KEY, podcast TEXT NOT NULL, episode TEXT NOT NULL,
                        title TEXT NOT NULL, path TEXT NOT NULL, rss_missing INTEGER NOT NULL,
                        archive INTEGER NOT NULL, discovered REAL NOT NULL,
                        want_cut INTEGER NOT NULL DEFAULT 0, want_summary INTEGER NOT NULL DEFAULT 0,
                        cut_done INTEGER NOT NULL DEFAULT 0, summary_done INTEGER NOT NULL DEFAULT 0,
                        wake REAL NOT NULL DEFAULT 0, status TEXT NOT NULL DEFAULT '',
                        review TEXT NOT NULL DEFAULT '', checkpoint TEXT NOT NULL DEFAULT '{}'
                    );
                """)
            queue = Queue(db_path)
            self.addCleanup(queue.close)
            columns = {row["name"] for row in queue.db.execute("PRAGMA table_info(jobs)")}
            self.assertIn("errors", columns)
            self.assertIn("published", columns)

    def test_pending_orders_newest_first(self):
        queue = Queue(":memory:")
        self.addCleanup(queue.close)
        oldest = replace(episode(Path("/a.mp3"), "a", "g1", "u1", added=1), published=100)
        newest = replace(episode(Path("/b.mp3"), "b", "g2", "u2", added=1), published=300)
        middle = replace(episode(Path("/c.mp3"), "c", "g3", "u3", added=1), published=200)
        queue.observe([([oldest, newest, middle], False, True)])
        self.assertEqual(queue.pending(True)["episode"], "b")
        queue.checkpoint(queue.pending(True)["id"], {}, summary_done=True)
        self.assertEqual(queue.pending(True)["episode"], "c")
        queue.checkpoint(queue.pending(True)["id"], {}, summary_done=True)
        self.assertEqual(queue.pending(True)["episode"], "a")

    def test_retry_clears_single_job_and_all(self):
        queue = Queue(":memory:")
        self.addCleanup(queue.close)
        first = episode(Path("/a.mp3"), "a", "g1", "u1")
        second = episode(Path("/b.mp3"), "b", "g2", "u2")
        queue.observe([([first, second], False, True)])
        with queue.db:
            queue.db.execute("UPDATE jobs SET review='bozuk', errors=3 WHERE episode='a'")
            queue.db.execute("UPDATE jobs SET status='error', wake=9999999999, errors=2 WHERE episode='b'")
            queue.set_meta("worker_error", "hata")
        job_a = queue.db.execute("SELECT id FROM jobs WHERE episode='a'").fetchone()["id"]
        self.assertEqual(queue.retry(str(job_a)), 1)
        row_a = queue.db.execute("SELECT review, status, wake, errors FROM jobs WHERE id=?", (job_a,)).fetchone()
        self.assertEqual((row_a["review"], row_a["status"], row_a["wake"], row_a["errors"]), ("", "", 0, 0))
        self.assertEqual(queue.meta("worker_error"), "")
        self.assertEqual(queue.retry("all"), 1)
        row_b = queue.db.execute("SELECT status, wake, errors FROM jobs WHERE episode='b'").fetchone()
        self.assertEqual((row_b["status"], row_b["wake"], row_b["errors"]), ("", 0, 0))
        with self.assertRaises(ValueError):
            queue.retry("9999")

    def test_schedule_window_and_paused_status(self):
        self.assertTrue(in_schedule(None, datetime(2026, 12, 2, 14, 0)))
        self.assertTrue(in_schedule({"start": "01:00", "end": "08:00"}, datetime(2026, 12, 2, 3, 30)))
        self.assertFalse(in_schedule({"start": "01:00", "end": "08:00"}, datetime(2026, 12, 2, 13, 0)))
        self.assertTrue(in_schedule({"start": "23:00", "end": "07:00"}, datetime(2026, 12, 2, 23, 30)))
        self.assertTrue(in_schedule({"start": "23:00", "end": "07:00"}, datetime(2026, 12, 2, 6, 59)))
        self.assertFalse(in_schedule({"start": "23:00", "end": "07:00"}, datetime(2026, 12, 2, 12, 0)))
        queue = Queue(":memory:")
        self.addCleanup(queue.close)
        queue.observe([([episode(Path("/a.mp3"))], False, True)])
        self.assertEqual(queue.status(False, True, in_window=True)["state"], "Kuyrukta")
        self.assertEqual(queue.status(False, True, in_window=False)["state"], "Kuyruk bekletiliyor")


class MediaTests(unittest.TestCase):
    def test_episode_scoped_provider_stays_with_approved_podcasts(self):
        cloud = {"model": "cloud", "podcast_ids": ["approved"]}
        local = {"model": "local"}
        config = SimpleNamespace(llm_providers=[cloud, local])
        self.assertEqual(episode_providers(config, "approved"), [cloud, local])
        self.assertEqual(episode_providers(config, "another"), [local])

    def test_single_call_returns_ads_and_summary(self):
        segments = [{"start": 0, "end": 20, "text": "Sponsor"}, {"start": 20, "end": 60, "text": "Bölüm"}]
        summary = {"overview": "Özet", "takeaways": [], "references": []}
        ad = {"start_index": 0, "end_index": 0, "start_word": None, "end_word": None, "confidence": .95}
        with patch("podsponsor_media.completion", return_value=({"ads": [ad], "summary": summary}, {})) as call:
            cuts, value, _ = analyze([], "Başlık", "Açıklama", segments, find_ads=True, summarize=True,
                                     duration=60, min_ad_duration=8)
        self.assertEqual((cuts, value), ([(0, 20)], summary))
        _, system, payload, schema = call.call_args.args
        self.assertEqual(schema["json_schema"]["schema"]["required"], ["ads", "summary"])
        self.assertIn("ADVERTISEMENTS", system)
        self.assertIn("SUMMARY", system)
        self.assertEqual(payload["transcript"][0][4], "Sponsor")

    def test_summary_only_call_has_no_ad_task(self):
        with patch("podsponsor_media.completion",
                   return_value=({"summary": {"overview": "", "takeaways": [], "references": []}}, {})) as call:
            cuts, _, _ = analyze([], "Başlık", "", ["Bölüm"], find_ads=False, summarize=True)
        _, system, payload, schema = call.call_args.args
        self.assertEqual(cuts, [])
        self.assertEqual(schema["json_schema"]["schema"]["required"], ["summary"])
        self.assertNotIn("ADVERTISEMENTS", system)
        self.assertEqual(payload["transcript"], ["Bölüm"])

    def test_summary_follows_the_configured_language(self):
        value = {"overview": "o", "takeaways": ["t"], "references": ["r"]}
        with patch("podsponsor_media.completion", return_value=({"summary": value}, {})) as call:
            analyze([], "Title", "", ["Text"], find_ads=False, summarize=True, language="German")
        self.assertIn("written in German", call.call_args.args[1])
        self.assertIn("## Key takeaways", summary_content(value, "", "German")[0])
        self.assertIn("## Akılda kalacak noktalar", summary_content(value, "", "Turkish")[0])

    def test_thresholds_and_jingle(self):
        segments = [{"start": 0, "end": 20}]
        ad = {"start_index": 0, "end_index": 0, "start_word": None, "end_word": None, "confidence": .80}
        match = {"start": 0, "end": 20, "kind": "jingle"}
        self.assertEqual(select_cuts([ad], segments, [match], 50, 8), [])
        self.assertEqual(select_cuts([ad], segments, [match | {"kind": "ad"}], 50, 8), [(0, 20)])
        self.assertEqual(select_cuts([ad | {"confidence": .90}], segments, [], 50, 8), [(0, 20)])
        self.assertEqual(select_cuts([ad | {"start_word": 0, "confidence": .90}], segments, [], 50, 8), [(0, 20)])
        with self.assertRaises(ReviewRequired):
            select_cuts([ad | {"confidence": .90}], segments, [], 30, 8)

    def test_summary_block_replaces_itself_and_escapes_generated_html(self):
        summary = {"overview": "<script>", "takeaways": ["madde"], "references": []}
        original = "<p>Özgün açıklama</p>"
        markdown, description = summary_content(summary, original)
        self.assertIn("<script>", markdown)
        self.assertIn("&lt;script&gt;", description)
        self.assertEqual(original_description(description), original)
        self.assertEqual(summary_content(summary, original_description(description))[1], description)

    def test_missing_word_timestamps_fall_back_to_segment_bounds(self):
        segments = [{
            "start": 10.0, "end": 25.0, "text": "2026 reklam bitti",
            "words": [{"word": "2026"}, {"word": "reklam", "start": 12.0, "end": 18.0}, {"word": "bitti"}],
        }]
        ad = {"start_index": 0, "end_index": 0, "start_word": 0, "end_word": 2, "confidence": 0.95}
        self.assertEqual(select_cuts([ad], segments, [], 60.0, 8.0), [(10.0, 25.0)])
        cleaned = clean_transcript(segments, [(12.0, 18.0)])
        self.assertEqual(cleaned, [])
        partial = [{
            "start": 0.0, "end": 30.0, "text": "giriş reklam çıkış",
            "words": [
                {"word": "giriş", "start": 0.0, "end": 5.0},
                {"word": "reklam"},
                {"word": "çıkış", "start": 20.0, "end": 30.0},
            ],
        }]
        self.assertEqual(clean_transcript(partial, [(10.0, 15.0)]), ["giriş çıkış"])

    def test_completion_classifies_unavailable_vs_bad_output(self):
        provider = {"base_url": "http://127.0.0.1:11234/v1", "model": "qwen", "api_key": "x"}
        request = httpx.Request("POST", "http://127.0.0.1:11234/v1/chat/completions")
        conn_err = APIConnectionError(request=request)
        with patch("podsponsor_media.OpenAI") as client_cls:
            client_cls.return_value.__enter__.return_value.chat.completions.create.side_effect = conn_err
            with self.assertRaises(LLMUnavailable):
                completion([provider], "sys", {}, {})

        resp_400 = httpx.Response(400, request=request, text="No models loaded")
        not_loaded = APIStatusError("No models loaded", response=resp_400, body=None)
        with patch("podsponsor_media.OpenAI") as client_cls:
            client_cls.return_value.__enter__.return_value.chat.completions.create.side_effect = not_loaded
            with self.assertRaises(LLMUnavailable):
                completion([provider], "sys", {}, {})

        bad_choice = SimpleNamespace(choices=[SimpleNamespace(finish_reason="length", message=SimpleNamespace(content=""))])
        with patch("podsponsor_media.OpenAI") as client_cls:
            client_cls.return_value.__enter__.return_value.chat.completions.create.return_value = bad_choice
            with self.assertRaises(RuntimeError):
                completion([provider], "sys", {}, {})

    def test_completion_forwards_sampling_options_and_falls_back(self):
        primary = {
            "base_url": "http://127.0.0.1:11234/v1",
            "model": "qwen/qwen3.8-27b",
            "api_key": "x",
            "temperature": 0.6,
            "top_p": 0.95,
            "presence_penalty": 1.2,
            "max_tokens": 16384,
            "reasoning_effort": "low",
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        }
        fallback = {"base_url": "https://openrouter.ai/api/v1", "model": "deepseek", "api_key": "y"}
        bad_choice = SimpleNamespace(choices=[SimpleNamespace(finish_reason="length", message=SimpleNamespace(content=""))])
        good_choice = SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content='{"ok": true}'))],
            model_dump=lambda: {"usage": {"prompt_tokens": 100, "completion_tokens": 20}},
        )
        with patch("podsponsor_media.OpenAI") as client_cls:
            create = client_cls.return_value.__enter__.return_value.chat.completions.create
            create.side_effect = [bad_choice, good_choice]
            result, stats = completion([primary, fallback], "sys", {"a": 1}, {"type": "json_object"})
        self.assertEqual(result, {"ok": True})
        self.assertEqual(stats["model"], "deepseek")
        first_call = create.call_args_list[0].kwargs
        self.assertEqual(first_call["temperature"], 0.6)
        self.assertEqual(first_call["top_p"], 0.95)
        self.assertEqual(first_call["presence_penalty"], 1.2)
        self.assertEqual(first_call["max_tokens"], 16384)
        self.assertEqual(first_call["reasoning_effort"], "low")
        self.assertEqual(first_call["extra_body"], {"chat_template_kwargs": {"enable_thinking": False}})
        second_call = create.call_args_list[1].kwargs
        self.assertEqual(second_call["temperature"], 0)
        self.assertNotIn("top_p", second_call)

    def test_error_message_formats_key_error_and_empty_messages(self):
        self.assertEqual(error_message(KeyError("start")), "KeyError: 'start'")
        self.assertEqual(error_message(TimeoutError()), "TimeoutError")
        self.assertEqual(error_message(ValueError("bozuk")), "bozuk")


class RestartTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        root = Path(workspace.name)
        library = root / "library"
        library.mkdir()
        path = library / "episode.mp3"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=20",
                        str(path)], check=True)
        self.api = Library(episode(path), [CUT, SUMMARY])
        settings = {"state_dir": str(root), "staging_dir": str(root / "staging"),
                    "library_roots": [str(library)], "whisper": {}}
        self.service = Service(SimpleNamespace(data={"service": settings}, llm_providers=[], min_ad_duration=8.0, summary_lang="Turkish"), self.api)
        self.service.staging.mkdir()
        (root / "summaries").mkdir()
        self.db = root / "queue.sqlite"
        self.queue = Queue(self.db)
        self.addCleanup(self.queue.close)
        self.queue.observe([([self.api.entry], True, True)])
        self.segments = [{"start": 0, "end": 8, "text": "Reklam"},
                         {"start": 8, "end": 19, "text": "Bölüm"}]
        self.summary = {"overview": "Özet", "takeaways": ["Madde"], "references": []}
        hints = patch("podsponsor_service.ad_hints", return_value=(set(), []))
        hints.start()
        self.addCleanup(hints.stop)

    def analysis(self):
        def fake(providers, title, description, segments, *, find_ads, summarize, **kwargs):
            return ([(0, 8)] if find_ads else []), (self.summary if summarize else None), {}
        return patch("podsponsor_service.analyze", side_effect=fake)

    def job(self):
        return self.queue.pending(True)

    def test_scan_error_and_lost_patch_response_resume_only_remaining_work(self):
        self.api.scan_error = True
        with patch("podsponsor_service.transcribe", return_value=self.segments) as whisper, \
                self.analysis() as analyze:
            with self.assertRaisesRegex(RuntimeError, "scan failed"):
                self.service.process(self.queue, self.job())
            digest = file_digest(self.api.entry.path)
            self.api.scan_error = False
            self.api.patch_error = True
            with self.assertRaisesRegex(RuntimeError, "response lost"):
                self.service.process(self.queue, self.job())
            self.service.process(self.queue, self.job())
            whisper.assert_called_once()
            analyze.assert_called_once()
            self.assertTrue(analyze.call_args.kwargs["find_ads"])
            self.assertTrue(analyze.call_args.kwargs["summarize"])
            self.assertEqual(self.api.patch_calls, 1)
            self.assertEqual(self.api.scan_calls, 2)
            self.assertEqual(self.api.entry.description.count(SUMMARY_START), 1)
            self.assertEqual(file_digest(self.api.entry.path), digest)
            self.assertIsNone(self.job())

    def test_interruption_between_replace_and_checkpoint(self):
        saved = self.queue.checkpoint

        def crash(job, payload, **kwargs):
            if "scan" in payload:
                raise RuntimeError("process interrupted")
            saved(job, payload, **kwargs)

        with patch("podsponsor_service.transcribe", return_value=self.segments), \
                self.analysis() as analyze, \
                patch.object(self.queue, "checkpoint", side_effect=crash):
            with self.assertRaisesRegex(RuntimeError, "process interrupted"):
                self.service.process(self.queue, self.job())
            digest = file_digest(self.api.entry.path)
            self.assertIn("swap", json.loads(self.job()["checkpoint"]))
        with self.analysis() as again:
            self.service.process(self.queue, self.job())
        analyze.assert_called_once()
        again.assert_not_called()
        self.assertEqual(file_digest(self.api.entry.path), digest)
        self.assertIsNone(self.job())

    def test_summary_only_preserves_audio(self):
        self.api.tags = [SUMMARY]
        self.queue.observe([([self.api.entry], False, True)])
        digest = file_digest(self.api.entry.path)
        with patch("podsponsor_service.transcribe", return_value=self.segments), \
                self.analysis() as analyze:
            self.service.process(self.queue, self.job())
        analyze.assert_called_once()
        self.assertFalse(analyze.call_args.kwargs["find_ads"])
        self.assertEqual(file_digest(self.api.entry.path), digest)

    def test_whisper_outage_keeps_episode_queued(self):
        digest = file_digest(self.api.entry.path)
        before = time.time()
        with patch("podsponsor_service.transcribe", side_effect=WhisperUnavailable("offline")):
            self.service.work(self.job())
        self.assertEqual(self.queue.status(False, True)["state"], "Whisper bekleniyor")
        row = self.queue.db.execute("SELECT errors, wake, review FROM jobs").fetchone()
        self.assertEqual(row["errors"], 0)
        self.assertEqual(row["review"], "")
        self.assertGreaterEqual(row["wake"], before + RETRY_WAIT_SECONDS - 5)
        self.assertIsNone(self.job())
        self.assertEqual(file_digest(self.api.entry.path), digest)

    def test_llm_outage_keeps_episode_queued_without_incrementing_errors(self):
        before = time.time()
        with patch("podsponsor_service.transcribe", return_value=self.segments), \
                patch("podsponsor_service.analyze", side_effect=LLMUnavailable("model not loaded")):
            self.service.work(self.job())
        self.assertEqual(self.queue.status(False, True)["state"], "LLM bekleniyor")
        row = self.queue.db.execute("SELECT errors, wake, review FROM jobs").fetchone()
        self.assertEqual(row["errors"], 0)
        self.assertEqual(row["review"], "")
        self.assertGreaterEqual(row["wake"], before + RETRY_WAIT_SECONDS - 5)
        self.assertIsNone(self.job())

    def test_persistent_error_backs_off_and_moves_to_review(self):
        with patch("podsponsor_service.transcribe", return_value=self.segments), \
                patch("podsponsor_service.analyze", side_effect=ValueError("LLM reklam sınırı geçersiz")):
            for attempt in range(1, MAX_ERRORS + 1):
                with self.queue.db:
                    self.queue.db.execute("UPDATE jobs SET wake=0")
                before = time.time()
                self.service.work(self.job())
                row = self.queue.db.execute("SELECT errors, status, wake, review FROM jobs").fetchone()
                self.assertEqual(row["errors"], attempt)
                if attempt < MAX_ERRORS:
                    self.assertEqual(row["status"], "error")
                    self.assertEqual(row["review"], "")
                    expected_delay = POLL_SECONDS * (2 ** (attempt - 1))
                    self.assertGreaterEqual(row["wake"], before + expected_delay - 5)
                else:
                    self.assertEqual(row["status"], "")
                    self.assertEqual(row["wake"], 0)
                    self.assertEqual(row["review"], "LLM reklam sınırı geçersiz")
                    self.assertEqual(self.queue.meta("worker_error"), "")
        self.assertIsNone(self.job())
        self.assertEqual(self.queue.status(False, True)["review_count"], 1)

    def test_error_count_resets_on_success(self):
        with patch("podsponsor_service.transcribe", return_value=self.segments), \
                patch("podsponsor_service.analyze", side_effect=ValueError("geçici hata")):
            self.service.work(self.job())
            with self.queue.db:
                self.queue.db.execute("UPDATE jobs SET wake=0")
            self.service.work(self.job())
        self.assertEqual(self.queue.db.execute("SELECT errors FROM jobs").fetchone()["errors"], 2)
        with self.queue.db:
            self.queue.db.execute("UPDATE jobs SET wake=0")
        with self.analysis():
            self.service.work(self.job())
        self.assertEqual(self.queue.db.execute("SELECT errors FROM jobs").fetchone()["errors"], 0)
        self.assertIsNone(self.job())

    def test_finish_scan_detects_duplicate_library_files(self):
        self.api.duplicate_library_files = True
        with patch("podsponsor_service.transcribe", return_value=self.segments), self.analysis():
            self.service.work(self.job())
        row = self.queue.db.execute("SELECT id, review, checkpoint FROM jobs").fetchone()
        self.assertEqual(row["review"], "Audiobookshelf dosya listesinde çift girdi")
        self.assertIn("scan", json.loads(row["checkpoint"]))
        self.api.duplicate_library_files = False
        self.queue.retry(str(row["id"]))
        with self.analysis() as again:
            self.service.work(self.job())
        again.assert_not_called()
        self.assertIsNone(self.job())

    def test_tunnel_is_open_only_while_a_job_runs(self):
        self.service.settings["archive"] = True
        events = []
        with patch.object(self.service, "snapshot", return_value=[([self.api.entry], True, True)]), \
                patch.object(self.service, "ensure_tunnel", side_effect=lambda: events.append("open")), \
                patch.object(self.service, "close_tunnel", side_effect=lambda: events.append("close")), \
                patch("podsponsor_service.transcribe",
                      side_effect=lambda *a, **k: events.append("work") or self.segments), \
                self.analysis(), patch("podsponsor_service.time.sleep"):
            self.service.run(once=False, service_mode=False)
        self.assertEqual((events[0], events[1], events[-1]), ("open", "work", "close"))

    def test_close_tunnel_kills_a_stuck_process(self):
        tunnel = MagicMock()
        tunnel.poll.return_value = None
        tunnel.wait.side_effect = [subprocess.TimeoutExpired("ssh", 5), 0]
        self.service.tunnel = tunnel
        self.service.close_tunnel()
        tunnel.kill.assert_called_once()
        self.assertIsNone(self.service.tunnel)

    def test_manual_mode_ignores_schedule_logs_verbose_and_exits_when_empty(self):
        self.service.settings["archive"] = True
        self.service.settings["schedule"] = {"start": "02:00", "end": "08:00"}
        with patch("podsponsor_service.in_schedule", return_value=False), \
                patch.object(self.service, "snapshot", return_value=[([self.api.entry], True, True)]), \
                patch("podsponsor_service.transcribe", return_value=self.segments), \
                self.analysis(), \
                patch("podsponsor_service.time.sleep"), \
                self.assertLogs("podsponsor_service", level="INFO") as logs:
            self.service.run(once=False, service_mode=False)
        self.assertIsNone(self.job())
        joined = "\n".join(logs.output)
        self.assertIn("Başlıyor", joined)
        self.assertIn("podcast — first (yayın:", joined)
        self.assertIn("Transkript hazır", joined)
        self.assertIn("Özet (yazıldı)", joined)
        self.assertIn("Tamamlandı", joined)
        self.assertIn("Manuel çalışma tamamlandı", joined)

    def test_manual_mode_takes_over_and_restarts_background_service(self):
        lock_file = (self.service.state / "worker.lock").open("a")
        self.addCleanup(lock_file.close)
        import fcntl
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def fake_stop():
            fcntl.flock(lock_file, fcntl.LOCK_UN)
            return True

        with patch("podsponsor_service.stop_background_service", side_effect=fake_stop) as stop_mock, \
                patch("podsponsor_service.start_background_service") as start_mock, \
                patch.object(self.service, "snapshot", return_value=[]):
            self.service.run(once=False, service_mode=False)
        stop_mock.assert_called_once()
        start_mock.assert_called_once()

    def test_combined_podsponsor_tag_enables_cut_and_summary(self):
        self.assertTrue(has_tag([BOTH], CUT))
        self.assertTrue(has_tag([BOTH], SUMMARY))
        self.assertTrue(has_tag([CUT], CUT))
        self.assertFalse(has_tag([CUT], SUMMARY))
        self.assertTrue(has_tag([SUMMARY], SUMMARY))
        self.assertFalse(has_tag([SUMMARY], CUT))
        self.api.tags = [BOTH]
        with patch("podsponsor_service.transcribe", return_value=self.segments), self.analysis() as call:
            self.service.process(self.queue, self.job())
        call.assert_called_once()
        self.assertTrue(call.call_args.kwargs["find_ads"])
        self.assertTrue(call.call_args.kwargs["summarize"])
        self.assertIsNone(self.job())
