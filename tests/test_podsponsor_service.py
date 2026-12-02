import json
import subprocess
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from podsponsor import get_audio_duration
from podsponsor_abs import CUT, SUMMARY, Episode, file_digest
from podsponsor_media import (
    ReviewRequired, SUMMARY_START, WhisperUnavailable, analyze, episode_providers, original_description, select_cuts,
    summary_content,
)
from podsponsor_queue import Queue, identity_groups
from podsponsor_service import Service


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

    def item(self, podcast):
        return {"media": {"tags": self.tags}}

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
        self.service = Service(SimpleNamespace(data={"service": settings}, llm_providers=[], min_ad_duration=8.0), self.api)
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
        with patch("podsponsor_service.transcribe", side_effect=WhisperUnavailable("offline")):
            self.service.work(self.job())
        self.assertEqual(self.queue.status(False, True)["state"], "Whisper bekleniyor")
        self.assertIsNone(self.job())
        self.assertEqual(file_digest(self.api.entry.path), digest)
