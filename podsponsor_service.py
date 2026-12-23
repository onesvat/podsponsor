"""Run the Audiobookshelf integration on the host that owns the media files."""
import argparse
import concurrent.futures
import fcntl
import json
import logging
import math
import os
import socket
import stat
import subprocess
import time
from datetime import datetime
from pathlib import Path

import httpx

from podsponsor import PodsponsorConfig, get_audio_duration
from podsponsor_abs import Audiobookshelf, CUT, SUMMARY, file_digest, file_version, has_tag, sync_directory
from podsponsor_media import (
    LLMUnavailable, ReviewRequired, WhisperUnavailable, ad_hints, analyze, clean_transcript, episode_providers,
    legacy_corpus, legacy_transcript, original_description, render_clean, summary_content, transcribe, write_markdown,
)
from podsponsor_queue import Queue, identity_groups
from podsponsor_youtube import DEFAULT_INTERVAL_HOURS, resolve_target_dir, sync_playlists

logger = logging.getLogger(__name__)
POLL_SECONDS = 300
HEARTBEAT_SECONDS = 60
RETRY_WAIT_SECONDS = 300
MAX_ERRORS = 3


class EpisodeChanged(Exception):
    pass


class Service:
    def __init__(self, config, abs_api):
        self.config = config
        self.settings = config.data["service"]
        self.abs = abs_api
        self.state = Path(self.settings["state_dir"]).expanduser()
        self.staging = Path(self.settings["staging_dir"]).expanduser().resolve()
        self.library_roots = [Path(root).expanduser().resolve() for root in self.settings["library_roots"]]
        if any(self.staging.is_relative_to(root) for root in self.library_roots):
            raise ValueError("Geçici dizin Audiobookshelf kütüphanesi dışında olmalı")

    def youtube_tag_targets(self):
        youtube = self.settings.get("youtube") or {}
        playlists = [entry for entry in (youtube.get("playlists") or []) if entry.get("enabled", True)]
        if not playlists:
            return {}
        library_root = Path(youtube.get("library_root") or self.library_roots[0]).expanduser().resolve()
        targets = {}
        for playlist in playlists:
            tags = list(playlist.get("tags") or [])
            if tags:
                targets[resolve_target_dir(library_root, playlist["folder"])] = tags
        return targets

    def sync_youtube(self):
        youtube = self.settings.get("youtube") or {}
        if not youtube.get("playlists"):
            return {"downloaded": 0, "scanned": False, "tagged": [], "errors": []}
        return sync_playlists(youtube, self.library_roots, self.staging, self.state, abs_api=self.abs)

    def snapshot(self):
        tag_targets = self.youtube_tag_targets()
        for item in self.abs.podcasts():
            tags = list(item["media"]["tags"])
            if tag_targets:
                item_dir = self.abs.item_path(item)
                wanted = tag_targets.get(item_dir) if item_dir is not None else None
                if wanted:
                    missing = [tag for tag in wanted if tag not in tags]
                    if missing:
                        tags.extend(missing)
                        self.abs.update_tags(item["id"], tags)
                        logger.info("Audiobookshelf etiketleri eklendi (%s): %s", item_dir.name, ", ".join(missing))
            tag_set = set(tags)
            yield list(self.abs.episodes(item)), has_tag(tag_set, CUT), has_tag(tag_set, SUMMARY)

    def refresh(self, episode, tag=None):
        item = self.abs.item(episode.podcast)
        matches = [found for found in self.abs.episodes(item) if episode.matches(found)]
        if len(matches) > 1:
            raise ReviewRequired(f"Yinelenen kayıt: {episode.title}")
        if len(matches) != 1 or not episode.same_record(matches[0]):
            raise ReviewRequired(f"Bölüm kaydı değişti: {episode.title}")
        if tag and not has_tag(item["media"]["tags"], tag):
            raise EpisodeChanged(f"{tag} etiketi kaldırıldı")
        return matches[0]

    def load_episode(self, job):
        item = self.abs.item(job["podcast"])
        tags = item["media"]["tags"]
        podcast_title = ((item.get("media") or {}).get("metadata") or {}).get("title") or job["podcast"]
        episodes = list(self.abs.episodes(item))
        episode = next((ep for ep in episodes if ep.id == job["episode"]), None)
        if episode is None or str(episode.path) != job["path"]:
            raise EpisodeChanged("Kuyruktaki bölüm değişti")
        if sum(episode.matches(other) for other in episodes) > 1:
            raise ReviewRequired(f"Yinelenen kayıt: {episode.title}")
        return episode, tags, episodes, podcast_title

    def make_swap(self, queue, job, episode, checkpoint, duration, cuts, input_version):
        path = episode.path
        if not any(path.is_relative_to(root) for root in self.library_roots):
            raise ReviewRequired("Dosya yapılandırılmış kütüphane köklerinde değil")
        if self.staging.stat().st_dev != path.stat().st_dev:
            raise ReviewRequired("Geçici dizin ve MP3 farklı disklerde")
        target = self.staging / f'episode-{job["id"]}.mp3'
        try:
            expected = render_clean(path, target, duration, cuts)
            info = path.stat()
            os.chmod(target, stat.S_IMODE(info.st_mode))
            if target.stat().st_gid != info.st_gid:
                os.chown(target, -1, info.st_gid)
            with target.open("rb") as staged:
                os.fsync(staged.fileno())
            sync_directory(self.staging)
            source_digest = file_digest(path)
            if file_version(path) != input_version:
                raise ReviewRequired("Ses dosyası hazırlık sırasında değişti")
            checkpoint["swap"] = {"source": source_digest, "target": file_digest(target),
                                  "duration": expected, "cuts": cuts, "episode": episode.id,
                                  "path": str(path), "guid": episode.guid, "url": episode.url}
            queue.checkpoint(job["id"], checkpoint)
        finally:
            if "swap" not in checkpoint:
                target.unlink(missing_ok=True)

    def finish_swap(self, queue, job, episode, checkpoint):
        swap = checkpoint["swap"]
        path = episode.path
        if (swap["episode"], swap["path"], swap["guid"], swap["url"]) != (
                episode.id, str(path), episode.guid, episode.url):
            raise ReviewRequired("Hazırlanan kesimin bölüm kimliği değişti")
        target = self.staging / f'episode-{job["id"]}.mp3'
        version = file_version(path)
        current = file_digest(path)
        if current == swap["source"]:
            try:
                self.refresh(episode, CUT)
            except EpisodeChanged:
                target.unlink(missing_ok=True)
                checkpoint.pop("swap")
                queue.checkpoint(job["id"], checkpoint)
                raise
            if not target.is_file():
                # The source survived, so a lost staged file can be rebuilt.
                checkpoint.pop("swap")
                queue.checkpoint(job["id"], checkpoint)
                raise EpisodeChanged("Geçici MP3 tekrar hazırlanacak")
            if file_digest(target) != swap["target"] or file_version(path) != version:
                raise ReviewRequired("Kesimden önce ses dosyası beklenmedik biçimde değişti")
            self.refresh(episode, CUT)
            if file_version(path) != version:
                raise ReviewRequired("Ses dosyası yerinde değiştirme öncesinde değişti")
            os.replace(target, path)
        elif current != swap["target"]:
            raise ReviewRequired("Ses dosyası işlem kaydındaki özetlerle eşleşmiyor")
        sync_directory(path.parent)
        sync_directory(self.staging)
        checkpoint["scan"] = checkpoint.pop("swap")
        if not (checkpoint.get("summary") or {}).get("ads_removed"):
            checkpoint.pop("summary", None)
        queue.checkpoint(job["id"], checkpoint, cut_done=True, summary_done=False)

    def finish_scan(self, queue, job, episode, checkpoint):
        scan = checkpoint["scan"]
        if (episode.id, str(episode.path), episode.guid, episode.url) != (
                scan["episode"], scan["path"], scan["guid"], scan["url"]):
            raise ReviewRequired("Tarama öncesinde bölüm kimliği değişti")
        if file_digest(episode.path) != scan["target"]:
            raise ReviewRequired("Tarama öncesinde temiz MP3 değişti")
        self.abs.scan(episode.podcast)
        if has_duplicate_library_files(self.abs.item(episode.podcast)):
            raise ReviewRequired("Audiobookshelf dosya listesinde çift girdi")
        current = self.refresh(episode)
        if abs(current.duration - scan["duration"]) > 0.5:
            raise RuntimeError("Audiobookshelf yeni ses süresini henüz kaydetmedi")
        checkpoint.pop("scan")
        checkpoint["cut"] = scan
        queue.checkpoint(job["id"], checkpoint)

    def process(self, queue, job, verbose=False):
        job_id = job["id"]
        episode, tags, peers, podcast_title = self.load_episode(job)
        checkpoint = json.loads(job["checkpoint"])
        recovering = "swap" in checkpoint or "scan" in checkpoint
        if "swap" in checkpoint:
            self.finish_swap(queue, job, episode, checkpoint)
        if "scan" in checkpoint:
            self.finish_scan(queue, job, episode, checkpoint)
        cut = has_tag(tags, CUT) and not job["cut_done"] and "cut" not in checkpoint
        summary = has_tag(tags, SUMMARY) and (not job["summary_done"] or ("cut" in checkpoint and "summary" not in checkpoint))
        if not (cut or summary):
            if recovering:
                queue.checkpoint(job_id, checkpoint, complete=episode.title)
                return
            raise EpisodeChanged("İşlem etiketleri artık etkin değil")

        if verbose:
            published_ts = episode.published or job["published"] or episode.added
            published_str = datetime.fromtimestamp(published_ts).strftime("%Y-%m-%d") if published_ts else "bilinmiyor"
            logger.info("Başlıyor [iş #%s]: %s — %s (yayın: %s, kırpma=%s, özet=%s)",
                        job_id, podcast_title, episode.title, published_str,
                        "evet" if cut else "hayır", "evet" if summary else "hayır")

        version = file_version(episode.path)
        duration = get_audio_duration(episode.path)
        if not math.isfinite(duration) or duration <= 0:
            raise ReviewRequired("Geçersiz ses süresi")
        already_cut = "cut" in checkpoint
        if already_cut and file_digest(episode.path) != checkpoint["cut"]["target"]:
            raise ReviewRequired("Kırpılmış ses dosyası işlemden sonra değişti")
        if not already_cut:
            legacy_cut, legacy = legacy_transcript(episode.path, duration)
        else:
            legacy_cut, legacy = False, []
        saved = checkpoint.get("transcript", {})
        if already_cut and saved.get("segments"):
            segments = saved["segments"]
            transcript_source = "checkpoint"
        elif saved.get("version") == list(version):
            segments = saved["segments"]
            transcript_source = "checkpoint"
        else:
            transcript_source = "mevcut transkript" if legacy else "Whisper"
            segments = legacy or transcribe(episode.path, duration, self.settings["whisper"])
            if file_version(episode.path) != version:
                raise ReviewRequired("Ses dosyası transkript alınırken değişti")
            checkpoint["transcript"] = {"version": version, "segments": segments}
            checkpoint.pop("summary", None)
            queue.checkpoint(job_id, checkpoint)
        if verbose:
            logger.info("Transkript hazır (%s, %s segment, süre %.1f sn)",
                        transcript_source, len(segments), duration)

        cut_result = "atlandı"
        if cut:
            cuts = []
            if legacy_cut:
                cut_result = "önceden kırpılmış"
            else:
                corpus = self.corpus(queue, episode, peers)
                manifest = self.settings.get("acoustic_references")
                references = json.loads(Path(manifest).expanduser().read_text()) if manifest else []
                repeated, acoustic = ad_hints(episode.path, segments, corpus, self.config, references)
                # One call returns the ads and, when wanted, the summary of the remaining content.
                original = None
                if has_tag(tags, SUMMARY):
                    original = original_description(self.refresh(episode, SUMMARY).description)
                    cached = checkpoint.get("summary") or {}
                    if cached.get("ads_removed") and cached.get("original") == original:
                        original = None
                cuts, value, _ = analyze(
                    episode_providers(self.config, episode.podcast), episode.title,
                    original if original is not None else original_description(episode.description), segments,
                    find_ads=True, summarize=original is not None, duration=duration, repeated=repeated,
                    acoustic=acoustic, min_ad_duration=self.config.min_ad_duration,
                    language=self.config.summary_lang)
                if value is not None:
                    checkpoint["summary"] = {"original": original, "value": value, "ads_removed": True}
                    queue.checkpoint(job_id, checkpoint)
            if cuts:
                logger.info("%s için doğrulanan kesim aralıkları: %s", episode.title, cuts)
                self.refresh(episode, CUT)
                self.make_swap(queue, job, episode, checkpoint, duration, cuts, version)
                self.finish_swap(queue, job, episode, checkpoint)
                self.finish_scan(queue, job, episode, checkpoint)
                cut_result = f"{len(cuts)} aralık kesildi ({sum(e - s for s, e in cuts):.1f} sn)"
                summary = has_tag(tags, SUMMARY)
            else:
                if not legacy_cut:
                    cut_result = "reklam bulunmadı"
                queue.checkpoint(job_id, checkpoint, cut_done=True)

        summary_result = "atlandı"
        if summary:
            current = self.refresh(episode, SUMMARY)
            original = original_description(current.description)
            cached = checkpoint.get("summary") or {}
            if cached.get("original") != original:
                if cached:
                    logger.info("%s için önbellekteki özet atlandı (açıklama değişti)", episode.title)
                clean = clean_transcript(segments, checkpoint.get("cut", {}).get("cuts", []))
                if not clean:
                    raise ReviewRequired("Özet için temiz transkript boş")
                _, value, _ = analyze(episode_providers(self.config, current.podcast), current.title, original,
                                      clean, find_ads=False, summarize=True, language=self.config.summary_lang)
                cached = {"original": original, "value": value}
                checkpoint["summary"] = cached
                queue.checkpoint(job_id, checkpoint)
            markdown, description = summary_content(cached["value"], original, self.config.summary_lang)
            current = self.refresh(episode, SUMMARY)
            if original_description(current.description) != original:
                raise EpisodeChanged("Bölüm açıklaması özet hazırlanırken değişti")
            write_markdown(self.state / "summaries" / f"{job_id}.md", markdown)
            if current.description != description:
                self.abs.update_description(current, description)
                if self.refresh(episode).description != description:
                    raise RuntimeError("Audiobookshelf güncel özeti döndürmedi")
                summary_result = "yazıldı"
            else:
                summary_result = "zaten güncel"
            if verbose:
                preview = (cached["value"].get("overview") or "").strip().replace("\n", " ")
                if len(preview) > 160:
                    preview = preview[:157] + "..."
                logger.info("Özet (%s): %s", summary_result, preview)
        with queue.db:
            queue.set_meta("worker_error", "")
        queue.checkpoint(job_id, checkpoint, summary_done=summary or None, complete=episode.title)
        if verbose:
            logger.info("Tamamlandı [iş #%s]: %s | kırpma: %s | özet: %s",
                        job_id, episode.title, cut_result, summary_result)
        else:
            logger.info("Tamamlandı: %s", episode.title)

    def corpus(self, queue, episode, peers):
        corpus = {}
        for peer in peers:
            if episode.matches(peer):
                continue
            segments = legacy_corpus(peer.path, peer.duration)
            if segments:
                corpus[peer.path] = segments
        rows = queue.db.execute("""SELECT path, checkpoint FROM jobs
            WHERE podcast=? AND episode<>? AND json_type(checkpoint, '$.transcript') IS NOT NULL""",
                                (episode.podcast, episode.id))
        for row in rows:
            path = Path(row["path"])
            if path != episode.path:
                corpus[path] = json.loads(row["checkpoint"])["transcript"]["segments"]
        return corpus

    def work(self, job, verbose=False):
        queue = Queue(self.state / "queue.sqlite")
        try:
            self.process(queue, job, verbose=verbose)
        except (EpisodeChanged, WhisperUnavailable, LLMUnavailable) as exc:
            if isinstance(exc, WhisperUnavailable):
                status, delay = "whisper", RETRY_WAIT_SECONDS
            elif isinstance(exc, LLMUnavailable):
                status, delay = "llm", RETRY_WAIT_SECONDS
            else:
                status, delay = "", 60
            with queue.db:
                queue.db.execute("UPDATE jobs SET status=?, wake=? WHERE id=?",
                                 (status, time.time() + delay, job["id"]))
            logger.info("%s: %s", job["title"], exc)
        except Exception as exc:
            detail = error_message(exc)
            message = f'{job["title"]}: {detail}'
            logger.error("%s", message)
            with queue.db:
                queue.set_meta("last_error", message)
                if isinstance(exc, ReviewRequired):
                    queue.db.execute("UPDATE jobs SET review=?, status='', wake=0 WHERE id=?",
                                     (str(exc), job["id"]))
                else:
                    row = queue.db.execute("SELECT errors FROM jobs WHERE id=?", (job["id"],)).fetchone()
                    errors = (row["errors"] if row else 0) + 1
                    if errors >= MAX_ERRORS:
                        queue.set_meta("worker_error", "")
                        queue.db.execute("UPDATE jobs SET review=?, status='', wake=0, errors=? WHERE id=?",
                                         (detail, errors, job["id"]))
                    else:
                        delay = POLL_SECONDS * (2 ** (errors - 1))
                        queue.set_meta("worker_error", message)
                        queue.db.execute("UPDATE jobs SET status='error', wake=?, errors=? WHERE id=?",
                                         (time.time() + delay, errors, job["id"]))
        finally:
            queue.close()

    def publish(self, status, discovery):
        mqtt = self.settings.get("mqtt")
        if not mqtt:
            return
        try:
            if discovery:
                for topic, payload in discovery_messages():
                    publish_mqtt(mqtt, topic, payload, retain=True)
            publish_mqtt(mqtt, "podsponsor/status", status)
            publish_mqtt(mqtt, "podsponsor/heartbeat", status["reported_at"], retain=True)
        except (OSError, subprocess.SubprocessError) as exc:
            logger.error("MQTT durum yayını başarısız: %s", type(exc).__name__)

    def run(self, once=False, service_mode=False):
        self.state.mkdir(parents=True, exist_ok=True, mode=0o700)
        stopped_service = False
        try:
            with (self.state / "worker.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    if not service_mode and stop_background_service():
                        stopped_service = True
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    else:
                        raise SystemExit(
                            "Başka bir PodSponsor örneği çalışıyor. Manuel çalıştırmadan önce durdurun: "
                            "systemctl --user stop podsponsor.service"
                        ) from exc
                self.staging.mkdir(parents=True, exist_ok=True, mode=0o700)
                (self.state / "summaries").mkdir(exist_ok=True)
                queue = Queue(self.state / "queue.sqlite")
                try:
                    self.loop(queue, once, service_mode=service_mode)
                except KeyboardInterrupt:
                    logger.info("Kullanıcı tarafından durduruldu")
                finally:
                    queue.close()
        finally:
            if stopped_service:
                start_background_service()

    def loop(self, queue, once, service_mode=False):
        try:
            with (concurrent.futures.ThreadPoolExecutor(max_workers=1) as worker,
                  concurrent.futures.ThreadPoolExecutor(max_workers=1) as youtube_worker):
                self.run_loop(queue, once, worker, service_mode=service_mode, youtube_worker=youtube_worker)
        finally:
            self.close_tunnel()

    def run_loop(self, queue, once, worker, service_mode=False, youtube_worker=None):
        archive = self.settings.get("archive", False)
        pilot = self.settings.get("pilot_episode")
        youtube_cfg = self.settings.get("youtube") or {}
        has_youtube = bool(youtube_cfg.get("playlists"))
        youtube_interval = float(youtube_cfg.get("interval_hours", DEFAULT_INTERVAL_HOURS)) * 3600
        verbose = not service_mode
        poll_after = heartbeat_after = tunnel_after = youtube_after = 0
        discovery = True
        job_future = None
        youtube_future = None
        while True:
            now = time.monotonic()
            if youtube_future is not None and youtube_future.done():
                try:
                    result = youtube_future.result()
                    if result.get("errors"):
                        with queue.db:
                            queue.set_meta("last_error", result["errors"][-1])
                    if result.get("downloaded"):
                        poll_after = 0
                except Exception as exc:
                    message = f"YouTube senkronizasyonu: {error_message(exc)}"
                    logger.error("%s", message)
                    with queue.db:
                        queue.set_meta("last_error", message)
                youtube_future = None
                youtube_after = now + youtube_interval
            if service_mode and has_youtube and youtube_worker is not None and youtube_future is None and now >= youtube_after:
                youtube_future = youtube_worker.submit(self.sync_youtube)
            if now >= poll_after:
                try:
                    queue.observe(list(self.snapshot()))
                except Exception as exc:
                    message = error_message(exc)
                    with queue.db:
                        queue.set_meta("poll_error", message)
                        queue.set_meta("last_error", message)
                    logger.error("Audiobookshelf kontrolü başarısız: %s", message)
                    if once or not service_mode:
                        raise
                poll_after = now + POLL_SECONDS
                discovery = True
            if job_future is not None and job_future.done():
                job_future.result()
                job_future = None
                heartbeat_after = 0
            in_window = in_schedule(self.settings.get("schedule")) if service_mode else True
            if job_future is None and not queue.meta("poll_error") and (once or in_window):
                job = queue.pending(archive, pilot)
                if job:
                    self.ensure_tunnel()
                    tunnel_after = now + 30
                    job_future = worker.submit(self.work, job, verbose)
            if job_future is None:
                self.close_tunnel()
            elif now >= tunnel_after:
                self.ensure_tunnel()
                tunnel_after = now + 30
            if now >= heartbeat_after:
                self.publish(queue.status(job_future is not None, archive, pilot, in_window=in_window), discovery)
                discovery = False
                heartbeat_after = now + HEARTBEAT_SECONDS
            if once:
                if job_future is not None:
                    job_future.result()
                print(json.dumps(queue.status(False, archive, pilot, in_window=in_window), ensure_ascii=False))
                return
            if not service_mode and job_future is None:
                status = queue.status(False, archive, pilot, in_window=True)
                logger.info("Manuel çalışma tamamlandı (durum: %s, bekleyen: %s, inceleme: %s)",
                            status["state"], status["pending"], status["review_count"])
                return
            time.sleep(2)

    def close_tunnel(self):
        tunnel = getattr(self, "tunnel", None)
        if tunnel is not None and tunnel.poll() is None:
            tunnel.terminate()
            try:
                tunnel.wait(timeout=5)
            except subprocess.TimeoutExpired:
                tunnel.kill()
                tunnel.wait()
        self.tunnel = None

    def ensure_tunnel(self):
        ssh = self.settings.get("ssh")
        if not ssh or (getattr(self, "tunnel", None) and self.tunnel.poll() is None):
            return
        target = ssh["target"]
        if target.startswith("-"):
            raise ValueError("Geçersiz SSH hedefi")
        forwards = []
        for local, remote in ssh["ports"].items():
            forwards.extend(["-L", f"127.0.0.1:{int(local)}:127.0.0.1:{int(remote)}"])
        self.tunnel = subprocess.Popen(
            ["ssh", "-NT", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
             "-o", "ConnectTimeout=5", "-o", "ExitOnForwardFailure=yes",
             "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=2",
             *forwards, target],
            stdin=subprocess.DEVNULL,
        )
        deadline = time.monotonic() + 5
        for local in ssh["ports"]:
            while self.tunnel.poll() is None and time.monotonic() < deadline:
                with socket.socket() as probe:
                    probe.settimeout(0.1)
                    if probe.connect_ex(("127.0.0.1", int(local))) == 0:
                        break
                time.sleep(0.05)

    def audit(self):
        for item in self.abs.podcasts():
            episodes = list(self.abs.episodes(item))
            duplicates = [[{"id": ep.id, "title": ep.title} for ep in group]
                          for group in identity_groups(episodes) if len(group) > 1]
            rows = []
            for episode in episodes:
                cut, segments = legacy_transcript(episode.path, episode.duration)
                if not segments:
                    cut, segments = legacy_transcript(episode.path, get_audio_duration(episode.path))
                rows.append({"id": episode.id, "title": episode.title,
                             "legacy_cut": cut, "transcript": bool(segments)})
            print(json.dumps({"id": item["id"], "title": item["media"]["metadata"]["title"],
                              "tags": item["media"]["tags"], "episodes": rows,
                              "duplicates": duplicates}, ensure_ascii=False))

    def preview(self, episode_id):
        for item in self.abs.podcasts():
            episodes = list(self.abs.episodes(item))
            episode = next((entry for entry in episodes if entry.id == episode_id), None)
            if episode is None:
                continue
            self.refresh(episode)
            duration = get_audio_duration(episode.path)
            cut, segments = legacy_transcript(episode.path, duration)
            if cut:
                raise ReviewRequired("Pilot bölümü önceden kırpılmış")
            if not segments:
                raise ReviewRequired("Pilot için geçerli mevcut transkript gerekli")
            peers = {peer.path: legacy_corpus(peer.path, peer.duration) for peer in episodes
                     if not episode.matches(peer)}
            manifest = self.settings.get("acoustic_references")
            references = json.loads(Path(manifest).expanduser().read_text()) if manifest else []
            repeated, acoustic = ad_hints(episode.path, segments, peers, self.config, references)
            cuts, summary, stats = analyze(
                episode_providers(self.config, episode.podcast), episode.title,
                original_description(episode.description), segments, find_ads=True, summarize=True,
                duration=duration, repeated=repeated, acoustic=acoustic, min_ad_duration=self.config.min_ad_duration,
                language=self.config.summary_lang)
            print(json.dumps({"id": episode.id, "title": episode.title,
                              "duration": duration, "cuts": cuts, "summary": summary, "llm": stats,
                              "segments": [segment for segment in segments if any(
                                  segment["start"] < end and segment["end"] > start for start, end in cuts)]},
                             ensure_ascii=False))
            return
        raise ValueError("Pilot bölümü bulunamadı")


def has_duplicate_library_files(item):
    seen = set()
    for entry in item.get("libraryFiles") or []:
        path = (entry.get("metadata") or {}).get("path")
        if not path:
            continue
        if path in seen:
            return True
        seen.add(path)
    return False


def parse_hhmm(value):
    hour, minute = str(value).split(":")
    hour, minute = int(hour), int(minute)
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Geçersiz saat biçimi: {value}")
    return hour * 60 + minute


def in_schedule(schedule, now=None):
    if not schedule:
        return True
    start = parse_hhmm(schedule["start"])
    end = parse_hhmm(schedule["end"])
    if start == end:
        return True
    current_dt = now or datetime.now()
    current = current_dt.hour * 60 + current_dt.minute
    if start < end:
        return start <= current < end
    return current >= start or current < end


def stop_background_service(unit="podsponsor.service"):
    try:
        active = subprocess.run(["systemctl", "--user", "is-active", "--quiet", unit], timeout=10)
        if active.returncode != 0:
            return False
        logger.info("Arka plan servisi (%s) geçici olarak durduruluyor...", unit)
        subprocess.run(["systemctl", "--user", "stop", unit], check=True, timeout=60)
        return True
    except (OSError, subprocess.SubprocessError):
        return False


def start_background_service(unit="podsponsor.service"):
    try:
        logger.info("Arka plan servisi (%s) yeniden başlatılıyor...", unit)
        subprocess.run(["systemctl", "--user", "start", unit], check=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        logger.error("Arka plan servisi yeniden başlatılamadı: %s", error_message(exc))


def error_message(exc):
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code} {exc.request.method} {exc.request.url.path}"
    if isinstance(exc, (httpx.TransportError, subprocess.SubprocessError)):
        return type(exc).__name__
    text = str(exc)
    if isinstance(exc, KeyError) or not text:
        return f"{type(exc).__name__}: {text}" if text else type(exc).__name__
    return text


def publish_mqtt(config, topic, payload, *, retain=False):
    command = ["mosquitto_pub", "-h", config.get("host", "127.0.0.1"), "-p",
               str(config.get("port", 1883)), "-q", "1", "-t", topic, "-s"]
    if retain:
        command.append("-r")
    subprocess.run(command, input=json.dumps(payload, ensure_ascii=False),
                   text=True, timeout=5, check=True)


def discovery_messages():
    sensors = {
        "state": ("Durum", "{{ value_json.state }}", {}),
        "last_poll": ("Son Audiobookshelf kontrolü",
                      "{{ value_json.last_poll | as_datetime if value_json.last_poll else none }}",
                      {"device_class": "timestamp"}),
        "last_completed": ("Son tamamlanan bölüm", "{{ value_json.last_completed | truncate(250, true) }}", {}),
        "pending": ("Bekleyen bölüm", "{{ value_json.pending }}", {}),
        "oldest_new_seconds": ("En eski yeni iş", "{{ value_json.oldest_new_seconds }}",
                               {"device_class": "duration", "unit_of_measurement": "s"}),
        "review_count": ("İnceleme bekleyen bölüm", "{{ value_json.review_count }}", {
            "json_attributes_topic": "podsponsor/status",
            "json_attributes_template": "{{ {'episodes': value_json.reviews} | to_json }}",
        }),
        "last_error": ("Son hata", "{{ value_json.last_error | truncate(250, true) }}", {}),
    }
    for key, (name, template, extra) in sensors.items():
        identifier = "podsponsor_" + key
        yield f"homeassistant/sensor/{identifier}/config", {
            "default_entity_id": "sensor." + identifier,
            "unique_id": identifier, "name": name, "state_topic": "podsponsor/status",
            "value_template": template, "expire_after": 900,
            "device": {"identifiers": ["podsponsor"], "name": "PodSponsor"}, **extra,
        }
    yield "homeassistant/sensor/podsponsor_heartbeat/config", {
        "default_entity_id": "sensor.podsponsor_heartbeat", "unique_id": "podsponsor_heartbeat",
        "name": "Son durum bildirimi", "state_topic": "podsponsor/heartbeat",
        "value_template": "{{ value | int | as_datetime }}", "device_class": "timestamp",
        "device": {"identifiers": ["podsponsor"], "name": "PodSponsor"},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="~/.config/podsponsor/config.yaml")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--service", action="store_true", help="Run continuously in background mode respecting schedule")
    mode.add_argument("--audit", action="store_true", help="Read the library and existing transcripts")
    mode.add_argument("--preview", metavar="EPISODE", help="Preview ad detection without editing the episode")
    mode.add_argument("--once", action="store_true", help="Poll and process at most one job")
    mode.add_argument("--sync-youtube", action="store_true", help="Sync configured YouTube playlists once")
    mode.add_argument("--retry", metavar="JOB_ID|all", help="Clear review and error state for a job or all jobs")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    config = PodsponsorConfig(str(Path(args.config).expanduser()))
    if args.retry:
        state = Path(config.data["service"]["state_dir"]).expanduser()
        queue = Queue(state / "queue.sqlite")
        try:
            count = queue.retry(args.retry)
        finally:
            queue.close()
        print(f"{count} iş yeniden deneme için sıfırlandı")
        return
    api = Audiobookshelf(config.data["service"]["audiobookshelf"])
    try:
        service = Service(config, api)
        if args.audit:
            service.audit()
        elif args.preview:
            service.preview(args.preview)
        elif args.sync_youtube:
            print(json.dumps(service.sync_youtube(), ensure_ascii=False))
        else:
            service.run(once=args.once, service_mode=args.service)
    finally:
        api.client.close()


if __name__ == "__main__":
    main()
