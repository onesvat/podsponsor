"""Sync configured YouTube playlists as audio-only MP3 podcasts for Audiobookshelf."""
import logging
import subprocess
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlparse

logger = logging.getLogger(__name__)

DEFAULT_INTERVAL_HOURS = 6
DEFAULT_LANGUAGE = None  # YouTube's own choice
DEFAULT_AUDIO_QUALITY = "128K"
OUTPUT_TEMPLATE = "%(upload_date>%Y-%m-%d,NA)s - %(title).150B [%(id)s].%(ext)s"

YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
}

BENIGN_ERROR_FRAGMENTS = (
    "video unavailable",
    "private video",
    "this video is not available",
    "has been removed",
    "members-only content",
    # yt-dlp localises these messages for the extractor language (here Turkish).
    "gizli video",
    "video kullanılamıyor",
    "bu video mevcut değil",
    "kaldırıldı",
    "üyelere özel",
)


def normalize_playlist_url(url):
    """Turn a watch?v=...&list=... URL into a canonical YouTube playlist URL."""
    raw = str(url).strip()
    parsed = urlparse(raw)
    if parsed.hostname and parsed.hostname.lower() in YOUTUBE_HOSTS:
        list_ids = parse_qs(parsed.query).get("list")
        if list_ids and list_ids[0]:
            return f"https://www.youtube.com/playlist?list={list_ids[0]}"
    return raw


def resolve_target_dir(library_root, folder):
    name = str(folder or "").strip()
    if not name or Path(name).is_absolute():
        raise ValueError(f"Geçersiz YouTube klasör adı: {folder!r}")
    root = Path(library_root).expanduser().resolve()
    target = (root / name).resolve()
    if target == root or not target.is_relative_to(root):
        raise ValueError(f"YouTube klasörü kütüphane kökü dışında: {folder!r}")
    return target


def build_yt_dlp_command(playlist, target_dir, temp_dir, archive_path, defaults=None):
    defaults = defaults or {}
    language = playlist.get("language", defaults.get("language", DEFAULT_LANGUAGE))
    audio_quality = playlist.get("audio_quality", defaults.get("audio_quality", DEFAULT_AUDIO_QUALITY))
    max_items = playlist.get("max_items", defaults.get("max_items"))
    cookies_file = playlist.get("cookies_file", defaults.get("cookies_file"))

    command = [
        sys.executable, "-m", "yt_dlp",
        "--yes-playlist",
        "--ignore-errors",
        "--no-overwrites",
        "--download-archive", str(archive_path),
        "-f", "bestaudio/best",
        "-x",
        "--audio-format", "mp3",
        "--audio-quality", str(audio_quality),
        "--embed-thumbnail",
        "--add-metadata",
        "-P", f"home:{target_dir}",
        "-P", f"temp:{temp_dir}",
        "-o", OUTPUT_TEMPLATE,
        "--sleep-requests", "1",
        "--sleep-interval", "2",
        "--max-sleep-interval", "5",
    ]
    if language:
        command.extend(["--extractor-args", f"youtube:lang={language}"])
    if max_items is not None:
        limit = int(max_items)
        if limit <= 0:
            raise ValueError(f"max_items pozitif olmalı: {max_items!r}")
        command.extend(["--playlist-end", str(limit)])
    if cookies_file:
        command.extend(["--cookies", str(Path(cookies_file).expanduser())])
    command.extend(["--", normalize_playlist_url(playlist["url"])])
    return command


def _list_mp3s(directory):
    if not directory.is_dir():
        return set()
    return {path.name for path in directory.iterdir() if path.is_file() and path.suffix.lower() == ".mp3"}


def _unexpected_errors(stderr):
    errors = []
    for line in (stderr or "").splitlines():
        text = line.strip()
        if not text.startswith("ERROR:"):
            continue
        lowered = text.lower()
        if any(fragment in lowered for fragment in BENIGN_ERROR_FRAGMENTS):
            continue
        errors.append(text)
    return errors


def ensure_playlist_tags(abs_api, configured_targets):
    """Ensure configured tags exist on matching Audiobookshelf podcast items."""
    wanted = {path: list(tags) for path, tags in configured_targets.items() if tags}
    if not wanted or abs_api is None:
        return []
    updated = []
    for item in abs_api.podcasts():
        item_dir = abs_api.item_path(item)
        if item_dir is None or item_dir not in wanted:
            continue
        existing = list((item.get("media") or {}).get("tags") or [])
        missing = [tag for tag in wanted[item_dir] if tag not in existing]
        if missing:
            new_tags = existing + missing
            abs_api.update_tags(item["id"], new_tags)
            updated.append((item["id"], missing))
            logger.info("Audiobookshelf etiketleri eklendi (%s): %s", item_dir.name, ", ".join(missing))
    return updated


def sync_playlists(youtube_config, library_roots, staging_dir, state_dir, abs_api=None, runner=subprocess.run):
    playlists = [entry for entry in (youtube_config.get("playlists") or []) if entry.get("enabled", True)]
    if not playlists:
        return {"downloaded": 0, "scanned": False, "tagged": [], "errors": []}

    resolved_roots = [Path(root).expanduser().resolve() for root in library_roots]
    library_root = Path(youtube_config.get("library_root") or resolved_roots[0]).expanduser().resolve()
    if not any(library_root == root or library_root.is_relative_to(root) for root in resolved_roots):
        raise ValueError("YouTube kütüphane kökü service.library_roots içinde olmalı")

    state_path = Path(state_dir).expanduser()
    state_path.mkdir(parents=True, exist_ok=True)
    archive_path = state_path / "youtube-archive.txt"
    temp_root = Path(staging_dir).expanduser().resolve() / "youtube"
    temp_root.mkdir(parents=True, exist_ok=True)

    total_downloaded = 0
    errors = []
    configured_targets = {}

    for index, playlist in enumerate(playlists):
        target_dir = resolve_target_dir(library_root, playlist["folder"])
        target_dir.mkdir(parents=True, exist_ok=True)
        configured_targets[target_dir] = list(playlist.get("tags") or [])

        temp_dir = temp_root / f"playlist-{index}"
        temp_dir.mkdir(parents=True, exist_ok=True)

        before = _list_mp3s(target_dir)
        command = build_yt_dlp_command(playlist, target_dir, temp_dir, archive_path, defaults=youtube_config)
        logger.info("YouTube listesi kontrol ediliyor: %s", playlist["folder"])
        result = runner(command, check=False, capture_output=True, text=True)
        after = _list_mp3s(target_dir)
        added = sorted(after - before)
        total_downloaded += len(added)
        if added:
            logger.info("YouTube listesinden %d yeni MP3 indirildi (%s)", len(added), playlist["folder"])
        if result.returncode != 0:
            unexpected = _unexpected_errors(result.stderr)
            if unexpected:
                detail = unexpected[-1]
                logger.warning("YouTube indirme uyarısı (%s): %s", playlist["folder"], detail)
                errors.append(f'{playlist["folder"]}: {detail}')
            elif not added:
                logger.info("YouTube listesinde kullanılamayan video atlandı (%s)", playlist["folder"])

    scanned = False
    if abs_api is not None and total_downloaded > 0:
        abs_api.scan_podcast_libraries()
        scanned = True
        logger.info("Audiobookshelf podcast kütüphanesi taraması tetiklendi")

    tagged = ensure_playlist_tags(abs_api, configured_targets)
    return {"downloaded": total_downloaded, "scanned": scanned, "tagged": tagged, "errors": errors}
