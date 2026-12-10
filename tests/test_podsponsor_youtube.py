from types import SimpleNamespace

import pytest

from podsponsor import PodsponsorConfig
from podsponsor_service import Service
from podsponsor_youtube import (
    build_yt_dlp_command,
    normalize_playlist_url,
    resolve_target_dir,
    sync_playlists,
)


def test_normalize_playlist_url():
    watch_url = "https://www.youtube.com/watch?v=59BelzAeTec&list=PL3MElxXutU66YOZG8EzzLryYg7HYNhGrw"
    assert normalize_playlist_url(watch_url) == (
        "https://www.youtube.com/playlist?list=PL3MElxXutU66YOZG8EzzLryYg7HYNhGrw"
    )
    channel_url = "https://www.youtube.com/@omnibus/videos"
    assert normalize_playlist_url(channel_url) == channel_url


def test_resolve_target_dir_rejects_escape(tmp_path):
    root = tmp_path / "podcasts"
    root.mkdir()
    assert resolve_target_dir(root, "Historik") == (root / "Historik").resolve()
    with pytest.raises(ValueError):
        resolve_target_dir(root, "../escape")
    with pytest.raises(ValueError):
        resolve_target_dir(root, "/etc")
    with pytest.raises(ValueError):
        resolve_target_dir(root, "")


def test_build_yt_dlp_command_audio_only_turkish(tmp_path):
    cmd = build_yt_dlp_command(
        {
            "folder": "Historik - Emrah Safa Gürkan",
            "url": "https://www.youtube.com/watch?v=59BelzAeTec&list=PL3MElxXutU66YOZG8EzzLryYg7HYNhGrw",
            "max_items": 5,
        },
        tmp_path / "podcasts" / "Historik - Emrah Safa Gürkan",
        tmp_path / "staging" / "youtube" / "playlist-0",
        tmp_path / "state" / "youtube-archive.txt",
        defaults={"language": "tr", "audio_quality": "128K"},
    )
    assert "-f" in cmd and cmd[cmd.index("-f") + 1] == "bestaudio/best"
    assert "-x" in cmd
    assert "--audio-format" in cmd and cmd[cmd.index("--audio-format") + 1] == "mp3"
    assert "--extractor-args" in cmd and cmd[cmd.index("--extractor-args") + 1] == "youtube:lang=tr"
    assert "--download-archive" in cmd
    assert "--playlist-end" in cmd and cmd[cmd.index("--playlist-end") + 1] == "5"
    assert cmd[-1] == "https://www.youtube.com/playlist?list=PL3MElxXutU66YOZG8EzzLryYg7HYNhGrw"


class FakeAbs:
    def __init__(self, root):
        self.root = root
        self.scans = 0
        self.updated_tags = []
        self.items = [
            {
                "id": "pod-yt-1",
                "path": "/podcasts/Historik - Emrah Safa Gürkan",
                "media": {"tags": [], "episodes": []},
            }
        ]

    def scan_podcast_libraries(self):
        self.scans += 1

    def podcasts(self):
        return list(self.items)

    def item_path(self, item):
        raw = item.get("path") or ""
        if raw.startswith("/podcasts/"):
            return (self.root / raw.removeprefix("/podcasts/")).resolve()
        return None

    def update_tags(self, podcast_id, tags):
        self.updated_tags.append((podcast_id, list(tags)))
        for item in self.items:
            if item["id"] == podcast_id:
                item["media"]["tags"] = list(tags)

    def episodes(self, item):
        return []


def test_sync_playlists_downloads_scans_and_tags(tmp_path):
    library = tmp_path / "podcasts"
    staging = tmp_path / "staging"
    state = tmp_path / "state"
    library.mkdir()
    staging.mkdir()
    abs_api = FakeAbs(library)
    commands = []

    def fake_runner(cmd, check=False, capture_output=True, text=True):
        commands.append(cmd)
        home_arg = next(arg for arg in cmd if arg.startswith("home:"))
        target = home_arg.removeprefix("home:")
        (tmp_path / target / "2026-01-01 - Historik 74 [59BelzAeTec].mp3").write_bytes(b"mp3data")
        return SimpleNamespace(returncode=1, stdout="", stderr="ERROR: [youtube] abc: Video unavailable\n")

    result = sync_playlists(
        {
            "language": "tr",
            "playlists": [
                {
                    "folder": "Historik - Emrah Safa Gürkan",
                    "url": "https://www.youtube.com/watch?v=59BelzAeTec&list=PL3MElxXutU66YOZG8EzzLryYg7HYNhGrw",
                    "tags": ["podsponsor-summary"],
                }
            ],
        },
        [library],
        staging,
        state,
        abs_api=abs_api,
        runner=fake_runner,
    )

    assert len(commands) == 1
    assert result["downloaded"] == 1
    assert result["scanned"] is True
    assert result["errors"] == []
    assert abs_api.scans == 1
    assert abs_api.updated_tags == [("pod-yt-1", ["podsponsor-summary"])]


def test_service_snapshot_auto_tags_youtube_podcast(tmp_path):
    library = tmp_path / "podcasts"
    staging = tmp_path / "staging"
    state = tmp_path / "state"
    library.mkdir()
    staging.mkdir()
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"""
whisper:
  model: medium
llm:
  providers: []
service:
  state_dir: {state}
  staging_dir: {staging}
  library_roots: [{library}]
  youtube:
    playlists:
      - folder: "Historik - Emrah Safa Gürkan"
        url: "https://www.youtube.com/playlist?list=PL3MElxXutU66YOZG8EzzLryYg7HYNhGrw"
        tags: [podsponsor-summary]
""",
        encoding="utf-8",
    )
    abs_api = FakeAbs(library)
    service = Service(PodsponsorConfig(str(cfg_path)), abs_api)
    snapshots = list(service.snapshot())
    assert len(snapshots) == 1
    _, cut, summary = snapshots[0]
    assert cut is False
    assert summary is True
    assert abs_api.updated_tags == [("pod-yt-1", ["podsponsor-summary"])]


def _run_with_stderr(tmp_path, stderr):
    library = tmp_path / "podcasts"
    staging = tmp_path / "staging"
    library.mkdir()
    staging.mkdir()

    def fake_runner(cmd, check=False, capture_output=True, text=True):
        return SimpleNamespace(returncode=1, stdout="", stderr=stderr)

    return sync_playlists(
        {
            "language": "tr",
            "playlists": [
                {
                    "folder": "Historik - Emrah Safa Gürkan",
                    "url": "https://www.youtube.com/playlist?list=PL3MElxXutU66YOZG8EzzLryYg7HYNhGrw",
                }
            ],
        },
        [library],
        staging,
        tmp_path / "state",
        abs_api=None,
        runner=fake_runner,
    )


def test_sync_playlists_ignores_localised_private_video_error(tmp_path):
    result = _run_with_stderr(
        tmp_path,
        "ERROR: [youtube] G0J_9p91lx0: Gizli video. Bu videonun sahibi size erişim "
        "hakkı verdiyse lütfen oturum açın.\n",
    )
    assert result["downloaded"] == 0
    assert result["errors"] == []


def test_sync_playlists_keeps_unexpected_localised_error(tmp_path):
    result = _run_with_stderr(tmp_path, "ERROR: [youtube] abc: Bilinmeyen bir hata oluştu\n")
    assert result["errors"] == ["Historik - Emrah Safa Gürkan: ERROR: [youtube] abc: Bilinmeyen bir hata oluştu"]
