"""Audiobookshelf API and on-disk episode identity."""
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import httpx

BOTH = "podsponsor"
CUT = "podsponsor-cut"
SUMMARY = "podsponsor-summary"


def has_tag(tags, tag):
    return tag in tags or (tag in (CUT, SUMMARY) and BOTH in tags)


def title_key(title):
    """Compare titles without the cut mark, spacing or case."""
    return " ".join(title.replace("✂", " ").split()).casefold()


@dataclass(frozen=True)
class Episode:
    podcast: str
    id: str
    title: str
    description: str
    path: Path
    guid: str
    url: str
    added: float
    duration: float
    published: float = 0.0

    @property
    def aliases(self):
        aliases = {"id": self.id}
        if self.guid:
            aliases["guid"] = self.guid
        if self.url:
            aliases["url"] = self.url
        return aliases

    def matches(self, other):
        if self.podcast != other.podcast:
            return False
        if any(other.aliases.get(key) == value for key, value in self.aliases.items()):
            return True
        fed, other_fed = bool(self.guid and self.url), bool(other.guid and other.url)
        if fed != other_fed and title_key(self.title) == title_key(other.title):
            # A scan can re-add a feed episode's file as a feedless episode; hold it as a duplicate.
            return True
        return self.path == other.path and (not fed or not other_fed)

    def same_record(self, other):
        return self.id == other.id and self.path == other.path and self.guid == other.guid and self.url == other.url


class Audiobookshelf:
    def __init__(self, config):
        token = Path(config["token_file"]).expanduser().read_text().strip()
        if not token:
            raise ValueError("Audiobookshelf API anahtarı boş")
        self.client = httpx.Client(base_url=config["url"], timeout=60, trust_env=False,
                                   headers={"Authorization": f"Bearer {token}"})
        self.paths = [(Path(source), Path(target).expanduser().resolve())
                      for source, target in config["paths"].items()]

    def request(self, method, route, **kwargs):
        response = self.client.request(method, route, **kwargs)
        response.raise_for_status()
        if "json" in response.headers.get("content-type", ""):
            return response.json()
        return None

    def get(self, route, **kwargs):
        return self.request("GET", route, **kwargs)

    def podcast_libraries(self):
        for library in self.get("/api/libraries")["libraries"]:
            if library["mediaType"] == "podcast":
                yield library

    def podcasts(self):
        for library in self.podcast_libraries():
            page = 0
            while True:
                result = self.get(f'/api/libraries/{library["id"]}/items',
                                  params={"limit": 100, "page": page})
                yield from (self.item(item["id"]) for item in result["results"])
                page += 1
                if page * 100 >= result["total"] or not result["results"]:
                    break

    def scan_podcast_libraries(self):
        for library in self.podcast_libraries():
            self.request("POST", f'/api/libraries/{library["id"]}/scan')

    def local_path(self, server_path):
        raw = Path(server_path or ".")
        for source, target in self.paths:
            if not raw.is_relative_to(source):
                continue
            path = (target / raw.relative_to(source)).resolve()
            if path.is_relative_to(target):
                return path
            break
        return None

    def item_path(self, item):
        return self.local_path(item.get("path"))

    def item(self, podcast):
        return self.get(f"/api/items/{podcast}", params={"expanded": 1})

    def episodes(self, item):
        for episode in item["media"]["episodes"]:
            audio = episode.get("audioFile") or {}
            path = self.local_path((audio.get("metadata") or {}).get("path"))
            if path is not None and path.suffix.lower() == ".mp3" and path.is_file() and path.stat().st_size:
                yield Episode(item["id"], episode["id"], episode.get("title") or path.stem,
                              episode.get("description") or "", path, episode.get("guid") or "",
                              (episode.get("enclosure") or {}).get("url") or "",
                              (episode.get("addedAt") or 0) / 1000, float(audio.get("duration") or 0),
                              (episode.get("publishedAt") or episode.get("addedAt") or 0) / 1000)

    def scan(self, podcast):
        self.request("POST", f"/api/items/{podcast}/scan")

    def update_tags(self, podcast, tags):
        self.request("PATCH", f"/api/items/{podcast}/media", json={"tags": list(tags)})

    def update_description(self, episode, description):
        self.request("PATCH", f"/api/podcasts/{episode.podcast}/episode/{episode.id}",
                     json={"description": description})


def file_digest(path):
    with path.open("rb") as audio:
        return hashlib.file_digest(audio, "sha256").hexdigest()


def file_version(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def sync_directory(path):
    directory = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
